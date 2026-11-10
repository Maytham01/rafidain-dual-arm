"""Task-space action layer (resolved-rate / differential IK with null-space posture and joint-limit weighting).

Per arm the action is 7 numbers in [-1, 1]:
    a[0:3]  tool linear velocity   × V_LIN   [m/s]   (world frame)
    a[3:6]  tool angular velocity  × W_ANG   [rad/s] (world frame)
    a[6]    posture strength s = (a6 + 1)/2 ∈ [0, 1]: pull towards the home posture
            inside the null space of the tool task (the elbow "swivel")
and is turned into a joint set-point increment by weighted damped least squares

    Δq = J⁺_W,λ · [v; ω]·dt  +  (I − J⁺_W,μ J) · W · k_post·s·(q_home − q)·dt
    J⁺_W,λ = W Jᵀ (J W Jᵀ + λ² I)⁻¹ ,   μ ≪ λ

W = diag(w) is the joint-limit weighting of Chan & Dubey (1995): a first, unweighted
pass gives the direction each joint wants to move; a joint closer than LIMIT_MARGIN to the
limit in that direction gets w = (room / margin)², so the solver shifts the motion onto the
other joints instead of driving that joint into its stop (the dominant failure of plain
resolved-rate control on this arm: 47 % of its failures ended with a joint against a limit).
Finally Δq is uniformly scaled so that no joint exceeds its rated speed.  The same
computation runs in the firmware (rf_task_to_joint) and is checked against this one.
"""
from __future__ import annotations

import numpy as np

V_LIN = 0.50      # m/s
W_ANG = 1.80      # rad/s
LAMBDA = 0.05     # DLS damping of the task inverse
LAMBDA_NULL = 0.002  # damping of the null-space projector (eigenvalues λ²/(σ²+λ²) stay in [0, 1])
K_POST = 1.5      # 1/s
LIMIT_MARGIN = 0.17   # rad (≈10°): joint-limit weighting starts inside this distance
W_MIN = 0.02 ** 2     # smallest weight (a joint at its limit still moves away from it freely)


def jacobian_from_frames(p_tcp: np.ndarray, anchors: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Geometric Jacobian of revolute joints. p_tcp (...,3), anchors/axes (...,7,3) → (...,6,7)."""
    jp = np.cross(axes, p_tcp[..., None, :] - anchors)            # (...,7,3)
    return np.concatenate([np.swapaxes(jp, -1, -2), np.swapaxes(axes, -1, -2)], axis=-2)


def _weighted_step(jac, x, post, w):
    """One weighted DLS solve: task part + weighted null-space posture part."""
    jw = jac * w[..., None, :]                                                       # J W
    a_task = jw @ np.swapaxes(jac, -1, -2) + LAMBDA**2 * np.eye(6)
    jpinv = np.swapaxes(np.linalg.solve(a_task, jw), -1, -2)                         # W Jᵀ (J W Jᵀ + λ²)⁻¹
    a_null = jw @ np.swapaxes(jac, -1, -2) + LAMBDA_NULL**2 * np.eye(6)
    jpinv0 = np.swapaxes(np.linalg.solve(a_null, jw), -1, -2)
    null = np.eye(7) - jpinv0 @ jac
    return (jpinv @ x[..., None])[..., 0] + (null @ (w * post)[..., None])[..., 0]


def limit_weights(dq: np.ndarray, base: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    room = np.where(dq > 0, hi - base, base - lo)
    return np.clip(room / LIMIT_MARGIN, np.sqrt(W_MIN), 1.0) ** 2


def task_to_joint(jac: np.ndarray, a: np.ndarray, q: np.ndarray, q_home: np.ndarray, dt: float,
                  dq_lim: np.ndarray, base: np.ndarray | None = None, lo: np.ndarray | None = None,
                  hi: np.ndarray | None = None) -> np.ndarray:
    """jac (...,6,7), a (...,7), q (...,7), q_home (7,), dq_lim (7,) → Δq (...,7).

    base/lo/hi (the set-point being integrated and the command limits) enable joint-limit weighting.
    """
    a = np.clip(a, -1.0, 1.0)
    x = np.concatenate([a[..., 0:3] * V_LIN, a[..., 3:6] * W_ANG], axis=-1) * dt          # (...,6)
    s = 0.5 * (a[..., 6] + 1.0)
    post = (q_home - q) * (K_POST * dt) * s[..., None]
    w = np.ones(q.shape)
    dq = _weighted_step(jac, x, post, w)
    if lo is not None:
        w = limit_weights(dq, q if base is None else base, lo, hi)
        dq = _weighted_step(jac, x, post, w)
    ratio = np.max(np.abs(dq) / dq_lim, axis=-1, keepdims=True)
    return dq / np.maximum(ratio, 1.0)


def resolved_rate(e_p: np.ndarray, e_r: np.ndarray, k_pos: float = 5.0, k_rot: float = 5.0) -> np.ndarray:
    """Classical proportional law in the same action space: (...,3),(...,3) → (...,7) with full posture pull."""
    a_lin = np.clip(k_pos * e_p / V_LIN, -1, 1)
    a_ang = np.clip(k_rot * e_r / W_ANG, -1, 1)
    return np.concatenate([a_lin, a_ang, np.ones(e_p.shape[:-1] + (1,))], axis=-1)
