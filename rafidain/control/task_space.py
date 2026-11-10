"""Task-space action layer (resolved-rate / differential IK with null-space posture).

Per arm the action is 7 numbers in [-1, 1]:
    a[0:3]  tool linear velocity   × V_LIN   [m/s]   (world frame)
    a[3:6]  tool angular velocity  × W_ANG   [rad/s] (world frame)
    a[6]    posture strength s = (a6 + 1)/2 ∈ [0, 1]: pull towards the home posture
            inside the null space of the tool task (the elbow "swivel")
and is turned into a joint set-point increment

    Δq = J⁺_λ · [v; ω]·dt  +  (I − J⁺_μ J) · k_post·s·(q_home − q)·dt ,   μ ≪ λ
    J⁺_λ = Jᵀ (J Jᵀ + λ² I)⁻¹                 (damped least squares, singularity-robust)

then uniformly scaled so that no joint exceeds its rated speed.  The same function
is implemented in the firmware (rf_apply_action) and checked against this one.
"""
from __future__ import annotations

import numpy as np

V_LIN = 0.50      # m/s
W_ANG = 1.80      # rad/s
LAMBDA = 0.05     # DLS damping of the task inverse
LAMBDA_NULL = 0.002  # damping of the null-space projector (eigenvalues λ²/(σ²+λ²) stay in [0, 1])
K_POST = 1.5      # 1/s


def jacobian_from_frames(p_tcp: np.ndarray, anchors: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Geometric Jacobian of revolute joints. p_tcp (...,3), anchors/axes (...,7,3) → (...,6,7)."""
    jp = np.cross(axes, p_tcp[..., None, :] - anchors)            # (...,7,3)
    return np.concatenate([np.swapaxes(jp, -1, -2), np.swapaxes(axes, -1, -2)], axis=-2)


def task_to_joint(jac: np.ndarray, a: np.ndarray, q: np.ndarray, q_home: np.ndarray, dt: float,
                  dq_lim: np.ndarray) -> np.ndarray:
    """jac (...,6,7), a (...,7), q (...,7), q_home (7,), dq_lim (7,) → Δq (...,7)."""
    a = np.clip(a, -1.0, 1.0)
    x = np.concatenate([a[..., 0:3] * V_LIN, a[..., 3:6] * W_ANG], axis=-1) * dt          # (...,6)
    jjt = jac @ np.swapaxes(jac, -1, -2) + LAMBDA**2 * np.eye(6)
    sol = np.linalg.solve(jjt, jac)                                                       # (...,6,7) = (JJᵀ+λ²I)⁻¹ J
    jpinv = np.swapaxes(sol, -1, -2)                                                      # (...,7,6)
    dq = (jpinv @ x[..., None])[..., 0]
    # a damped inverse is not a projector: its leak λ²/(σ²+λ²) would bias the tool → separate, nearly exact projector
    jjt0 = jac @ np.swapaxes(jac, -1, -2) + LAMBDA_NULL**2 * np.eye(6)
    null = np.eye(7) - np.swapaxes(np.linalg.solve(jjt0, jac), -1, -2) @ jac
    s = 0.5 * (a[..., 6] + 1.0)
    post = (q_home - q) * (K_POST * dt) * s[..., None]
    dq = dq + (null @ post[..., None])[..., 0]
    ratio = np.max(np.abs(dq) / dq_lim, axis=-1, keepdims=True)
    return dq / np.maximum(ratio, 1.0)


def resolved_rate(e_p: np.ndarray, e_r: np.ndarray, k_pos: float = 5.0, k_rot: float = 5.0) -> np.ndarray:
    """Classical proportional law in the same action space: (...,3),(...,3) → (...,7) with full posture pull."""
    a_lin = np.clip(k_pos * e_p / V_LIN, -1, 1)
    a_ang = np.clip(k_rot * e_r / W_ANG, -1, 1)
    return np.concatenate([a_lin, a_ang, np.ones(e_p.shape[:-1] + (1,))], axis=-1)
