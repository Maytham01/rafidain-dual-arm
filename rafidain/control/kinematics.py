"""Rotation utilities, forward kinematics helpers and redundancy-resolved inverse kinematics."""
from __future__ import annotations

import mujoco
import numpy as np

from ..model.index import ArmIndex


# ── SO(3) helpers (work on single matrices and on stacks [..., 3, 3]) ────────
def rotvec_from_mat(r: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) → ℝ³ (axis · angle); robust at 0 and at π."""
    r = np.asarray(r, dtype=float)
    single = r.ndim == 2
    rr = r[None] if single else r.reshape(-1, 3, 3)
    ang = np.arccos(np.clip((np.trace(rr, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
    v = np.stack([rr[:, 2, 1] - rr[:, 1, 2], rr[:, 0, 2] - rr[:, 2, 0], rr[:, 1, 0] - rr[:, 0, 1]], axis=-1)
    s = np.sin(ang)
    ok = s > 1e-4
    out = np.where(ok[:, None], v * (ang / (2.0 * np.where(ok, s, 1.0)))[:, None], 0.5 * v)
    for k in np.nonzero(~ok & (ang > 1.0))[0]:          # angle ≈ π: go through the quaternion
        q, w = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(rr[k]).ravel())
        mujoco.mju_quat2Vel(w, q, 1.0)
        out[k] = w
    return out[0] if single else out.reshape(r.shape[:-2] + (3,))


def rot_error(r_des: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Orientation error as a world-frame rotation vector that takes r onto r_des."""
    return rotvec_from_mat(np.matmul(r_des, np.swapaxes(r, -1, -2)))


def rot6d(r: np.ndarray) -> np.ndarray:
    """Continuous 6-D representation of a rotation (first two columns)."""
    return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)


def mat_from_rotvec(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    ang = np.linalg.norm(v)
    if ang < 1e-12:
        return np.eye(3)
    k = v / ang
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * kx + (1 - np.cos(ang)) * (kx @ kx)


# ── single-arm kinematics on an MjData ───────────────────────────────────────
def tcp_pose(data: mujoco.MjData, arm: ArmIndex) -> tuple[np.ndarray, np.ndarray]:
    return data.site_xpos[arm.tcp].copy(), data.site_xmat[arm.tcp].reshape(3, 3).copy()


def tcp_jacobian(model: mujoco.MjModel, data: mujoco.MjData, arm: ArmIndex) -> np.ndarray:
    """6×7 geometric Jacobian of the TCP (linear on top, angular below) w.r.t. the arm joints."""
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp, jr, arm.tcp)
    return np.vstack([jp[:, arm.dadr], jr[:, arm.dadr]])


def manipulability(jac: np.ndarray) -> float:
    return float(np.sqrt(max(np.linalg.det(jac @ jac.T), 0.0)))


def solve_ik(model: mujoco.MjModel, data: mujoco.MjData, arm: ArmIndex, p_des: np.ndarray, r_des: np.ndarray,
             q0: np.ndarray | None = None, q_rest: np.ndarray | None = None, lo=None, hi=None,
             iters: int = 200, damping: float = 0.02, null_gain: float = 0.3, tol_pos: float = 1e-5,
             tol_rot: float = 1e-4) -> tuple[np.ndarray, bool, float, float]:
    """Damped-least-squares IK with a null-space posture task.

    The 7th degree of freedom (the elbow swivel) is resolved by pulling the arm
    towards ``q_rest`` inside the null space of the task Jacobian, so the tool
    pose is never disturbed.  Returns (q, converged, position error, rotation error).
    ``data`` is used as scratch: only the kinematics of this arm are touched.
    """
    lo = model.jnt_range[model.dof_jntid[arm.dadr], 0] if lo is None else lo
    hi = model.jnt_range[model.dof_jntid[arm.dadr], 1] if hi is None else hi
    q = np.array(data.qpos[arm.qadr] if q0 is None else q0, dtype=float)
    q_rest = q.copy() if q_rest is None else np.asarray(q_rest, dtype=float)
    ep = er = np.inf
    for _ in range(iters):
        data.qpos[arm.qadr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        p, r = tcp_pose(data, arm)
        e = np.concatenate([p_des - p, rot_error(r_des, r)])
        ep, er = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
        if ep < tol_pos and er < tol_rot:
            return q, True, ep, er
        jac = tcp_jacobian(model, data, arm)
        q = q + limited_dls_step(jac, e, q, q_rest, lo, hi, damping, null_gain)
    return q, False, ep, er


def limited_dls_step(jac: np.ndarray, err: np.ndarray, q: np.ndarray, q_rest: np.ndarray, lo: np.ndarray,
                     hi: np.ndarray, damping: float = 0.02, null_gain: float = 0.3, max_step: float = 0.25) -> np.ndarray:
    """One damped-least-squares step that respects the joint limits.

    A joint that would leave its range is moved onto the limit and locked; the
    task is then re-solved with the remaining joints (active-set clamping), so
    the redundancy is used to keep converging instead of stalling on a limit.
    """
    n = len(q)
    free = np.ones(n, dtype=bool)
    dq = np.zeros(n)
    e = np.array(err, dtype=float)
    for _ in range(n):
        jf = jac[:, free]
        if jf.shape[1] == 0:
            break
        j_pinv = jf.T @ np.linalg.inv(jf @ jf.T + damping**2 * np.eye(jac.shape[0]))
        # exact projector for the posture task: a damped one would leak into the tool pose
        null = np.eye(jf.shape[1]) - np.linalg.pinv(jf, rcond=1e-3) @ jf
        dqf = j_pinv @ e + null @ (null_gain * (q_rest - q)[free])
        big = np.max(np.abs(dqf))
        if big > max_step:
            dqf *= max_step / big
        qn = q[free] + dqf
        bad = (qn < lo[free]) | (qn > hi[free])
        if not bad.any():
            dq[free] = dqf
            break
        ids = np.nonzero(free)[0][bad]
        for i, v in zip(ids, qn[bad]):
            dq[i] = np.clip(v, lo[i], hi[i]) - q[i]
            e = e - jac[:, i] * dq[i]
            free[i] = False
    return dq
