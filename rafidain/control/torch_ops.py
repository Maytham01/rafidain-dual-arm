"""PyTorch mirrors of the control layer (control/task_space.py, control/kinematics.py) for the GPU environment.

Same mathematics, batched on the GPU.  The 6×6 solves run in float64 (tiny matrices, and the
null-space projector uses μ = 0.002, i.e. a regularisation of 4·10⁻⁶ that float32 cannot resolve);
everything else stays in float32 like the physics.  tests/test_gpu.py checks every function against
its NumPy original.
"""
from __future__ import annotations

import torch

from .task_space import K_POST, LAMBDA, LAMBDA_NULL, LIMIT_MARGIN, V_LIN, W_ANG, W_MIN


def mat_to_quat(r: torch.Tensor) -> torch.Tensor:
    m00, m11, m22 = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    cand = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    k = torch.argmax(cand, dim=-1)
    s = 2.0 * torch.sqrt(torch.clamp(torch.gather(cand, -1, k[..., None])[..., 0], min=1e-12))
    d10, d01, d20, d02, d21, d12 = r[..., 1, 0], r[..., 0, 1], r[..., 2, 0], r[..., 0, 2], r[..., 2, 1], r[..., 1, 2]
    q0 = torch.stack([0.25 * s, (d21 - d12) / s, (d02 - d20) / s, (d10 - d01) / s], -1)
    q1 = torch.stack([(d21 - d12) / s, 0.25 * s, (d01 + d10) / s, (d02 + d20) / s], -1)
    q2 = torch.stack([(d02 - d20) / s, (d01 + d10) / s, 0.25 * s, (d12 + d21) / s], -1)
    q3 = torch.stack([(d10 - d01) / s, (d02 + d20) / s, (d12 + d21) / s, 0.25 * s], -1)
    q = torch.stack([q0, q1, q2, q3], -2)
    q = torch.gather(q, -2, k[..., None, None].expand(*k.shape, 1, 4))[..., 0, :]
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    return q / q.norm(dim=-1, keepdim=True)


def rotvec(r: torch.Tensor) -> torch.Tensor:
    """Log map SO(3) → ℝ³ with the same branches as kinematics.rotvec_from_mat."""
    tr = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    ang = torch.acos(torch.clamp((tr - 1.0) / 2.0, -1.0, 1.0))
    v = torch.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    s = torch.sin(ang)
    ok = s > 1e-4
    out = torch.where(ok[..., None], v * (ang / (2.0 * torch.where(ok, s, torch.ones_like(s))))[..., None], 0.5 * v)
    near_pi = (~ok) & (ang > 1.0)
    if bool(near_pi.any()):
        q = mat_to_quat(r[near_pi])
        sn = q[..., 1:].norm(dim=-1, keepdim=True)
        out[near_pi] = q[..., 1:] / torch.clamp(sn, min=1e-12) * (2 * torch.atan2(sn, q[..., :1]))
    return out


def rot_error(r_des: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return rotvec(r_des @ r.transpose(-1, -2))


def rot6d(r: torch.Tensor) -> torch.Tensor:
    return torch.cat([r[..., :, 0], r[..., :, 1]], -1)


def jacobian_from_frames(p_tcp, anchors, axes):
    jp = torch.cross(axes, p_tcp[..., None, :] - anchors, dim=-1)
    return torch.cat([jp.transpose(-1, -2), axes.transpose(-1, -2)], -2)


def _weighted_step(jac, x, post, w):
    eye = torch.eye(6, dtype=jac.dtype, device=jac.device)
    jw = jac * w[..., None, :]
    a = jw @ jac.transpose(-1, -2)
    jpinv = torch.linalg.solve(a + LAMBDA**2 * eye, jw).transpose(-1, -2)
    jpinv0 = torch.linalg.solve(a + LAMBDA_NULL**2 * eye, jw).transpose(-1, -2)
    null = torch.eye(7, dtype=jac.dtype, device=jac.device) - jpinv0 @ jac
    return (jpinv @ x[..., None])[..., 0] + (null @ (w * post)[..., None])[..., 0]


def task_to_joint(jac, a, q, q_home, dt, dq_lim, base, lo, hi):
    """Float64 mirror of task_space.task_to_joint (with joint-limit weighting)."""
    f64 = torch.float64
    jac, a, q, base = jac.to(f64), a.to(f64), q.to(f64), base.to(f64)
    q_home, dq_lim, lo, hi = q_home.to(f64), dq_lim.to(f64), lo.to(f64), hi.to(f64)
    a = torch.clamp(a, -1.0, 1.0)
    x = torch.cat([a[..., 0:3] * V_LIN, a[..., 3:6] * W_ANG], -1) * dt
    s = 0.5 * (a[..., 6] + 1.0)
    post = (q_home - q) * (K_POST * dt) * s[..., None]
    dq = _weighted_step(jac, x, post, torch.ones_like(q))
    room = torch.where(dq > 0, hi - base, base - lo)
    w = torch.clamp(room / LIMIT_MARGIN, W_MIN ** 0.5, 1.0) ** 2
    dq = _weighted_step(jac, x, post, w)
    ratio = torch.clamp((dq.abs() / dq_lim).amax(-1, keepdim=True), min=1.0)
    return (dq / ratio).to(torch.float32)


def resolved_rate(e_p, e_r, k_pos=5.0, k_rot=5.0):
    a_lin = torch.clamp(k_pos * e_p / V_LIN, -1, 1)
    a_ang = torch.clamp(k_rot * e_r / W_ANG, -1, 1)
    return torch.cat([a_lin, a_ang, torch.ones_like(e_p[..., :1])], -1)
