"""Batched rigid-body helpers for the cooperation scenarios (all arrays carry leading batch dimensions)."""
from __future__ import annotations

import numpy as np

from ..control.kinematics import rotvec_from_mat


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(…,4) MuJoCo quaternions (w,x,y,z) → (…,3,3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_to_quat(r: np.ndarray) -> np.ndarray:
    """(…,3,3) → (…,4) (w,x,y,z), vectorised Shepperd method (picks the largest of w², x², y², z²)."""
    r = np.asarray(r, dtype=float)
    m00, m11, m22 = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    cand = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    k = np.argmax(cand, axis=-1)
    s = 2.0 * np.sqrt(np.maximum(np.take_along_axis(cand, k[..., None], -1)[..., 0], 1e-12))
    d10, d01 = r[..., 1, 0], r[..., 0, 1]
    d20, d02 = r[..., 2, 0], r[..., 0, 2]
    d21, d12 = r[..., 2, 1], r[..., 1, 2]
    q0 = np.stack([0.25 * s, (d21 - d12) / s, (d02 - d20) / s, (d10 - d01) / s], -1)
    q1 = np.stack([(d21 - d12) / s, 0.25 * s, (d01 + d10) / s, (d02 + d20) / s], -1)
    q2 = np.stack([(d02 - d20) / s, (d01 + d10) / s, 0.25 * s, (d12 + d21) / s], -1)
    q3 = np.stack([(d10 - d01) / s, (d02 + d20) / s, (d12 + d21) / s, 0.25 * s], -1)
    q = np.choose(k[..., None], [q0, q1, q2, q3])
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def exp_so3(v: np.ndarray) -> np.ndarray:
    """(…,3) rotation vectors → (…,3,3) (Rodrigues)."""
    v = np.asarray(v, dtype=float)
    th = np.linalg.norm(v, axis=-1, keepdims=True)
    k = v / np.where(th < 1e-12, 1.0, th)
    kx = np.zeros(v.shape[:-1] + (3, 3))
    kx[..., 0, 1], kx[..., 0, 2] = -k[..., 2], k[..., 1]
    kx[..., 1, 0], kx[..., 1, 2] = k[..., 2], -k[..., 0]
    kx[..., 2, 0], kx[..., 2, 1] = -k[..., 1], k[..., 0]
    th = th[..., None]
    return np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * (kx @ kx)


def rot_z(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    z, o = np.zeros_like(yaw), np.ones_like(yaw)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def frame_from_zy(z: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Rotation whose z axis is z and whose y axis is y_hint made orthogonal to z."""
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    y = y_hint - np.sum(y_hint * z, -1, keepdims=True) * z
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    x = np.cross(y, z)
    return np.stack([x, y, z], -1)


def nearer(r_cur: np.ndarray, r_a: np.ndarray, r_b: np.ndarray) -> np.ndarray:
    """Pick, per batch element, the candidate rotation closer to the current one (avoids wrist wind-up)."""
    da = np.trace(np.swapaxes(r_cur, -1, -2) @ r_a, axis1=-2, axis2=-1)
    db = np.trace(np.swapaxes(r_cur, -1, -2) @ r_b, axis1=-2, axis2=-1)
    return np.where((da >= db)[..., None, None], r_a, r_b)


def tool_down(finger_axis: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """Tool pointing straight down, fingers closing along ±finger_axis (horizontal), sign chosen nearest r_cur."""
    down = np.zeros(finger_axis.shape)
    down[..., 2] = -1.0
    return nearer(r_cur, frame_from_zy(down, finger_axis), frame_from_zy(down, -finger_axis))


def compose(p1, r1, p2, r2):
    """T1 ∘ T2."""
    return p1 + (r1 @ p2[..., None])[..., 0], r1 @ r2


def inverse(p, r):
    rt = np.swapaxes(r, -1, -2)
    return -(rt @ p[..., None])[..., 0], rt


def min_jerk(s: np.ndarray):
    s = np.clip(s, 0.0, 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s), 30 * s * s * (1 - s) ** 2


def interp_pose(p0, r0, p1, r1, sigma):
    """Straight line in position, geodesic in rotation (sigma (…,) in [0,1])."""
    dv = rotvec_from_mat(r1 @ np.swapaxes(r0, -1, -2))                  # world-frame rotation r0 → r1
    p = p0 + (p1 - p0) * sigma[..., None]
    r = exp_so3(dv * sigma[..., None]) @ r0
    return p, r, dv


def tilt_angle(r: np.ndarray) -> np.ndarray:
    """Angle between a body's z axis and the world vertical."""
    return np.arccos(np.clip(r[..., 2, 2], -1.0, 1.0))


def yaw_of(r: np.ndarray) -> np.ndarray:
    return np.arctan2(r[..., 1, 0], r[..., 0, 0])
