"""Bank of feasible bimanual configurations.

Targets are never sampled in Cartesian space (which would give unreachable or
self-colliding goals).  Instead both arms are put in random joint configurations,
the full collision model is evaluated, and only configurations in which nothing
touches and both tools are in the working volume are kept.  The tool poses of a
kept configuration are, by construction, a goal that the two arms can reach at
the same time.  The bank is cached on disk, keyed by the model.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import mujoco
import numpy as np

from .. import spec as specmod
from ..model.index import RobotIndex


@dataclass
class Bank:
    q: np.ndarray        # (M, 14)  joint configuration, right arm then left arm
    pos: np.ndarray      # (M, 2, 3) TCP positions
    rot: np.ndarray      # (M, 2, 3, 3) TCP orientations
    table: np.ndarray    # (M,) both tools are in the tabletop working volume

    def __len__(self) -> int:
        return len(self.q)

    def sample(self, rng: np.random.Generator, n: int, p_table: float = 0.7) -> np.ndarray:
        """Indices of n entries; a fraction p_table of them from the tabletop volume."""
        t_idx = np.nonzero(self.table)[0]
        f_idx = np.nonzero(~self.table)[0]
        use_t = rng.random(n) < p_table
        out = np.empty(n, dtype=np.int64)
        out[use_t] = rng.choice(t_idx, size=int(use_t.sum()))
        out[~use_t] = rng.choice(f_idx if len(f_idx) else t_idx, size=int((~use_t).sum()))
        return out


def _in_front(p: np.ndarray, side_sign: float, tb: dict) -> bool:
    """Loose working volume of one arm: in front of the torso, above the table, on its own side (+ overlap)."""
    y = p[1] * side_sign          # > 0: own side
    return (0.12 < p[0] < 0.85) and (-0.22 < y < 0.80) and (tb["height"] + 0.03 < p[2] < 1.60)


def _on_table(p: np.ndarray, z_tool: np.ndarray, side_sign: float, tb: dict) -> bool:
    y = p[1] * side_sign
    x0 = tb["front_edge_x"]
    return (x0 + 0.02 < p[0] < x0 + 0.58) and (-0.12 < y < 0.55) and (tb["height"] + 0.03 < p[2] < tb["height"] + 0.50) \
        and (z_tool[2] < 0.35)    # the tool does not point upwards


def build_bank(model: mujoco.MjModel, n_table: int = 12000, n_free: int = 6000, seed: int = 0,
               margin: float = 0.06, verbose: bool = True) -> Bank:
    sp = specmod.load()
    idx = RobotIndex(model, sp)
    d = mujoco.MjData(model)
    tb = sp.station["table"]
    lo, hi = sp.arr("lo"), sp.arr("hi")
    span = hi - lo
    lo_s, hi_s = lo + margin * span, hi - margin * span
    rng = np.random.default_rng(seed)
    r, l = idx["r"], idx["l"]
    q_all, pos_all, rot_all, tab_all = [], [], [], []
    got_t = got_f = tried = 0
    # one-arm pre-filter: an arm configuration is useful only if its tool is in the working volume
    def one_arm(arm, sign):
        while True:
            q = rng.uniform(lo_s, hi_s)
            d.qpos[arm.qadr] = q
            mujoco.mj_kinematics(model, d)
            p = d.site_xpos[arm.tcp]
            if _in_front(p, sign, tb):
                return q
    while got_t < n_table or got_f < n_free:
        tried += 1
        d.qpos[:] = model.key_qpos[0]
        qr = one_arm(r, -1.0)
        ql = one_arm(l, +1.0)
        d.qpos[r.qadr], d.qpos[l.qadr] = qr, ql
        mujoco.mj_kinematics(model, d)
        mujoco.mj_collision(model, d)
        if d.ncon:
            continue
        pr, pl = d.site_xpos[r.tcp].copy(), d.site_xpos[l.tcp].copy()
        rr, rl = d.site_xmat[r.tcp].reshape(3, 3).copy(), d.site_xmat[l.tcp].reshape(3, 3).copy()
        table = _on_table(pr, rr[:, 2], -1.0, tb) and _on_table(pl, rl[:, 2], +1.0, tb)
        if table:
            if got_t >= n_table:
                continue
            got_t += 1
        else:
            if got_f >= n_free:
                continue
            got_f += 1
        q_all.append(np.concatenate([qr, ql]))
        pos_all.append(np.stack([pr, pl]))
        rot_all.append(np.stack([rr, rl]))
        tab_all.append(table)
    if verbose:
        print(f"[bank] {got_t} tabletop + {got_f} free bimanual goals from {tried} collision-checked configurations")
    return Bank(np.array(q_all), np.array(pos_all), np.array(rot_all), np.array(tab_all, dtype=bool))


def load_bank(model: mujoco.MjModel, xml_path: str, **kw) -> Bank:
    """Cached bank for this exact model file."""
    h = hashlib.sha1(open(xml_path, "rb").read() + repr(sorted(kw.items())).encode()).hexdigest()[:12]
    cache = specmod.ASSETS / "cache"
    cache.mkdir(exist_ok=True)
    f = cache / f"bank_{h}.npz"
    if f.exists():
        z = np.load(f)
        return Bank(z["q"], z["pos"], z["rot"], z["table"])
    b = build_bank(model, **kw)
    np.savez_compressed(f, q=b.q, pos=b.pos, rot=b.rot, table=b.table)
    return b
