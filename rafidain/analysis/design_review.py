"""Where does the arm design limit the work?  Two measurements behind docs/DESIGN_REVIEW.md.

    python -m rafidain.analysis.design_review

1. Failure attribution: which joint sits at its limit when a goal is missed (final controller,
   randomised physics, 1500 goals).
2. Table coverage: for every 4 cm cell of the table, can each arm put its tool there pointing straight
   down (the usual grasping posture) at 5 cm above the top, collision-free, by inverse kinematics from
   several seeds?  Also with a 30° tilt allowed.  Gives the reachable and the shared (two-arm) area.
"""
from __future__ import annotations

import json

import mujoco
import numpy as np

from .. import spec as specmod
from ..control.kinematics import solve_ik
from ..envs.dual_arm import DualArmEnv, EnvConfig
from ..model import mjcf
from ..model.index import RobotIndex


def failure_attribution(policy: str | None, goals: int = 1500, seed: int = 321) -> dict:
    from ..learn.evaluate import PolicyController, ZeroResidual
    sp = specmod.load()
    env = DualArmEnv(EnvConfig(num_envs=256, seed=seed))
    ctrl = PolicyController(policy, "cuda") if policy else ZeroResidual()
    obs, _ = env.reset()
    margin = np.radians(4.0)
    at_lim_fail, at_lim_ok, n_fail, n_ok, low_sv = np.zeros(14), np.zeros(14), 0, 0, [0, 0]
    done_goals = 0
    while done_goals < goals:
        obs, *_, info = env.step(ctrl(env, obs))
        gd = info["goal_done"]
        if not gd.any():
            continue
        q = env.qpos[gd][:, env.idx.qadr]
        near = (np.minimum(q - env.lo, env.hi - q) < margin)
        sv = np.linalg.svd(env.jacobians()[gd], compute_uv=False)[..., -1].min(axis=1)
        ok = info["success"][gd]
        at_lim_fail += near[~ok].sum(0)
        at_lim_ok += near[ok].sum(0)
        n_fail += int((~ok).sum())
        n_ok += int(ok.sum())
        low_sv[0] += int((sv[~ok] < 0.03).sum())
        low_sv[1] += int((sv[ok] < 0.03).sum())
        done_goals += int(gd.sum())
    names = [f"{s}_{j.name}" for s in ("r", "l") for j in sp.joints]
    per_joint = {j.name: {"failures_at_limit": float((at_lim_fail[i] + at_lim_fail[i + 7]) / max(n_fail, 1)),
                          "successes_at_limit": float((at_lim_ok[i] + at_lim_ok[i + 7]) / max(n_ok, 1)),
                          "range_deg": [round(np.degrees(j.lo)), round(np.degrees(j.hi))]}
                 for i, j in enumerate(sp.joints)}
    return {"goals": n_fail + n_ok, "failures": n_fail, "per_joint": per_joint,
            "near_singular_failures": low_sv[0] / max(n_fail, 1), "near_singular_successes": low_sv[1] / max(n_ok, 1)}


def table_coverage(step: float = 0.04, seeds: int = 6, tilt_deg: float = 30.0) -> dict:
    sp = specmod.load()
    m = mujoco.MjModel.from_xml_path(mjcf.model_path("sim"))
    d = mujoco.MjData(m)
    idx = RobotIndex(m, sp)
    tb = sp.station["table"]
    z = tb["height"] + 0.05
    xs = np.arange(tb["front_edge_x"] + step / 2, tb["front_edge_x"] + tb["size_x"], step)
    ys = np.arange(-tb["size_y"] / 2 + step / 2, tb["size_y"] / 2, step)
    rng = np.random.default_rng(0)
    lo, hi = sp.arr("lo"), sp.arr("hi")
    st = m.body("station").id
    arm_bodies = {s: set(idx[s].bodies.tolist()) | {m.body(f"{s}_finger_a").id, m.body(f"{s}_finger_b").id}
                  for s in ("r", "l")}

    def reachable(side, p, tilt):
        arm = idx[side]
        for k in range(seeds):
            yaw = rng.uniform(-np.pi, np.pi)
            t = np.radians(tilt) * (k % 3) / 2 if tilt else 0.0
            zt = np.array([np.sin(t) * np.cos(yaw), np.sin(t) * np.sin(yaw), -np.cos(t)])
            ya = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
            ya -= ya @ zt * zt
            ya /= np.linalg.norm(ya)
            r = np.column_stack([np.cross(ya, zt), ya, zt])
            q0 = sp.home if k == 0 else rng.uniform(lo, hi)
            d.qpos[:] = 0
            d.qpos[idx["r"].q_finger] = d.qpos[idx["l"].q_finger] = 0.02
            q, ok, ep, er = solve_ik(m, d, arm, p, r, q0=q0, q_rest=sp.home, iters=250, null_gain=0.1)
            if not ok:
                continue
            d.qpos[arm.qadr] = q
            other = idx["l" if side == "r" else "r"]
            d.qpos[other.qadr] = sp.home                         # the other arm parked at home
            mujoco.mj_forward(m, d)
            clash = False
            for c in d.contact[:d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (b1 in arm_bodies[side]) or (b2 in arm_bodies[side]):
                    clash = True
                    break
            if not clash:
                return True
        return False

    out = {}
    for tilt in (0.0, tilt_deg):
        grid = {s: np.zeros((len(xs), len(ys)), dtype=bool) for s in ("r", "l")}
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                for s in ("r", "l"):
                    grid[s][i, j] = reachable(s, np.array([x, y, z]), tilt)
        r, l = grid["r"], grid["l"]
        far = xs > tb["front_edge_x"] + tb["size_x"] / 2
        out[f"tilt_{int(tilt)}"] = {
            "right": float(r.mean()), "left": float(l.mean()), "either": float((r | l).mean()),
            "both": float((r & l).mean()), "near_half_either": float((r | l)[~far].mean()),
            "near_half_both": float((r & l)[~far].mean()), "far_half_either": float((r | l)[far].mean()),
            "max_x_reached_m": float(xs[(r | l).any(axis=1)].max() - tb["front_edge_x"]) if (r | l).any() else 0.0,
            "grid_right": r.astype(int).tolist(), "grid_left": l.astype(int).tolist()}
    out["xs"], out["ys"], out["z"] = xs.tolist(), ys.tolist(), z
    return out


if __name__ == "__main__":
    res = {"failure_attribution": failure_attribution("runs/final_policy.pt"), "table_coverage": table_coverage()}
    (specmod.ROOT / "docs" / "design_review.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    fa = res["failure_attribution"]
    print(f"{fa['goals']} goals, {fa['failures']} missed")
    for k, v in fa["per_joint"].items():
        print(f"  {k}: at its limit in {100 * v['failures_at_limit']:.0f} % of failures vs {100 * v['successes_at_limit']:.0f} % of successes  range {v['range_deg']}")
    print(f"  near-singular (σmin<0.03): failures {100 * fa['near_singular_failures']:.0f} %, successes {100 * fa['near_singular_successes']:.0f} %")
    for k in ("tilt_0", "tilt_30"):
        t = res["table_coverage"][k]
        print(f"table coverage {k}: right {100 * t['right']:.0f} % | left {100 * t['left']:.0f} % | either {100 * t['either']:.0f} % | "
              f"both {100 * t['both']:.0f} % | near half {100 * t['near_half_either']:.0f} % (both {100 * t['near_half_both']:.0f} %) | "
              f"far half {100 * t['far_half_either']:.0f} % | deepest reach {100 * t['max_x_reached_m']:.0f} cm from the front edge")
