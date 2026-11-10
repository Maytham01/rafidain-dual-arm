"""Head-to-head evaluation of controllers on the randomised batch of stations.

    python -m rafidain.learn.evaluate --policy runs/reach_v1/model_last.pt

Controllers
    policy      classical resolved-rate law + learned residual (deterministic)
    classic_rr  the resolved-rate law alone (residual = 0)
    classic     industrial baseline: damped-least-squares IK with null-space posture
                → rate-limited joint set-point ramp (same drives, same feed-forward)

Both act through exactly the same interface, on the same goals, with the same
domain randomisation, sensor noise and latency.  Accuracy is measured at the
moment a goal is replaced (4 s after it appeared).
"""
from __future__ import annotations

import argparse
import json

import mujoco
import numpy as np
import torch

from .. import spec as specmod
from ..control.kinematics import solve_ik
from ..envs.dual_arm import DualArmEnv, EnvConfig
from .ppo import DeployPolicy, load_policy


class PolicyController:
    name = "policy"

    def __init__(self, path, device="cpu"):
        self.net = DeployPolicy(load_policy(path, device)).eval()
        self.dev = device

    def reset(self, env, ids):
        pass

    def __call__(self, env, obs):
        with torch.no_grad():
            return self.net(torch.from_numpy(obs).to(self.dev)).cpu().numpy()


class ClassicController:
    """IK at every new goal, then a joint ramp at the rated speed."""
    name = "classic"

    def __init__(self, env: DualArmEnv):
        self.m = env.model
        self.d = mujoco.MjData(env.model)
        self.q_goal = np.zeros((env.n, 14))
        self.goal_seen = np.full(env.n, -1, dtype=np.int64)
        self.goal_tick = np.zeros(env.n, dtype=np.int64)
        self.ik_ok = []

    def _solve(self, env, i):
        q = env.qpos[i, env.idx.qadr].copy()
        out = q.copy()
        self.d.qpos[:] = env.qpos[i]
        for a, side in enumerate(("r", "l")):
            arm = env.idx[side]
            sl = slice(7 * a, 7 * a + 7)
            qs, ok, ep, er = solve_ik(self.m, self.d, arm, env.goal_pos[i, a], env.goal_rot[i, a], q0=q[sl], q_rest=q[sl],
                                      lo=env.lo_cmd[sl], hi=env.hi_cmd[sl], iters=300, null_gain=0.1)
            out[sl] = qs
            self.ik_ok.append(ok)
        self.q_goal[i] = out

    def reset(self, env, ids):
        self.goal_seen[ids] = -1

    def __call__(self, env, obs):
        # a new goal: same bank index is not enough (it can repeat) → track goal changes via the env's goal arrays
        key = np.round(env.goal_pos.reshape(env.n, -1).sum(1) * 1e6).astype(np.int64)
        for i in np.nonzero(key != self.goal_seen)[0]:
            self._solve(env, i)
            self.goal_seen[i] = key[i]
        return np.clip((self.q_goal - env.q_des) / env.dq_max, -1.0, 1.0)


def run(env: DualArmEnv, ctrl, goals: int, record_env: int = 0) -> dict:
    obs, _ = env.reset()
    ctrl.reset(env, np.arange(env.n))
    pe, re, ok, t_reach, hits = [], [], [], [], 0
    first_ok = np.full(env.n, -1, dtype=np.int64)
    goal_start = np.zeros(env.n, dtype=np.int64)
    tau_max = np.zeros(14)
    trace = {"t": [], "pos_err": [], "rot_err": []}
    step = 0
    while len(pe) < goals:
        a = ctrl(env, obs)
        obs, _, r, term, trunc, info = env.step(a)
        step += 1
        tau_max = np.maximum(tau_max, info["tau_ratio"].max(axis=0))
        succ = info["success"]
        new = succ & (first_ok < 0)
        first_ok[new] = step - goal_start[new]
        trace["t"].append(step * env.dt)
        trace["pos_err"].append(info["pos_err"][record_env].tolist())
        trace["rot_err"].append(info["rot_err"][record_env].tolist())
        gd = info["goal_done"]
        for i in np.nonzero(gd)[0]:
            pe.append(info["pos_err"][i].tolist())
            re.append(info["rot_err"][i].tolist())
            ok.append(bool(succ[i]))
            t_reach.append(first_ok[i] * env.dt if first_ok[i] >= 0 else np.nan)
        hit = info["hit"] & info["done"]
        hits += int(hit.sum())
        restart = gd | info["done"]
        first_ok[restart] = -1
        goal_start[restart] = step
        if info["done"].any():
            ctrl.reset(env, np.nonzero(info["done"])[0])
    pe, re = np.array(pe), np.array(re)
    tr = np.array(t_reach, dtype=float)
    return {"controller": ctrl.name, "goals": len(pe),
            "success_rate": float(np.mean(ok)),
            "pos_err_mm": {"median": 1e3 * float(np.median(pe)), "p90": 1e3 * float(np.percentile(pe, 90)),
                           "mean": 1e3 * float(pe.mean())},
            "rot_err_deg": {"median": float(np.degrees(np.median(re))), "p90": float(np.degrees(np.percentile(re, 90)))},
            "time_to_reach_s": {"median": float(np.nanmedian(tr)) if np.isfinite(tr).any() else None,
                                "reached_fraction": float(np.isfinite(tr).mean())},
            "collisions": hits, "collisions_per_goal": hits / max(len(pe), 1),
            "peak_torque_over_rated": tau_max.round(3).tolist(),
            "trace": trace}


class ZeroResidual:
    """Residual environment with no correction = the classical resolved-rate controller."""
    name = "classic_rr"

    def reset(self, env, ids):
        pass

    def __call__(self, env, obs):
        return np.zeros((env.n, 14))


def evaluate(policy: str | None, n_envs: int = 256, goals: int = 1500, seed: int = 123, dr: bool = True) -> dict:
    base = dict(num_envs=n_envs, seed=seed, domain_rand=dr, obs_noise=True, p_reset_home=0.4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    plan = []
    if policy:
        plan.append((EnvConfig(**base, action_space="task", residual=True), lambda env: PolicyController(policy, dev)))
    plan.append((EnvConfig(**base, action_space="task", residual=True), lambda env: ZeroResidual()))
    plan.append((EnvConfig(**base, action_space="joint", residual=False), lambda env: ClassicController(env)))
    out = {}
    for cfg, make in plan:
        env = DualArmEnv(cfg)
        c = make(env)
        res = run(env, c, goals)
        if isinstance(c, ClassicController):
            res["ik_converged"] = float(np.mean(c.ik_ok)) if c.ik_ok else None
        out[c.name] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--goals", type=int, default=1500)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = evaluate(a.policy, a.envs, a.goals, dr=not a.no_dr)
    for k, v in res.items():
        print(json.dumps({kk: vv for kk, vv in v.items() if kk != "trace"}, indent=1))
    out = a.out or str(specmod.ROOT / "docs" / "evaluation.json")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
