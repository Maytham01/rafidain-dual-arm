"""Learning the cooperation skills: cross-entropy search over the scenario parameters.

    python -m rafidain.coop.learn --task handover --generations 12

Each generation draws `pop` parameter sets around the current estimate; every set is
tried on `envs_per` stations whose robot physics, objects (pose, mass, grip friction)
and camera noise are all randomised; all `pop × envs_per` trials run in parallel in one
mujoco.batch.  The elite quarter by score (success first, then precision, then time)
moves the search distribution.  Result: runs/coop/<task>.json with the learned
parameters and the learning history.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from .. import spec as specmod
from .env import CoopConfig, CoopEnv
from .scenarios import SCENARIOS

OUT = specmod.ROOT / "runs" / "coop"


def score(task: str, res: dict) -> np.ndarray:
    """Per-trial score in [-0.5, 1.2]: success dominates, precision and time break ties."""
    s = res["success"].astype(float)
    t = 0.05 * np.clip(res["time"] / 10.0, 0, 3)
    if task == "handover":
        return s - 0.25 * np.clip(res["pos_err"] / 0.01, 0, 1) - 0.1 * np.clip(res["yaw_err"] / np.radians(5), 0, 1) - t
    if task == "carry":
        return (s - 0.25 * np.clip(res["pos_err"] / 0.01, 0, 1) - 0.1 * np.clip(res["yaw_err"] / np.radians(3), 0, 1)
                - 0.1 * np.clip(res["max_tilt"] / np.radians(5), 0, 1) - t)
    if task == "insert":
        return s + 0.2 * np.clip(res["depth"] / 0.025, 0, 1) - 0.2 * np.clip(res["radial"] / 0.003, 0, 1) - t
    raise KeyError(task)


def summarise(task: str, res: dict, mask=None) -> dict:
    m = np.ones(len(res["success"]), dtype=bool) if mask is None else mask
    out = {"trials": int(m.sum()), "success": float(res["success"][m].mean()),
           "hit_env": float(res["hit_env"][m].mean()), "hit_arms": float(res["hit_arms"][m].mean()),
           "time_s": float(np.median(res["time"][m]))}
    for k, scale, unit in (("pos_err", 1000, "mm"), ("yaw_err", 57.2958, "deg"), ("max_tilt", 57.2958, "deg"),
                           ("depth", 1000, "mm"), ("radial", 1000, "mm")):
        if k in res:
            v = res[k][m] * scale
            v = v[np.isfinite(v)]
            out[f"{k}_{unit}_median"] = float(np.median(v))
            out[f"{k}_{unit}_p90"] = float(np.percentile(v, 90))
    if "dropped" in res:
        out["dropped"] = float(res["dropped"][m].mean())
    return out


def cem(task: str, generations: int = 12, pop: int = 24, envs_per: int = 40, elite_frac: float = 0.25,
        seed: int = 0, verbose: bool = True) -> dict:
    cls = SCENARIOS[task]
    names = list(cls.PARAMS)
    lo = np.array([cls.PARAMS[k][1] for k in names])
    hi = np.array([cls.PARAMS[k][2] for k in names])
    x0 = (np.array([cls.PARAMS[k][0] for k in names]) - lo) / (hi - lo)     # normalised space [0, 1]
    mean, std = x0.copy(), np.full(len(names), 0.25)
    rng = np.random.default_rng(seed)
    env = CoopEnv(CoopConfig(task=task, num_envs=pop * envs_per, seed=seed, domain_rand=True))
    hist, best = [], None
    n_elite = max(2, int(round(pop * elite_frac)))
    for g in range(generations):
        t0 = time.time()
        x = np.clip(mean + std * rng.standard_normal((pop, len(names))), 0, 1)
        x[0] = mean                                                     # always re-evaluate the current estimate
        cand = lo + x * (hi - lo)
        params = {k: np.repeat(cand[:, j], envs_per) for j, k in enumerate(names)}
        res = cls(env, params).run(max_s=40)
        sc = score(task, res).reshape(pop, envs_per).mean(1)
        succ = res["success"].reshape(pop, envs_per).mean(1)
        order = np.argsort(-sc)
        elite = x[order[:n_elite]]
        mean = 0.3 * mean + 0.7 * elite.mean(0)
        std = np.maximum(0.3 * std + 0.7 * elite.std(0), 0.02)
        rec = {"generation": g, "mean_success": float(succ[0]), "best_success": float(succ[order[0]]),
               "pop_success": float(succ.mean()), "mean_score": float(sc[0]), "best_score": float(sc[order[0]]),
               "seconds": round(time.time() - t0, 1),
               "params": {k: float(v) for k, v in zip(names, lo + mean * (hi - lo))}}
        hist.append(rec)
        if best is None or sc[order[0]] > best["score"]:
            best = {"score": float(sc[order[0]]), "success": float(succ[order[0]]),
                    "params": {k: float(v) for k, v in zip(names, cand[order[0]])}}
        if verbose:
            print(f"[{task}] gen {g:2d} | estimate: success {succ[0]:.3f} score {sc[0]:.3f} | best {succ[order[0]]:.3f} "
                  f"| population {succ.mean():.3f} | {rec['seconds']} s", flush=True)
    learned = {k: float(v) for k, v in zip(names, lo + mean * (hi - lo))}
    out = {"task": task, "learned": learned, "default": {k: cls.PARAMS[k][0] for k in names},
           "bounds": {k: [cls.PARAMS[k][1], cls.PARAMS[k][2]] for k in names}, "history": hist, "best_sample": best,
           "settings": {"generations": generations, "pop": pop, "envs_per": envs_per, "seed": seed,
                        "trials": generations * pop * envs_per}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{task}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def evaluate(task: str, n: int = 512, seed: int = 1000) -> dict:
    """Default vs learned parameters on fresh randomised trials (a seed never used while learning)."""
    cls = SCENARIOS[task]
    learned = json.loads((OUT / f"{task}.json").read_text(encoding="utf-8"))["learned"]
    out = {}
    for label, params in (("default", None), ("learned", learned)):
        env = CoopEnv(CoopConfig(task=task, num_envs=n, seed=seed, domain_rand=True))
        res = cls(env, params).run(max_s=40)
        out[label] = summarise(task, res)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(SCENARIOS) + ["all"], default="all")
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--envs-per", type=int, default=40)
    ap.add_argument("--eval", type=int, default=512)
    a = ap.parse_args()
    tasks = list(SCENARIOS) if a.task == "all" else [a.task]
    report = {}
    for t in tasks:
        cem(t, a.generations, a.pop, a.envs_per)
        report[t] = evaluate(t, a.eval)
        print(json.dumps({t: report[t]}, indent=1), flush=True)
    path = OUT / "evaluation.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(report)
    path.write_text(json.dumps(old, indent=1), encoding="utf-8")
