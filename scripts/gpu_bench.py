"""Physics throughput: MuJoCo Warp on the GPU vs mujoco.batch on the CPU, same models, same step.

    python scripts/gpu_bench.py

One "env step" = 10 physics substeps (20 ms, the 50 Hz control period).  The drives get a fixed
set-point offset from home so the arms move and the contacts are realistic.
Writes docs/gpu_benchmark.json.
"""
import json
import pathlib
import time

import mujoco
import numpy as np
import warp as wp
from mujoco import batch as mjbatch

import mujoco_warp as mjw
from rafidain.model import mjcf

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUB = 10


def initial(mjm):
    d = mujoco.MjData(mjm)
    mujoco.mj_resetDataKeyframe(mjm, d, 0)
    mujoco.mj_forward(mjm, d)
    ctrl = d.ctrl.copy()
    pos_idx = [mjm.actuator_ctrladr[i] for i in range(len(mjm.actuator_ctrladr)) if mjm.actuator_ctrlnum[i] == 3]
    ctrl[pos_idx] += 0.15                         # move every joint a little
    return d, ctrl


def gpu(path, nworld, nconmax, njmax, steps=30):
    mjm = mujoco.MjModel.from_xml_path(path)
    d0, ctrl = initial(mjm)
    m = mjw.put_model(mjm)
    d = mjw.put_data(mjm, d0, nworld=nworld, nconmax=nconmax, njmax=njmax)
    wp.copy(d.ctrl, wp.array(np.tile(ctrl, (nworld, 1)), dtype=float))
    for _ in range(2):                            # compile kernels
        mjw.step(m, d)
    with wp.ScopedCapture() as cap:
        for _ in range(SUB):
            mjw.step(m, d)
    wp.capture_launch(cap.graph)
    wp.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    dt = (time.perf_counter() - t) / steps
    q = d.qpos.numpy()
    return nworld / dt, bool(np.isfinite(q).all())


def cpu(path, nsim, steps=30):
    mjm = mujoco.MjModel.from_xml_path(path)
    d0, ctrl = initial(mjm)
    b = mjbatch.Batch(mjm, nsim=nsim, nthread=0)
    b.reset(keyframe=0)
    b.bind("ctrl")[:] = ctrl
    b.step(nstep=SUB)
    t = time.perf_counter()
    for _ in range(steps):
        b.step(nstep=SUB)
    return nsim / ((time.perf_counter() - t) / steps)


if __name__ == "__main__":
    wp.init()
    cases = {"reach (two arms)": (mjcf.model_path("sim"), 16, 96),
             "insert (two arms + 2 objects, grasp contacts)": (mjcf.coop_path("insert", "sim"), 48, 256)}
    out = {}
    for name, (path, ncon, nj) in cases.items():
        row = {"cpu_1024": cpu(path, 1024)}
        print(f"{name}: CPU 1024 sims  {row['cpu_1024']:9.0f} env-steps/s", flush=True)
        for nw in (1024, 4096, 8192, 16384):
            try:
                v, ok = gpu(path, nw, ncon, nj)
                row[f"gpu_{nw}"] = v
                print(f"{name}: GPU {nw:5d} worlds {v:9.0f} env-steps/s  (x{v / row['cpu_1024']:.1f})  finite={ok}", flush=True)
            except Exception as e:                # out of memory etc.
                print(f"{name}: GPU {nw} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
                break
        out[name] = row
    (ROOT / "docs" / "gpu_benchmark.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
