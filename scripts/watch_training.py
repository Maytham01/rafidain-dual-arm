"""Live training window: 36 of the stations that are being trained right now, plus the learning curves.

    python scripts/watch_training.py --run runs/reach_v6

The trainer (rafidain/learn/ppo.py) writes the state of its first 36 stations to <run>/live.bin after every
step; this window only reads it, so watching does not slow the training down.  Each station has its own
randomised physics (masses, friction, gains, latency) and explores with the policy's noise — what you see is
the actual training batch, including resets and the occasional collision that ends an episode.
"""
import argparse
import csv
import json
import math
import os
import pathlib
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

try:                                   # run below the trainer: its 20 synchronised threads must never wait for us
    import psutil
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
except Exception:
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)   # IDLE
    except Exception:
        pass

import mujoco
import mujoco.viewer
import numpy as np

from rafidain.model import mjcf

ROOT = pathlib.Path(__file__).resolve().parents[1]
HEADER = 6


def read_log(path: pathlib.Path):
    try:
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
    except (OSError, csv.Error):
        return []
    return rows


def fnum(r, k):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return math.nan


def make_figure(title, rows, key, scale, color, ymin=None):
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = "iteration"
    fig.flg_extend = 1
    fig.gridsize = np.array([3, 3])
    fig.figurergba = np.array([0.08, 0.09, 0.11, 0.85])
    fig.panergba = np.array([0.10, 0.11, 0.13, 0.85])
    fig.linergb[0] = color
    fig.linewidth = 2.5
    pts = [(fnum(r, "iter"), fnum(r, key) * scale) for r in rows]
    pts = [(x, y) for x, y in pts if np.isfinite(x) and np.isfinite(y)]
    if len(pts) > 600:
        step = len(pts) // 600 + 1
        pts = pts[::step]
    if pts:
        # running mean over 10 points so the curve reads as a trend
        ys = np.array([p[1] for p in pts])
        ker = np.ones(10) / 10
        sm = np.convolve(np.r_[np.full(9, ys[0]), ys], ker, mode="valid")
        n = len(pts)
        fig.linepnt[0] = n
        for i, (x, _) in enumerate(pts):
            fig.linedata[0][2 * i] = x
            fig.linedata[0][2 * i + 1] = sm[i]
        if ymin is not None:
            fig.range[1][0] = ymin
            fig.flg_ticklabel[1] = 1
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/reach_v6")
    a = ap.parse_args()
    run = ROOT / a.run
    live = run / "live.bin"
    print(f"waiting for {live} …")
    while not live.exists() or live.stat().st_size < HEADER * 8:
        time.sleep(0.5)
    mm = np.memmap(live, dtype=np.float64, mode="r")
    try:
        conf = json.loads((run / "config.json").read_text(encoding="utf-8"))
        n_par = conf["env"]["num_envs"]
        where = "GPU (MuJoCo Warp)" if conf["ppo"].get("gpu") else "CPU (mujoco.batch)"
    except Exception:
        n_par, where = "?", "?"
    n, nq, nm = (int(v) for v in mm[1:4])
    m = mujoco.MjModel.from_xml_path(mjcf.farm_path(n))
    m.light_castshadow[:] = 0          # a monitoring window: no shadows / reflections, so it costs the
    m.mat_reflectance[:] = 0           # training (which needs every core) as little as possible
    d = mujoco.MjData(m)
    offsets = np.array([m.body(f"e{k}_station").pos for k in range(n)])
    assert m.nq == n * nq and m.nmocap == n * nm, "farm model and stream do not match"
    last, rows, t_log = -1, [], 0.0
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        cols = int(math.ceil(math.sqrt(n)))
        v.cam.lookat[:] = (0.4, 0.0, 0.8)
        v.cam.distance = cols * 2.4 + 1.5
        v.cam.azimuth, v.cam.elevation = 200.0, -38.0
        while v.is_running():
            t0 = time.perf_counter()
            c = mm[0]
            if c != last:
                last = c
                o = HEADER
                q = np.array(mm[o:o + n * nq])
                o += n * nq
                mp = np.array(mm[o:o + n * nm * 3]).reshape(n, nm, 3)
                o += n * nm * 3
                mq = np.array(mm[o:o + n * nm * 4]).reshape(-1, 4)
                with v.lock():
                    d.qpos[:] = q
                    d.mocap_pos[:] = (mp + offsets[:, None, :]).reshape(-1, 3)
                    d.mocap_quat[:] = mq
                    mujoco.mj_kinematics(m, d)
            if time.perf_counter() - t_log > 2.0:
                t_log = time.perf_counter()
                rows = read_log(run / "log.csv")
                it, samples = int(mm[4]), mm[5]
                last_row = next((r for r in reversed(rows) if r.get("success")), {})
                left = "RAFIDAIN R7 — live training\\nstations shown\\nstations training\\niteration\\nsimulated samples\\n" \
                       "goals reached (with exploration noise)\\nmedian position error\\nexploration noise std"
                right = (f"\\n{n}\\n{n_par} in parallel on the {where}\\n{it}\\n{samples / 1e6:.2f} M\\n"
                         f"{100 * fnum(last_row, 'success'):.1f} %\\n{1000 * fnum(last_row, 'pos_err_med'):.1f} mm\\n"
                         f"{fnum(last_row, 'std'):.3f}")
                v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              left.replace("\\n", "\n"), right.replace("\\n", "\n"))])
                vp = v.viewport
                if vp is not None and rows:
                    w, h = vp.width // 4, vp.height // 4
                    f1 = make_figure("goals reached [%]", rows, "success", 100.0, np.array([0.16, 0.47, 0.84]), ymin=0)
                    f2 = make_figure("median position error [mm]", rows, "pos_err_med", 1000.0, np.array([0.92, 0.41, 0.20]), ymin=0)
                    v.set_figures([(mujoco.MjrRect(vp.width - w - 10, vp.height - h - 10, w, h), f1),
                                   (mujoco.MjrRect(vp.width - w - 10, vp.height - 2 * h - 20, w, h), f2)])
            v.sync()
            dt = 1 / 30 - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
