"""Live window and videos of the cooperation scenarios.

    python -m rafidain.coop.viz live  --task handover          # MuJoCo window, runs the scenario in a loop
    python -m rafidain.coop.viz video --task carry             # docs/media/coop_carry.mp4
    python -m rafidain.coop.viz farm  --task insert --copies 16
    python -m rafidain.coop.viz showcase                       # all scenarios in one film

The physics always runs in CoopEnv (the same code the parameters were learned in);
the visual models only receive the resulting state.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import time

import mujoco
import numpy as np

from .. import spec as specmod
from ..model import mjcf
from ..viz.render import Renderer, free_camera, write_video
from .env import CoopConfig, CoopEnv
from .scenarios import SCENARIOS

MEDIA = specmod.ROOT / "docs" / "media"
LEARNED = specmod.ROOT / "runs" / "coop"
TITLES = {"handover": "Handover in the air", "carry": "Carrying a tray together", "insert": "Hold & insert (1.5 mm clearance)"}


def learned_params(task: str) -> dict | None:
    p = LEARNED / f"{task}.json"
    return json.loads(p.read_text(encoding="utf-8"))["learned"] if p.exists() else None


def _copy_state(env: CoopEnv, m, d, i: int = 0, offset=None):
    d.qpos[:] = env.qpos[i]
    d.mocap_pos[:] = env.mocap_pos[i] + (0 if offset is None else offset)
    d.mocap_quat[:] = env.mocap_quat[i]
    mujoco.mj_kinematics(m, d)


def _caption(img: np.ndarray, lines: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    h = img.shape[0]
    size = max(18, h // 34)
    font = None
    for f in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(f):
            font = ImageFont.truetype(f, size)
            break
    font = font or ImageFont.load_default()
    pad = size // 2
    box_h = (size + 6) * len(lines) + pad * 2
    dr.rectangle([0, 0, img.shape[1], box_h], fill=(10, 12, 16, 150))
    for k, t in enumerate(lines):
        dr.text((pad * 2, pad + k * (size + 6)), t, fill=(240, 240, 236, 255) if k == 0 else (190, 205, 215, 255), font=font)
    return np.asarray(im)


# ── live window ──────────────────────────────────────────────────────────────
def live(task: str, params: dict | None = None, xray: bool = False):
    import mujoco.viewer
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    params = params or learned_params(task)
    env = CoopEnv(CoopConfig(task=task, num_envs=1, nthread=1, seed=int(time.time()) % 10000))
    m = mujoco.MjModel.from_xml_path(mjcf.coop_path(task, "xray" if xray else "vis"))
    d = mujoco.MjData(m)
    sc = SCENARIOS[task](env, params)
    episodes = wins = 0
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = (0.42, 0.0, 0.95)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.7, 160.0, -22.0
        while v.is_running():
            sc.reset()
            while v.is_running() and not sc.done.all():
                t0 = time.perf_counter()
                sc.step()
                ph = sc.phases[min(sc.ctx.phase[0], len(sc.phases) - 1)].name
                with v.lock():
                    _copy_state(env, m, d)
                v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              f"RAFIDAIN R7 — {TITLES[task]}\nphase\nepisode\nsuccess so far\nparameters",
                              f"\n{ph}\n{episodes + 1}\n{wins}/{episodes}\n{'learned' if params else 'default'}")])
                v.sync()
                dt = env.dt - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)
            if sc.done.all():
                res = sc.results(np.zeros(1, dtype=bool))
                episodes += 1
                wins += int(res["success"][0])
                end = time.perf_counter()
                while v.is_running() and time.perf_counter() - end < 1.0:
                    v.sync()
                    time.sleep(0.02)


# ── videos ───────────────────────────────────────────────────────────────────
def video(task: str, episodes: int = 3, width: int = 1920, height: int = 1080, fps: int = 25, seed: int = 21,
          out: pathlib.Path | None = None, params: dict | None = None) -> pathlib.Path:
    MEDIA.mkdir(parents=True, exist_ok=True)
    out = out or MEDIA / f"coop_{task}.mp4"
    params = params or learned_params(task)
    env = CoopEnv(CoopConfig(task=task, num_envs=1, seed=seed))
    m = mujoco.MjModel.from_xml_path(mjcf.coop_path(task, "vis"))
    d = mujoco.MjData(m)
    sc = SCENARIOS[task](env, params)
    per = max(1, int(round(1 / (fps * env.dt))))
    frames, wins = [], 0
    table_phases = ("approach", "descend", "grasp", "place", "drop", "lower", "release", "retreat", "carry")
    look, dist = np.array([0.45, 0.0, 0.85]), 1.4
    with Renderer(m, width, height) as r:
        for ep in range(episodes):
            sc.reset()
            k = 0
            while not sc.done.all() and k < 3000:
                sc.step()
                if k % per == 0:
                    _copy_state(env, m, d)
                    ph = sc.phases[min(sc.ctx.phase[0], len(sc.phases) - 1)].name
                    # follow the action: the table while picking / placing, the meeting point in the air otherwise
                    tcp, _ = env.tcp()
                    mid = tcp[0].mean(0)
                    tgt_look = np.array([mid[0], 0.6 * mid[1], 0.5 * (mid[2] + 0.8)]) if ph in table_phases else mid
                    tgt_dist = 1.35 if ph in table_phases else 0.85
                    look = look + 0.08 * (tgt_look - look)
                    dist = dist + 0.06 * (tgt_dist - dist)
                    u = (len(frames) % 500) / 500
                    cam = free_camera(lookat=tuple(look), distance=dist, azimuth=150 + 35 * math.sin(2 * math.pi * u),
                                      elevation=-22 + 6 * math.cos(2 * math.pi * u))
                    frames.append(_caption(r.render(d, cam), [f"{TITLES[task]}  ·  episode {ep + 1}/{episodes}",
                                                              f"phase: {ph}   ·   successes so far: {wins}/{ep}"]))
                k += 1
            res = sc.results(np.zeros(1, dtype=bool))
            wins += int(res["success"][0])
            for _ in range(fps // 2):
                frames.append(_caption(r.render(d, cam), [f"{TITLES[task]}  ·  episode {ep + 1}/{episodes}",
                                                          "result: " + ("SUCCESS" if res["success"][0] else "failed")
                                                          + f"   ·   successes so far: {wins}/{ep + 1}"]))
    write_video(out, frames, fps=fps)
    return out


def farm(task: str, copies: int = 16, width: int = 1920, height: int = 1080, fps: int = 25, seed: int = 31,
         out: pathlib.Path | None = None, params: dict | None = None) -> pathlib.Path:
    MEDIA.mkdir(parents=True, exist_ok=True)
    out = out or MEDIA / f"coop_farm_{task}.mp4"
    params = params or learned_params(task)
    env = CoopEnv(CoopConfig(task=task, num_envs=copies, seed=seed))
    p = specmod.ASSETS / f"rafidain_coop_farm_{task}_{copies}.xml"
    p.write_text(mjcf.make_xml(mjcf.ModelOptions(visual="lo", task=task, copies=copies)), encoding="utf-8")
    m = mujoco.MjModel.from_xml_path(str(p))
    d = mujoco.MjData(m)
    offsets = np.array([m.body(f"e{k}_station").pos for k in range(copies)])
    nm = env.model.nmocap
    sc = SCENARIOS[task](env, params)
    sc.reset()
    per = max(1, int(round(1 / (fps * env.dt))))
    cols = int(math.ceil(math.sqrt(copies)))
    frames, k = [], 0
    with Renderer(m, width, height) as r:
        while not sc.done.all() and k < 3000:
            sc.step()
            if k % per == 0:
                q = env.qpos.copy()
                for a in env.obj_qadr.values():          # free objects live in world coordinates: shift to their station
                    q[:, a:a + 3] += offsets
                d.qpos[:] = q.reshape(-1)
                d.mocap_pos[:] = (env.mocap_pos + offsets[:, None, :]).reshape(-1, 3)
                d.mocap_quat[:] = env.mocap_quat.reshape(-1, 4)
                mujoco.mj_kinematics(m, d)
                u = len(frames) / 300
                cam = free_camera(lookat=(0.3, 0.0, 0.85), distance=cols * 2.1 + 0.8 - 1.2 * min(u, 1.0),
                                  azimuth=200 - 25 * min(u, 1.0), elevation=-40 + 12 * min(u, 1.0))
                done = sc.done.sum()
                frames.append(_caption(r.render(d, cam), [f"{TITLES[task]}  ·  {copies} stations, each with its own object and physics",
                                                          f"finished: {done}/{copies}"]))
            k += 1
        res = sc.results(np.zeros(copies, dtype=bool))
        for _ in range(fps):
            frames.append(_caption(r.render(d, cam), [f"{TITLES[task]}  ·  {copies} stations, each with its own object and physics",
                                                      f"succeeded: {int(res['success'].sum())}/{copies}"]))
    write_video(out, frames, fps=fps)
    return out


def showcase(out: pathlib.Path | None = None) -> pathlib.Path:
    """One film: each scenario close up, then its farm."""
    import imageio.v3 as iio
    out = out or MEDIA / "coop_showcase.mp4"
    parts = []
    for task in ("handover", "carry", "insert"):
        for f in (MEDIA / f"coop_{task}.mp4", MEDIA / f"coop_farm_{task}.mp4"):
            if f.exists():
                parts.append(iio.imread(f))
    frames = [fr for p in parts for fr in p]
    write_video(out, frames, fps=25)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["live", "video", "farm", "showcase"])
    ap.add_argument("--task", choices=list(SCENARIOS), default="handover")
    ap.add_argument("--copies", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--xray", action="store_true")
    ap.add_argument("--default", action="store_true", help="use the hand-set parameters instead of the learned ones")
    a = ap.parse_args()
    prm = SCENARIOS[a.task].PARAMS
    params = {k: v[0] for k, v in prm.items()} if a.default else None
    if a.what == "live":
        live(a.task, params, a.xray)
    elif a.what == "video":
        print(video(a.task, a.episodes, params=params))
    elif a.what == "farm":
        print(farm(a.task, a.copies, params=params))
    else:
        print(showcase())
