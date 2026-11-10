"""Videos and stills.

    python -m rafidain.viz.videos farm  --policy runs/reach_v1/model_last.pt --copies 36
    python -m rafidain.viz.videos hero  --policy runs/reach_v1/model_last.pt
    python -m rafidain.viz.videos stills

The physics always runs in the batched learning environment (the same code that
trains the policy); the visual models only receive the resulting qpos / mocap
state, so what is shown is exactly what was simulated.
"""
from __future__ import annotations

import argparse
import math
import pathlib

import mujoco
import numpy as np
import torch

from .. import spec as specmod
from ..envs.dual_arm import DualArmEnv, EnvConfig
from ..learn.ppo import DeployPolicy, load_policy
from ..model import mjcf
from .render import Renderer, free_camera, save_png, write_video

MEDIA = specmod.ROOT / "docs" / "media"


def _controller(policy: str | None):
    if not policy:
        return lambda obs: np.zeros((obs.shape[0], 14))
    net = DeployPolicy(load_policy(policy, "cpu")).eval()

    def act(obs):
        with torch.no_grad():
            return net(torch.from_numpy(obs)).numpy()
    return act


def _ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(max(t, 0.0), 1.0))


def farm(policy: str | None, copies: int = 36, seconds: float = 14.0, width: int = 1920, height: int = 1080,
         fps: int = 25, out: pathlib.Path | None = None) -> pathlib.Path:
    """Dozens of stations, each with its own randomised physics, driven by the same policy."""
    MEDIA.mkdir(parents=True, exist_ok=True)
    out = out or MEDIA / f"farm_{copies}.mp4"
    env = DualArmEnv(EnvConfig(num_envs=copies, seed=7, domain_rand=True, obs_noise=True, p_reset_home=1.0,
                               resample_s=3.0, episode_s=1e6, terminate_on_hit=False))
    m = mujoco.MjModel.from_xml_path(mjcf.farm_path(copies))
    d = mujoco.MjData(m)
    act = _controller(policy)
    nq = env.model.nq
    offsets = np.array([m.body(f"e{k}_station").pos for k in range(copies)])          # (copies, 3)
    cols = int(math.ceil(math.sqrt(copies)))
    span = max(cols * 2.2, 4.0)
    frames, steps_per_frame = [], max(1, int(round(1.0 / (fps * env.dt))))
    obs, _ = env.reset()
    n_frames = int(seconds * fps)
    with Renderer(m, width, height) as r:
        for f in range(n_frames):
            for _ in range(steps_per_frame):
                obs, *_ = env.step(act(obs))
            d.qpos[:] = env.qpos[:, :nq].reshape(-1)
            d.mocap_pos[:] = (env.mocap_pos + offsets[:, None, :]).reshape(-1, 3)
            d.mocap_quat[:] = env.mocap_quat.reshape(-1, 4)
            mujoco.mj_kinematics(m, d)
            u = f / max(n_frames - 1, 1)
            e = _ease(u)
            near = offsets[np.argmax(offsets[:, 0] - 0.01 * np.abs(offsets[:, 1]))]      # front-centre station
            look = (1 - e) * np.array([0.0, 0.0, 0.8]) + e * (near + np.array([0.35, 0.0, 0.98]))
            cam = free_camera(lookat=tuple(look), distance=(1 - e) * (span * 1.15 + 1.5) + e * 2.3,
                              azimuth=205 - 40 * u, elevation=-42 + 26 * e)
            frames.append(r.render(d, cam))
    write_video(out, frames, fps=fps)
    save_png(out.with_suffix(".png"), frames[len(frames) // 2])
    return out


def hero(policy: str | None, seconds: float = 16.0, width: int = 1920, height: int = 1080, fps: int = 50,
         out: pathlib.Path | None = None) -> pathlib.Path:
    """One station in high detail: the policy chasing goals with both arms."""
    MEDIA.mkdir(parents=True, exist_ok=True)
    out = out or MEDIA / "hero.mp4"
    env = DualArmEnv(EnvConfig(num_envs=1, seed=11, domain_rand=True, obs_noise=True, p_reset_home=1.0,
                               resample_s=3.2, episode_s=1e6, p_table=1.0, terminate_on_hit=False))
    m = mujoco.MjModel.from_xml_path(mjcf.model_path("vis"))
    d = mujoco.MjData(m)
    act = _controller(policy)
    obs, _ = env.reset()
    frames = []
    n_frames = int(seconds * fps)
    with Renderer(m, width, height) as r:
        for f in range(n_frames):
            obs, *_ = env.step(act(obs))
            d.qpos[:] = env.qpos[0]
            d.mocap_pos[:] = env.mocap_pos[0]
            d.mocap_quat[:] = env.mocap_quat[0]
            mujoco.mj_kinematics(m, d)
            u = f / max(n_frames - 1, 1)
            cam = free_camera(lookat=(0.36, 0.0, 0.98), distance=1.75 - 0.35 * _ease(u), azimuth=118 + 64 * u,
                              elevation=-24 + 10 * math.sin(math.pi * u))
            frames.append(r.render(d, cam))
    write_video(out, frames, fps=fps)
    return out


def stills(width: int = 2400, height: int = 1350) -> list[pathlib.Path]:
    MEDIA.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind in ("vis", "xray"):
        m = mujoco.MjModel.from_xml_path(mjcf.model_path(kind))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        d.mocap_pos[:] = [[0.47, -0.19, 0.93], [0.47, 0.19, 0.93]]
        mujoco.mj_forward(m, d)
        with Renderer(m, width, height) as r:
            views = {"overview": "overview", "front": "front",
                     "arm": free_camera(lookat=(0.18, -0.30, 1.05), distance=1.0, azimuth=128, elevation=-14),
                     "wrist": free_camera(lookat=(0.42, -0.21, 1.02), distance=0.42, azimuth=150, elevation=-12)}
            if kind == "xray":
                views = {k: v for k, v in views.items() if k in ("arm", "wrist")}
            for name, cam in views.items():
                p = MEDIA / f"{kind}_{name}.png"
                save_png(p, r.render(d, cam))
                paths.append(p)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["farm", "hero", "stills"])
    ap.add_argument("--policy", default=None)
    ap.add_argument("--copies", type=int, default=36)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    a = ap.parse_args()
    if a.what == "farm":
        print(farm(a.policy, a.copies, a.seconds or 14.0, a.width, a.height))
    elif a.what == "hero":
        print(hero(a.policy, a.seconds or 16.0, a.width, a.height))
    else:
        for p in stills():
            print(p)
