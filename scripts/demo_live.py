"""Live interactive demo: drag the goals with the mouse, both arms follow in real time.

    python scripts/demo_live.py --policy runs/reach_v6/model_last.pt

In the MuJoCo window: double-click a goal marker (green = right arm الفرات, blue = left arm دجلة) to select it,
then Ctrl + right-drag moves it, Ctrl + left-drag rotates it.  The physics runs in the same
environment that trained the policy (drive model, feed-forward, sensor quantisation), at real-time speed.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one station needs one core:
    os.environ.setdefault(_v, "1")                                         # thread pools only spin on tiny ops
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from rafidain.envs.dual_arm import DualArmEnv, EnvConfig
from rafidain.learn.ppo import DeployPolicy, load_policy
from rafidain.model import mjcf


def quat2mat(q):
    r = np.zeros(9)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--xray", action="store_true", help="see-through covers (motors and electronics visible)")
    ap.add_argument("--no-viewer", action="store_true", help="run headless for N steps (self-test)")
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()

    env = DualArmEnv(EnvConfig(num_envs=1, nthread=1, seed=0, p_reset_home=1.0, resample_s=1e9, episode_s=1e9,
                               terminate_on_hit=False, domain_rand=False))
    torch.set_num_threads(1)
    net = DeployPolicy(load_policy(a.policy, "cpu")).eval()
    m = mujoco.MjModel.from_xml_path(mjcf.model_path("xray" if a.xray else "vis"))
    d = mujoco.MjData(m)
    obs, _ = env.reset()
    d.qpos[:] = env.qpos[0]
    d.mocap_pos[:] = env.mocap_pos[0]
    d.mocap_quat[:] = env.mocap_quat[0]
    mujoco.mj_forward(m, d)

    def tick():
        # the user's markers are the goals
        env.mocap_pos[0] = d.mocap_pos
        env.mocap_quat[0] = d.mocap_quat
        for arm in range(2):
            env.goal_pos[0, arm] = d.mocap_pos[arm]
            env.goal_rot[0, arm] = quat2mat(d.mocap_quat[arm])
        obs, _ = env._observe()
        with torch.no_grad():
            act = net(torch.from_numpy(obs)).numpy()
        env.step(act)
        d.qpos[:] = env.qpos[0]
        mujoco.mj_kinematics(m, d)
        return env._e_p_meas[0], env._e_r_meas[0]

    if a.no_viewer:
        rng = np.random.default_rng(0)
        for k in range(a.steps):
            if k % 100 == 0:          # move the goals like a user would
                j = rng.integers(len(env.bank))
                d.mocap_pos[:2] = env.bank.pos[j]
                for arm in range(2):
                    mujoco.mju_mat2Quat(d.mocap_quat[arm], env.bank.rot[j, arm].ravel())
            ep, er = tick()
        print(f"headless self-test: {a.steps} steps, final errors {1000 * np.linalg.norm(ep, axis=1).round(4)} mm, "
              f"{np.degrees(np.linalg.norm(er, axis=1)).round(2)} deg")
        return

    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.lookat[:] = (0.3, 0.0, 0.98)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 150.0, -20.0
        while v.is_running():
            t0 = time.perf_counter()
            with v.lock():
                tick()
            v.sync()
            dt = env.dt - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
