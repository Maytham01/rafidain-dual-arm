"""Bit-level parity of the embedded runtime against the simulator and PyTorch.

    python -m rafidain.export.verify [--policy runs/reach_v1/model_last.pt]

Compiles firmware/ with gcc (natively or inside WSL), feeds it thousands of random
test vectors and compares every output with the reference:
    fk      tool pose               vs MuJoCo site_xpos / site_xmat
    bias    gravity + Coriolis      vs MuJoCo qfrc_bias (recursive Newton–Euler)
    obs     observation vector      vs the learning environment
    policy  network output          vs PyTorch (float32)
    mit     CAN frame encode/decode vs a Python reference of the Damiao protocol
Writes docs/firmware_parity.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import time

import mujoco
import numpy as np
import torch

from .. import spec as specmod
from ..envs.dual_arm import DualArmEnv, EnvConfig
from ..learn.ppo import ActorCritic, DeployPolicy, load_policy
from ..model import mjcf
from ..model.index import RobotIndex
from . import firmware

FW = specmod.ROOT / "firmware"
BUILD = FW / "build"


def _wsl_path(p: pathlib.Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return f"/mnt/{s[0].lower()}{s[2:]}"


def compile_harness() -> list[str]:
    BUILD.mkdir(parents=True, exist_ok=True)
    srcs = [FW / "src" / "rafidain.c", FW / "test" / "test_main.c"]
    flags = ["-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function"]
    if shutil.which("gcc"):
        exe = BUILD / "test_main.exe"
        subprocess.run(["gcc", *flags, f"-I{FW / 'src'}", *map(str, srcs), "-lm", "-o", str(exe)], check=True)
        return [str(exe)]
    exe = BUILD / "test_main"
    cmd = (f"gcc {' '.join(flags)} -I'{_wsl_path(FW / 'src')}' " + " ".join(f"'{_wsl_path(s)}'" for s in srcs)
           + f" -lm -o '{_wsl_path(exe)}'")
    r = subprocess.run(["wsl.exe", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("gcc failed:\n" + r.stdout + r.stderr)
    return ["wsl.exe", "-e", _wsl_path(exe)]


def run(exe: list[str], mode: str, data: np.ndarray, width: int) -> np.ndarray:
    fin, fout = BUILD / f"{mode}_in.bin", BUILD / f"{mode}_out.bin"
    np.ascontiguousarray(data, dtype=np.float64).tofile(fin)
    arg = _wsl_path if exe[0] == "wsl.exe" else str
    subprocess.run([*exe, mode, arg(fin), arg(fout)], check=True)
    return np.fromfile(fout, dtype=np.float64).reshape(-1, width)


def mit_reference(j_tbl: dict, p, v, kp, kd, t) -> np.ndarray:
    """Python reference of the Damiao MIT command frame."""
    def f2u(x, lo, hi, bits):
        x = min(max(x, lo), hi)
        return int((x - lo) * ((1 << bits) - 1) / (hi - lo) + 0.5)
    pu = f2u(p, -j_tbl["p_max"], j_tbl["p_max"], 16)
    vu = f2u(v, -j_tbl["v_max"], j_tbl["v_max"], 12)
    kpu = f2u(kp, 0, j_tbl["kp_max"], 12)
    kdu = f2u(kd, 0, j_tbl["kd_max"], 12)
    tu = f2u(t, -j_tbl["t_max"], j_tbl["t_max"], 12)
    return np.array([pu >> 8, pu & 0xFF, vu >> 4, ((vu & 0xF) << 4) | (kpu >> 8), kpu & 0xFF,
                     kdu >> 4, ((kdu & 0xF) << 4) | (tu >> 8), tu & 0xFF], dtype=float)


def verify(policy_path: str | None, n: int = 2000, seed: int = 0) -> dict:
    sp = specmod.load()
    pol = firmware.export(policy_path)["policy"]
    exe = compile_harness()
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(mjcf.model_path("sim"))
    d = mujoco.MjData(m)
    idx = RobotIndex(m, sp)
    lo, hi = sp.arr("lo"), sp.arr("hi")
    res = {}

    # ── fk ────────────────────────────────────────────────────────────────
    rows, ref = [], []
    for i in range(n):
        side = i % 2
        a = idx["r" if side == 0 else "l"]
        q = rng.uniform(lo, hi)
        d.qpos[:] = 0
        d.qpos[a.qadr] = q
        mujoco.mj_kinematics(m, d)
        rows.append(np.concatenate([[side], q]))
        ref.append(np.concatenate([d.site_xpos[a.tcp], d.site_xmat[a.tcp]]))
    out = run(exe, "fk", np.array(rows), 12)
    ref = np.array(ref)
    res["fk"] = {"n": n, "max_pos_err_m": float(np.abs(out[:, :3] - ref[:, :3]).max()),
                 "max_rot_err": float(np.abs(out[:, 3:] - ref[:, 3:]).max())}

    # ── bias (gravity + Coriolis) ─────────────────────────────────────────
    rows, ref = [], []
    for i in range(n):
        side = i % 2
        a = idx["r" if side == 0 else "l"]
        q = rng.uniform(lo, hi)
        dq = rng.uniform(-3, 3, 7)
        g = rng.uniform(0, sp.gripper["finger_travel"], 2)
        dg = rng.uniform(-0.1, 0.1, 2)
        d.qpos[:] = 0
        d.qvel[:] = 0
        d.qpos[a.qadr], d.qvel[a.dadr] = q, dq
        d.qpos[a.q_finger] = g
        fd = [m.jnt_dofadr[m.joint(f"{'r' if side == 0 else 'l'}_{f}").id] for f in ("finger_a", "finger_b")]
        d.qvel[fd] = dg
        mujoco.mj_forward(m, d)
        rows.append(np.concatenate([[side], q, dq, g, dg]))
        ref.append(d.qfrc_bias[a.dadr].copy())
    out = run(exe, "bias", np.array(rows), 7)
    ref = np.array(ref)
    res["bias"] = {"n": n, "max_abs_err_Nm": float(np.abs(out - ref).max()), "max_ref_Nm": float(np.abs(ref).max())}

    # ── observation ───────────────────────────────────────────────────────
    ne = 64
    env = DualArmEnv(EnvConfig(num_envs=ne, seed=seed, domain_rand=False, obs_noise=False))
    rows, ref = [], []
    for _ in range(max(1, n // ne)):
        q = np.clip(env.bank.q[rng.integers(len(env.bank), size=ne)] + rng.normal(0, 0.2, (ne, 14)), env.lo, env.hi)
        env.qpos[:, env.idx.qadr] = q
        env.qvel[:, env.idx.dadr] = rng.uniform(-2, 2, (ne, 14))
        env.q_des[:] = q + rng.normal(0, 0.05, (ne, 14))
        env.prev_action[:] = rng.uniform(-1, 1, (ne, 14))
        env._new_goals(np.arange(ne))
        env.b.forward(stage=int(mujoco.mjtStage.mjSTAGE_VEL))
        obs, _ = env._observe()
        for e in range(ne):
            rows.append(np.concatenate([env.qpos[e, env.idx.qadr], env.qvel[e, env.idx.dadr], env.q_des[e],
                                        env.prev_action[e], env.goal_pos[e].ravel(), env.goal_rot[e].ravel()]))
            ref.append(obs[e])
    out = run(exe, "obs", np.array(rows), env.obs_dim)
    ref = np.array(ref, dtype=np.float64)
    res["obs"] = {"n": len(rows), "max_abs_err": float(np.abs(out - ref).max())}

    # ── policy ────────────────────────────────────────────────────────────
    obs_in = ref.astype(np.float32)
    with torch.no_grad():
        act_ref = pol(torch.from_numpy(obs_in)).numpy()
    out = run(exe, "policy", obs_in.astype(np.float64), 14)
    res["policy"] = {"n": len(obs_in), "max_abs_err": float(np.abs(out - act_ref).max()),
                     "trained": bool(policy_path), "checkpoint": str(policy_path) if policy_path else None}
    # onnx runtime on the same inputs
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(FW / "policy.onnx"), providers=["CPUExecutionProvider"])
        act_onnx = sess.run(None, {"obs": obs_in})[0]
        res["onnx"] = {"n": len(obs_in), "max_abs_err": float(np.abs(act_onnx - act_ref).max())}
    except Exception as exc:  # pragma: no cover
        res["onnx"] = {"error": repr(exc)}

    # ── action layer (task space → joint set-points) ─────────────────────
    from ..control.kinematics import tcp_jacobian
    from ..control.kinematics import rot_error
    from ..control.task_space import resolved_rate, task_to_joint
    rows, ref = [], []
    dq_lim = np.tile(sp.arr("vel_cmd"), 2) * sp.dt * sp.decimation
    soft = np.radians(2.0)
    for i in range(n):
        q = rng.uniform(np.tile(lo, 2) + 0.05, np.tile(hi, 2) - 0.05)
        q_des = q + rng.normal(0, 0.05, 14)
        act = rng.uniform(-1.2, 1.2, 14).astype(np.float32).astype(np.float64)
        gi = rng.integers(len(env.bank))
        gpos, grot = env.bank.pos[gi], env.bank.rot[gi]
        d.qpos[:] = 0
        d.qpos[idx.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        new = np.empty(14)
        for a_, side in enumerate(("r", "l")):
            sl = slice(7 * a_, 7 * a_ + 7)
            jac = tcp_jacobian(m, d, idx[side])
            a_tot = act[sl]
            if env.cfg.residual:
                p_t, r_t = d.site_xpos[idx[side].tcp], d.site_xmat[idx[side].tcp].reshape(3, 3)
                e_p_, e_r_ = gpos[a_] - p_t, rot_error(grot[a_], r_t)
                base = resolved_rate(e_p_, e_r_, env.cfg.res_k_pos, env.cfg.res_k_rot)
                base[6] = 0.0
                gate = np.clip(max(np.linalg.norm(e_p_) / env.cfg.gate_pos, np.linalg.norm(e_r_) / env.cfg.gate_rot), 0, 1) ** 2
                scale = np.r_[np.full(6, env.cfg.res_scale * gate), 1.0]
                a_tot = np.clip(base.astype(np.float32).astype(np.float64) + np.clip(act[sl], -1, 1) * scale, -1, 1)
                a_tot = a_tot.astype(np.float32).astype(np.float64)
            new[sl] = q_des[sl] + task_to_joint(jac, a_tot, q[sl], sp.home, sp.dt * sp.decimation, dq_lim[:7],
                                                base=q_des[sl], lo=(idx.lo + soft)[sl], hi=(idx.hi - soft)[sl])
        new = np.clip(new, q - env.cfg.track_window, q + env.cfg.track_window)
        new = np.clip(new, idx.lo + soft, idx.hi - soft)
        rows.append(np.concatenate([q, q_des, act, gpos.ravel(), grot.ravel()]))
        ref.append(new)
    out = run(exe, "act", np.array(rows), 14)
    res["action_layer"] = {"n": n, "max_abs_err_rad": float(np.abs(out - np.array(ref)).max())}

    # ── MIT frames ────────────────────────────────────────────────────────
    rows, ref_b, ref_v = [], [], []
    for i in range(n):
        j = int(rng.integers(14))
        jt = sp.joints[j % 7].actuator.mit
        p, v = rng.uniform(-1.1, 1.1) * jt["p_max"], rng.uniform(-1.1, 1.1) * jt["v_max"]
        kp, kd, t = rng.uniform(0, jt["kp_max"]), rng.uniform(0, jt["kd_max"]), rng.uniform(-1.1, 1.1) * jt["t_max"]
        rows.append([j, p, v, kp, kd, t])
        ref_b.append(mit_reference(jt, p, v, kp, kd, t))
        ref_v.append([np.clip(p, -jt["p_max"], jt["p_max"]), np.clip(v, -jt["v_max"], jt["v_max"]),
                      np.clip(t, -jt["t_max"], jt["t_max"]), jt["p_max"] / 65535, jt["v_max"] / 4095, jt["t_max"] / 4095])
    out = run(exe, "mit", np.array(rows), 12)
    ref_b, ref_v = np.array(ref_b), np.array(ref_v)
    quant_ok = np.all(np.abs(out[:, 8:11] - ref_v[:, :3]) <= ref_v[:, 3:] * 1.0001 + 1e-12)
    res["mit"] = {"n": n, "frames_identical": bool(np.array_equal(out[:, :8], ref_b)),
                  "roundtrip_within_1_lsb": bool(quant_ok), "id_err_decoded": bool(np.all(out[:, 11] == 19))}

    # ── gripper frames ────────────────────────────────────────────────────
    gr, ga = sp.gripper, sp.gripper_actuator
    r = gr["pinion_radius"]
    lim = dict(ga.mit)
    lim["t_max"] = ga.mit["t_max"]
    rows, ref = [], []
    for i in range(400):
        arm, x = i % 2, rng.uniform(-0.005, gr["finger_travel"] + 0.005)
        xc = min(max(x, 0.0), gr["finger_travel"])
        tmax = min(gr["force_limit"] * r, ga.mit["t_max"])
        b = mit_reference(lim, xc / r, 0.0, gr["kp"] * r * r, gr["kd"] * r * r, 0.0)
        rows.append([arm, x])
        ref.append(b)
    out = run(exe, "grip", np.array(rows), 8)
    res["gripper"] = {"n": len(rows), "frames_identical": bool(np.array_equal(out, np.array(ref)))}

    # ── timing of one 50 Hz cycle (policy + 10 set-points with Newton–Euler) ─
    iters = 20000
    t0 = time.perf_counter()
    run(exe, "loop", np.array([[iters]], dtype=float), 1)
    res["timing"] = {"host_cycle_us_upper_bound": (time.perf_counter() - t0) / iters * 1e6, "iters": iters}

    tol = {"fk": res["fk"]["max_pos_err_m"] < 1e-12 and res["fk"]["max_rot_err"] < 1e-12,
           "bias": res["bias"]["max_abs_err_Nm"] < 1e-9,
           "action_layer": res["action_layer"]["max_abs_err_rad"] < 1e-9,
           "obs": res["obs"]["max_abs_err"] < 1e-5,
           "policy": res["policy"]["max_abs_err"] < 1e-5,
           "onnx": res.get("onnx", {}).get("max_abs_err", 1.0) < 1e-5,
           "mit": res["mit"]["frames_identical"] and res["mit"]["roundtrip_within_1_lsb"] and res["mit"]["id_err_decoded"],
           "gripper": res["gripper"]["frames_identical"]}
    res["pass"] = tol
    res["all_pass"] = all(tol.values())
    out_p = specmod.ROOT / "docs" / "firmware_parity.json"
    out_p.parent.mkdir(exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("-n", type=int, default=2000)
    a = ap.parse_args()
    r = verify(a.policy, a.n)
    print(json.dumps(r, indent=1))
