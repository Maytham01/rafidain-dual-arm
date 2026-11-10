"""Engineering budgets computed from the model itself (nothing is assumed by hand).

    python -m rafidain.analysis.budget

· static torque budget — gravity torque of every joint over the whole joint
  space and over the tabletop workspace, with and without the rated payload,
  against the continuous (rated) and peak torque of its actuator;
· payload capacity   — largest payload every joint can hold continuously;
· speed / power      — the torque–speed envelope of each drive at 24 V.
"""
from __future__ import annotations

import json

import mujoco
import numpy as np

from .. import spec as specmod
from ..control.kinematics import tcp_jacobian
from ..model import mjcf
from ..model.index import RobotIndex

G = 9.81


def gravity_torques(n: int = 40000, seed: int = 0) -> dict:
    sp = specmod.load()
    m = mujoco.MjModel.from_xml_path(mjcf.model_path("sim"))
    d = mujoco.MjData(m)
    arm = RobotIndex(m, sp)["r"]
    lo, hi = sp.arr("lo"), sp.arr("hi")
    tb = sp.station["table"]
    rng = np.random.default_rng(seed)
    tau0 = np.zeros((n, 7))            # arm alone
    tau1 = np.zeros((n, 7))            # torque per kg of payload at the TCP
    in_box = np.zeros(n, dtype=bool)
    stretched = np.zeros(n)
    for i in range(n):
        q = rng.uniform(lo, hi)
        d.qpos[:] = 0.0
        d.qpos[arm.qadr] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        tau0[i] = d.qfrc_bias[arm.dadr]
        jac = tcp_jacobian(m, d, arm)
        tau1[i] = jac[:3].T @ np.array([0.0, 0.0, G])
        p = d.site_xpos[arm.tcp]
        in_box[i] = (tb["front_edge_x"] < p[0] < tb["front_edge_x"] + 0.55) and abs(p[1]) < 0.45 \
            and (tb["height"] + 0.02 < p[2] < tb["height"] + 0.45)
        stretched[i] = np.linalg.norm(p - d.xpos[arm.bodies[0]])
    rated, peak = sp.act_arr("torque_rated"), sp.act_arr("torque_peak")
    pay = sp.lumped["rated_payload"]

    def stats(mask):
        t0, t1 = tau0[mask], tau1[mask]
        hold0 = np.abs(t0).max(axis=0)
        hold1 = np.abs(t0 + pay * t1).max(axis=0)
        # largest payload m such that |t0 + m t1| <= limit for every sample and joint
        def capacity(limit):
            best = np.inf
            for j in range(7):
                a, b = t0[:, j], t1[:, j]
                with np.errstate(divide="ignore", invalid="ignore"):
                    m_pos = np.where(b > 1e-9, (limit[j] - a) / b, np.inf)
                    m_neg = np.where(b < -1e-9, (-limit[j] - a) / b, np.inf)
                cap = np.minimum(m_pos, m_neg)
                cap = cap[np.abs(a) <= limit[j]]
                if cap.size:
                    best = min(best, float(cap.min()))
            return best
        return {"no_payload": hold0, "rated_payload": hold1, "cap_cont": capacity(rated), "cap_peak": capacity(peak),
                "p95_no_payload": np.percentile(np.abs(t0), 95, axis=0),
                "p95_rated_payload": np.percentile(np.abs(t0 + pay * t1), 95, axis=0)}

    return {"all": stats(np.ones(n, dtype=bool)), "table": stats(in_box), "rated": rated, "peak": peak,
            "payload": pay, "n": n, "n_table": int(in_box.sum()), "max_reach": float(stretched.max())}


def envelope_table() -> list[dict]:
    sp = specmod.load()
    rows = []
    for name, a in sp.actuators.items():
        w_peak = a.speed_at_peak
        w_rated = (a.v_eq - a.torque_rated * a.r_eq / a.k_motor) / a.k_motor
        rows.append({"actuator": name, "K": a.k_motor, "R_eq": a.r_eq, "V_eq": a.v_eq,
                     "noload_model": a.v_eq / a.k_motor, "noload_datasheet": a.speed_noload,
                     "speed_at_rated_torque_model": w_rated, "rated_speed_datasheet": a.speed_rated,
                     "speed_at_peak_torque_model": w_peak, "stall_torque_model": a.k_motor * a.v_eq / a.r_eq, "peak_datasheet": a.torque_peak, "armature": a.armature,
                     "loss_at_rated_W": a.copper_loss_rated})
    return rows


def report(verbose: bool = True) -> dict:
    sp = specmod.load()
    gt = gravity_torques()
    env = envelope_table()
    names = [j.name for j in sp.joints]
    if verbose:
        print(f"Static torque budget — {gt['n']} random configurations, {gt['n_table']} of them over the table")
        print(f"{'joint':5s} {'actuator':15s} {'rated':>6s} {'peak':>6s} | {'max hold':>9s} {'+%.1f kg' % gt['payload']:>9s} {'margin':>7s} |"
              f" {'table max':>9s} {'+%.1f kg' % gt['payload']:>9s} {'margin':>7s}")
        for i, j in enumerate(sp.joints):
            a, t = gt["all"], gt["table"]
            print(f"{j.name:5s} {j.actuator.name:15s} {gt['rated'][i]:6.1f} {gt['peak'][i]:6.1f} | {a['no_payload'][i]:9.2f} "
                  f"{a['rated_payload'][i]:9.2f} {gt['rated'][i] / a['rated_payload'][i]:6.2f}x | {t['no_payload'][i]:9.2f} "
                  f"{t['rated_payload'][i]:9.2f} {gt['rated'][i] / t['rated_payload'][i]:6.2f}x")
        print(f"payload capacity, anywhere in the joint space : continuous {gt['all']['cap_cont']:.2f} kg · peak {gt['all']['cap_peak']:.2f} kg")
        print(f"payload capacity, over the table              : continuous {gt['table']['cap_cont']:.2f} kg · peak {gt['table']['cap_peak']:.2f} kg")
        print("\nDrive envelope at the 24 V bus (DC-equivalent of the FOC drive)")
        for r in env:
            print(f"  {r['actuator']:15s} K={r['K']:.3f} N·m/A  R={r['R_eq']:.3f} Ω  no-load {r['noload_model']:.2f} rad/s (datasheet {r['noload_datasheet']:.2f})"
                  f"  rated torque up to {r['speed_at_rated_torque_model']:.2f} rad/s (datasheet rated speed {r['rated_speed_datasheet']:.2f})"
                  f"  armature {r['armature']:.4f} kg·m²  loss@rated {r['loss_at_rated_W']:.1f} W")
    out = {"joints": names, "rated": gt["rated"].tolist(), "peak": gt["peak"].tolist(), "payload": gt["payload"],
           "all": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in gt["all"].items()},
           "table": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in gt["table"].items()},
           "envelope": env, "n": gt["n"], "n_table": gt["n_table"], "max_reach": gt["max_reach"]}
    (specmod.ASSETS / "budget.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    report()
