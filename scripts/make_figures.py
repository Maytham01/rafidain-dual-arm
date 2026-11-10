"""Engineering figures for the report (docs/figures/*.png), all computed from the model.

    python scripts/make_figures.py [--run runs/reach_v2] [--eval docs/evaluation.json]
"""
import argparse
import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from rafidain import spec as S
from rafidain.envs.bank import load_bank
from rafidain.model import mjcf

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False, "lines.linewidth": 2,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def torque_budget():
    b = json.loads((S.ASSETS / "budget.json").read_text(encoding="utf-8"))
    rated = np.array(b["rated"])
    peak = np.array(b["peak"])
    t0 = np.array(b["table"]["no_payload"]) / rated
    t1 = np.array(b["table"]["rated_payload"]) / rated
    p95 = np.array(b["table"]["p95_rated_payload"]) / rated
    names = [f"J{i + 1}" for i in range(7)]
    y = np.arange(7)[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    h = 0.26
    ax.barh(y + h, t0, h * 0.92, color=BLUE, label="arm alone — worst pose over the table")
    ax.barh(y, t1, h * 0.92, color=ORANGE, label=f"+{b['payload']:.0f} kg payload — worst pose")
    ax.barh(y - h, p95, h * 0.92, color=AQUA, label=f"+{b['payload']:.0f} kg payload — 95th percentile pose")
    ax.scatter(peak / rated, y, marker="|", s=260, color=INK, zorder=3, label="peak torque (short term)")
    ax.axvline(1.0, color=INK2, lw=1.2, ls="--")
    ax.text(1.0, 7.05 - 0.5, " rated (continuous)", color=INK2, va="bottom", fontsize=9)
    for yi, v in zip(y, t1):
        ax.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    acts = [j.actuator.name.replace("-2EC", "") for j in S.load().joints]
    ax.set_yticks(y, [f"{n}  {a}" for n, a in zip(names, acts)])
    ax.set_xlabel("gravity torque / rated torque of the joint's actuator")
    ax.set_title("Static torque budget (40 000 random poses, computed from the CAD inertias)", loc="left")
    ax.set_xlim(0, max(3.2, (peak / rated).max() + 0.2))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
    _save(fig, "torque_budget.png")


def drive_envelope():
    sp = S.load()
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for ax, (name, a) in zip(axs, sp.actuators.items()):
        w = np.linspace(0, a.speed_noload * 1.02, 300)
        t = np.array([a.torque_available(x) for x in w])
        ax.plot(w, t, color=BLUE, label="model (24 V, voltage + current limit)")
        ax.axhline(a.torque_rated, color=INK2, lw=1, ls="--")
        ax.text(0.02 * a.speed_noload, a.torque_rated, " rated", color=INK2, va="bottom", fontsize=8)
        ax.scatter([a.speed_noload, a.speed_rated, 0], [0, a.torque_rated, a.torque_peak], s=40, color=ORANGE,
                   zorder=3, label="datasheet points")
        ax.set_title(name, loc="left")
        ax.set_xlabel("joint speed [rad/s]")
        ax.set_ylim(0, a.torque_peak * 1.12)
    axs[0].set_ylabel("available torque [N·m]")
    axs[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Drive torque–speed envelopes used in the simulator", x=0.01, ha="left", fontweight="bold", color=INK)
    _save(fig, "drive_envelope.png")


def workspace():
    sp = S.load()
    p = mjcf.model_path("sim")
    m = mujoco.MjModel.from_xml_path(p)
    bank = load_bank(m, p)
    rng = np.random.default_rng(0)
    k = rng.choice(len(bank), size=min(4000, len(bank)), replace=False)
    pos = bank.pos[k]
    tb = sp.station["table"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (i, j, xl, yl) in zip(axs, ((0, 1, "x (forward) [m]", "y (left) [m]"), (0, 2, "x (forward) [m]", "z (up) [m]"))):
        ax.scatter(pos[:, 0, i], pos[:, 0, j], s=4, color=BLUE, alpha=0.35, lw=0, label="right arm (Furat)")
        ax.scatter(pos[:, 1, i], pos[:, 1, j], s=4, color=ORANGE, alpha=0.35, lw=0, label="left arm (Dijla)")
        x0, x1 = tb["front_edge_x"], tb["front_edge_x"] + tb["size_x"]
        if j == 1:
            ax.add_patch(plt.Rectangle((x0, -tb["size_y"] / 2), tb["size_x"], tb["size_y"], fill=False, ec=INK2, lw=1.2))
            ax.text(x1 - 0.02, tb["size_y"] / 2 - 0.03, "table", ha="right", va="top", color=INK2, fontsize=8)
            for s in ("r", "l"):
                sh = sp.shoulder_world(s)
                ax.scatter(sh[0], sh[1], s=60, marker="s", color=INK, zorder=3)
            ax.set_aspect("equal")
        else:
            ax.plot([x0, x1], [tb["height"]] * 2, color=INK2, lw=2)
            ax.text(x1 - 0.02, tb["height"] - 0.02, "table top", ha="right", va="top", color=INK2, fontsize=8)
            ax.scatter(sp.shoulder_world("r")[0], sp.shoulder_world("r")[2], s=60, marker="s", color=INK, zorder=3)
            ax.set_aspect("equal")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    axs[0].legend(loc="lower left", fontsize=8, markerscale=4)
    axs[0].set_title(f"Collision-free bimanual goals ({len(bank)} in the bank) — top view", loc="left")
    axs[1].set_title("side view (■ shoulder)", loc="left")
    _save(fig, "workspace.png")


def mass_breakdown():
    mp = json.loads((S.ASSETS / "massprops.json").read_text(encoding="utf-8"))
    comps = json.loads((S.ASSETS / "cad" / "components.json").read_text(encoding="utf-8"))["components"]
    bodies = ["base", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "finger"]
    motor = {b: sum(c["mass_g"] for c in comps if c["body"] == b and c["material"] == "motor") for b in bodies}
    total = {b: 1000 * mp["bodies"][b]["mass"] for b in bodies}
    y = np.arange(len(bodies))[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.barh(y, [motor[b] for b in bodies], 0.62, color=BLUE, label="actuator (datasheet mass)")
    ax.barh(y, [total[b] - motor[b] for b in bodies], 0.62, left=[motor[b] + 2 for b in bodies], color=ORANGE,
            label="structure, covers, electronics, cables (from the CAD solids)")
    for yi, b in zip(y, bodies):
        ax.text(total[b] + 12, yi, f"{total[b]:.0f} g", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, bodies)
    ax.set_xlabel("mass [g]")
    s = mp["summary"]
    ax.set_title(f"Mass per body — one arm {s['arm_mass_kg']:.2f} kg (moving {s['moving_mass_kg']:.2f} kg)", loc="left")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "mass_breakdown.png")


def _log(path):
    rows = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        rows[int(r["iter"])] = r                      # a resumed run re-logs a few iterations: keep the last
    return [rows[k] for k in sorted(rows)]


def training_lineage():
    """Learning curves of the final policy: v5 (0–300) → v6 (from v5@300, 0–700) → v7 (from v6@700, 0–200)."""
    stages = [("v5: residual policy + authority gate", ROOT / "runs/reach_v5/log.csv", 300),
              ("v6: separate critic optimiser", ROOT / "runs/reach_v6/log.csv", 700),
              ("v7: joint-limit-weighted layer", ROOT / "runs/reach_v7/log.csv", 200)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    off, colors = 0.0, [BLUE, ORANGE, AQUA]
    for (label, path, upto), col in zip(stages, colors):
        if not path.exists():
            continue
        rows = [r for r in _log(path) if int(r["iter"]) < upto]
        x = off + np.array([float(r["samples"]) for r in rows]) / 1e6 - (float(rows[0]["samples"]) - 24 * 1024) / 1e6
        f = lambda k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
        def smooth(v, k=10):
            out = np.full_like(v, np.nan)
            for i in range(len(v)):
                w = v[max(0, i - k):i + 1]
                w = w[np.isfinite(w)]
                out[i] = w.mean() if len(w) else np.nan
            return out
        axs[0].plot(x, 100 * smooth(f("success")), color=col, label=label)
        axs[1].plot(x, 1000 * smooth(f("pos_err_med")), color=col, label=label)
        for ax in axs:
            ax.axvline(x[0], color=GRID, lw=1)
        off = x[-1]
    axs[0].set_title("goals reached in training [%] (noisy)", loc="left")
    axs[1].set_title("median position error in training [mm]", loc="left")
    axs[1].set_ylim(0, None)
    for ax in axs:
        ax.set_xlabel("simulated samples [millions]")
    axs[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Training lineage of the final policy — 1024 stations in parallel", x=0.01, y=1.03, ha="left",
                 fontweight="bold", color=INK)
    _save(fig, "training_curves.png")


def training(run: pathlib.Path):
    training_lineage()


def evaluation(path: pathlib.Path):
    ev = json.loads(path.read_text(encoding="utf-8"))
    names = [k for k in ("policy", "classic_rr", "classic") if k in ev]
    label = {"policy": "classical law" + chr(10) + "+ learned residual", "classic_rr": "resolved-rate" + chr(10) + "(classical)", "classic": "IK + joint ramp" + chr(10) + "(classical)"}
    colors = {"policy": BLUE, "classic_rr": ORANGE, "classic": AQUA}
    metrics = [("success_rate", "goals reached [%]", 100.0, None), ("pos_err_mm", "median position error [mm]", 1.0, "median"),
               ("collisions_per_goal", "collisions per 100 goals", 100.0, None)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, (key, title, scale, sub) in zip(axs, metrics):
        vals = [(ev[n][key][sub] if sub else ev[n][key]) * scale for n in names]
        x = np.arange(len(names))
        ax.bar(x, vals, 0.6, color=[colors[n] for n in names])
        for xi, v in zip(x, vals):
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_xticks(x, [label[n] for n in names], fontsize=8)
        ax.set_title(title, loc="left")
    fig.suptitle("Final evaluation — 1500 goals per controller, same randomised physics and sensor noise", x=0.01, y=1.04,
                 ha="left", fontweight="bold", color=INK)
    _save(fig, "evaluation.png")


def coop_figures():
    """Learning curves of the cooperation skills and the before / after evaluation."""
    ev_p = ROOT / "runs/coop/evaluation.json"
    if not ev_p.exists():
        return
    ev = json.loads(ev_p.read_text(encoding="utf-8"))
    tasks = [t for t in ("handover", "carry", "insert") if t in ev]
    label = {"handover": "handover in the air", "carry": "carrying the tray together", "insert": "hold & insert"}
    col = {"handover": BLUE, "carry": ORANGE, "insert": AQUA}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for t in tasks:
        h = json.loads((ROOT / f"runs/coop/{t}.json").read_text(encoding="utf-8"))["history"]
        g = [r["generation"] for r in h]
        trials = np.cumsum([1] + [0] * (len(g) - 1))
        ax.plot(g, [100 * r["pop_success"] for r in h], color=col[t], label=label[t], marker="o", ms=4)
    ax.set_xlabel("generation (640 randomised trials each)")
    ax.set_ylabel("success of all 20 candidates [%]")
    ax.set_title("Learning the cooperation skills (cross-entropy search)", loc="left")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, "coop_learning.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(tasks))
    w = 0.36
    for k, (lab, c) in enumerate((("default", ORANGE), ("learned", BLUE))):
        v = [100 * ev[t][lab]["success"] for t in tasks]
        axs[0].bar(x + (k - 0.5) * w, v, w * 0.92, color=c, label="before learning" if lab == "default" else "after learning")
        for xi, vi in zip(x + (k - 0.5) * w, v):
            axs[0].text(xi, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
        hits = [100 * (ev[t][lab]["hit_arms"] + ev[t][lab]["hit_env"]) for t in tasks]
        axs[1].bar(x + (k - 0.5) * w, hits, w * 0.92, color=c)
        for xi, vi in zip(x + (k - 0.5) * w, hits):
            axs[1].text(xi, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=8, color=INK2)
    for ax in axs:
        ax.set_xticks(x, [label[t].replace(" the ", chr(10) + "the ").replace(" & ", chr(10) + "& ").replace(" in ", chr(10) + "in ")
                          for t in tasks], fontsize=8)
    axs[0].set_title("success [%]", loc="left")
    axs[0].set_ylim(0, 110)
    axs[1].set_title("collisions per 100 trials (arm–arm or arm–table)", loc="left")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Cooperation scenarios — 512 new randomised trials each, before vs after learning", x=0.01, y=1.04,
                 ha="left", fontweight="bold", color=INK)
    _save(fig, "coop_evaluation.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--eval", default=None)
    a = ap.parse_args()
    torque_budget()
    drive_envelope()
    workspace()
    mass_breakdown()
    if a.run:
        training(ROOT / a.run)
    if a.eval:
        evaluation(ROOT / a.eval)
    coop_figures()
