"""Top-down map of where each arm can work on the table (from docs/design_review.json).

    python -m rafidain.analysis.design_review     # measure (minutes)
    python scripts/plot_design_review.py          # draw docs/figures/table_coverage.png
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
from matplotlib.colors import ListedColormap        # noqa: E402
from matplotlib.patches import Patch                # noqa: E402

from rafidain import spec as S                      # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"


def main():
    r = json.loads((ROOT / "docs" / "design_review.json").read_text(encoding="utf-8"))
    tc, sp = r["table_coverage"], S.load()
    tb = sp.station["table"]
    xs, ys = np.array(tc["xs"]), np.array(tc["ys"])
    half = tb["front_edge_x"] + tb["size_x"] / 2
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.8), facecolor=SURF)
    cmap = ListedColormap(["#e6e5e0", "#2a78d6", "#eb6834", "#1baf7a"])
    for ax, key, title in ((axs[0], "tilt_0", "Tool pointing straight down"), (axs[1], "tilt_30", "Tool may tilt up to 30°")):
        R, L = np.array(tc[key]["grid_right"]), np.array(tc[key]["grid_left"])
        ax.imshow((R + 2 * L).T, origin="lower", cmap=cmap, vmin=0, vmax=3,
                  extent=[xs[0] - 0.02, xs[-1] + 0.02, ys[0] - 0.02, ys[-1] + 0.02])
        ax.set_facecolor(SURF)
        for s in ("r", "l"):
            sh = sp.shoulder_world(s)
            ax.scatter(sh[0], sh[1], marker="s", s=60, color=INK, zorder=3)
        ax.text(0.03, 0.0, "shoulders", color=INK2, fontsize=8, ha="center", va="center", rotation=90)
        ax.axvline(tb["front_edge_x"], color=INK2, lw=1, ls="--")
        ax.axvline(half, color=INK2, lw=1, ls=":")
        ax.text(half + 0.01, ys[0] + 0.01, "far half of the table →", color=INK2, fontsize=8, va="bottom")
        ax.set_xlim(-0.05, xs[-1] + 0.03)
        ax.set_aspect("equal")
        ax.set_xlabel("x forward [m]")
        ax.set_ylabel("y left [m]")
        t = tc[key]
        ax.set_title(f"{title}\nnear half: {100 * t['near_half_either']:.0f} % reachable, {100 * t['near_half_both']:.0f} % by both arms"
                     f" · far half: {100 * t['far_half_either']:.0f} %", loc="left", fontsize=10, color=INK)
    fig.legend(handles=[Patch(color="#2a78d6", label="right arm only"), Patch(color="#eb6834", label="left arm only"),
                        Patch(color="#1baf7a", label="both arms (cooperation zone)"), Patch(color="#e6e5e0", label="unreachable")],
               loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Where can the gripper work on the 90 × 130 cm table?  (5 cm above the top, collision-free, IK from 6 seeds per 4 cm cell)",
                 x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
    out = ROOT / "docs" / "figures" / "table_coverage.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor=SURF)
    print(out)


if __name__ == "__main__":
    main()
