"""
Figure of the architecture search: validation MPJPE (stage-1 screen, seeds 42, 1, 2) against the
number of trainable parameters, one panel per family; the paper architecture and the stage-2
winner are marked. Reads runs/revision3d_leg/arch_stage1.json and arch_final.json.

Usage: .venv/bin/python -m revision.arch_figure [OUT.png [IN_DIR]]
  IN_DIR holds arch_stage1.json and arch_final.json (default: runs/revision3d_leg; the released
  results are in reference_results/revision3d_leg).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import revision.common as C  # noqa: E402

TITLE = {"tcn": "(a) TCN Lite", "trans": "(b) MultiTask Transformer", "ttl": "(c) TTL Lite"}
INK, MUTED, BLUE, ORANGE = "#1f2328", "#8a8f98", "#2a6fdb", "#d9730d"


def main(out, src=None):
    src = Path(src) if src else C.OUT
    s1 = json.loads((src / "arch_stage1.json").read_text())
    fin = json.loads((src / "arch_final.json").read_text())
    # Two panels per row: (a) and (b) on top, (c) and the legend below, so that the figure stays
    # legible at the text width of the journal.
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey=True)
    axes = [grid[0, 0], grid[0, 1], grid[1, 0]]
    for ax, fam in zip(axes, ("tcn", "trans", "ttl")):
        t = [x for x in s1[fam]["table"] if np.isfinite(x["MPJPE"])]
        win = fin[fam]["selected"]
        for x in t:
            base, best = x["base"], x["id"] == win
            sd = x["SD"] if np.isfinite(x["SD"]) else 0.0
            col = ORANGE if base else BLUE if best else MUTED
            ax.errorbar(x["params"], 100 * x["MPJPE"], yerr=100 * sd, fmt="o", ms=7 if (base or best) else 4.5,
                        color=col, ecolor=col, elinewidth=1, capsize=2, alpha=1 if (base or best) else 0.75,
                        mfc="white" if x["diverged"] else col, zorder=3 if (base or best) else 2)
        ax.set_xscale("log")
        ax.set_title(TITLE[fam], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Trainable parameters", fontsize=10, color=INK)
        ax.grid(True, which="major", color="#e6e8eb", lw=0.6)
        ax.tick_params(labelsize=9, colors=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in (grid[0, 0], grid[1, 0]):
        ax.set_ylabel("Validation MPJPE (cm)", fontsize=10, color=INK)
    grid[1, 0].yaxis.set_tick_params(labelleft=True)
    grid[0, 0].set_ylim(6, 16)  # error bars of two unstable Transformer candidates extend beyond
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=ORANGE, ms=7, label="architecture of the paper"),
         Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="selected (stage 2)"),
         Line2D([], [], marker="o", ls="", color=MUTED, ms=4.5, label="other candidates"),
         Line2D([], [], marker="o", ls="", color=MUTED, mfc="white", ms=4.5,
                label="a seed diverged\n(excluded from the mean)")]
    grid[1, 1].axis("off")
    grid[1, 1].legend(handles=h, loc="center left", fontsize=10, frameon=False, labelspacing=1.2)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(C.OUT / "fig_arch_search.png"),
         sys.argv[2] if len(sys.argv) > 2 else None)
