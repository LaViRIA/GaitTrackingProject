"""
Figure of the architecture search: validation MPJPE (stage-1 screen, seeds 42, 1, 2) against the
number of trainable parameters, one panel per family; the paper architecture and the stage-2
winner are marked. Reads runs/revision3d_leg/arch_stage1.json and arch_final.json.

Usage: .venv/bin/python -m revision.arch_figure [OUT.png]
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import revision.common as C  # noqa: E402

TITLE = {"tcn": "(a) TCN Lite", "trans": "(b) MultiTask Transformer", "ttl": "(c) TTL Lite"}
INK, MUTED, BLUE, ORANGE = "#1f2328", "#8a8f98", "#2a6fdb", "#d9730d"


def main(out):
    s1 = json.loads((C.OUT / "arch_stage1.json").read_text())
    fin = json.loads((C.OUT / "arch_final.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, fam in zip(axes, ("tcn", "trans", "ttl")):
        t = [x for x in s1[fam]["table"] if np.isfinite(x["MPJPE"])]
        win = fin[fam]["selected"]
        for x in t:
            base, best = x["base"], x["id"] == win
            sd = x["SD"] if np.isfinite(x["SD"]) else 0.0
            col = ORANGE if base else BLUE if best else MUTED
            ax.errorbar(x["params"], 100 * x["MPJPE"], yerr=100 * sd, fmt="o", ms=7 if (base or best) else 4,
                        color=col, ecolor=col, elinewidth=1, capsize=2, alpha=1 if (base or best) else 0.75,
                        mfc="white" if x["diverged"] else col, zorder=3 if (base or best) else 2)
        ax.set_xscale("log")
        ax.set_title(TITLE[fam], fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Trainable parameters", fontsize=9, color=INK)
        ax.grid(True, which="major", color="#e6e8eb", lw=0.6)
        ax.tick_params(labelsize=8, colors=INK)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Validation MPJPE (cm)", fontsize=9, color=INK)
    axes[0].set_ylim(6, 16)  # error bars of two unstable Transformer candidates extend beyond
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=ORANGE, ms=7, label="architecture of the paper"),
         Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="selected (stage 2)"),
         Line2D([], [], marker="o", ls="", color=MUTED, ms=4, label="other candidates"),
         Line2D([], [], marker="o", ls="", color=MUTED, mfc="white", ms=4, label="a seed diverged (excluded from the mean)")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(C.OUT / "fig_arch_search.png"))
