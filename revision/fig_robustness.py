"""EARLIER DRAFT: not used for the results of the paper (see "Scripts of earlier drafts" in README.md).


Figure: global MPJPE vs simulated sensor misplacement (revision, R1 MC9 / R2 #5).
Reads runs/revision/robustness.json and robustness_aug.json.

Usage: .venv/bin/python -m revision.fig_robustness <out.png>
"""
import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from revision.common import OUT  # noqa: E402

# categorical slots 1-4 of the dataviz reference palette (fixed order), plus marker/linestyle
SERIES = [
    ("Analytical", "#2a78d6", "o", "-"),
    ("TCN Lite", "#eb6834", "s", "-"),
    ("Transformer", "#1baf7a", "^", "--"),
    ("TCN Lite, misplacement-augmented", "#eda100", "D", "-"),
]
INK, MUTED = "#1f1f1e", "#6b6a64"


def parse(v):
    if isinstance(v, (int, float)):
        return float(v), 0.0
    m = re.match(r"([\d.]+) ± ([\d.]+)", str(v))
    return float(m.group(1)), float(m.group(2))


def main():
    out = sys.argv[1]
    rob = {r["Condition"]: r for r in json.loads((OUT / "robustness.json").read_text())["rows"]}
    aug = {r["Condition"]: r for r in json.loads((OUT / "robustness_aug.json").read_text())}
    base = rob["baseline"]
    panels = [("(a) each sensor about a random axis", lambda d: f"each sensor {d}° about a random axis (5 draws, mean ± SD)",
               lambda d: f"each sensor {d}° about a random axis (5 draws)"),
              ("(b) all sensors about the medio-lateral axis (Y)", lambda d: f"all sensors {d}° about Y (medio-lateral)",
               lambda d: f"all sensors {d}° about Y"),
              ("(c) all sensors about the antero-posterior axis (Z)", lambda d: f"all sensors {d}° about Z (antero-posterior)",
               lambda d: f"all sensors {d}° about Z")]
    degs = [0, 5, 10, 20]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (title, key_rob, key_aug) in zip(axes, panels):
        cols = {"Analytical": "Analytical", "TCN Lite": "TCN Lite (s2)", "Transformer": "Transformer (s2)"}
        for name, color, mk, ls in SERIES:
            m, s = [], []
            for d in degs:
                if name.startswith("TCN Lite, mis"):
                    r = aug["Unperturbed"] if d == 0 else aug[key_aug(d)]
                    m.append(r["aug mean"] * 100)
                    s.append(r["aug sd"] * 100)
                else:
                    r = base if d == 0 else rob[key_rob(d)]
                    a, b = parse(r[cols[name]])
                    m.append(a * 100)
                    s.append(b * 100)
            m, s = np.array(m), np.array(s)
            ax.plot(degs, m, color=color, marker=mk, ls=ls, lw=2, ms=6, label=name,
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
            if s.any():
                ax.fill_between(degs, m - s, m + s, color=color, alpha=0.12, lw=0, zorder=1)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks(degs)
        ax.set_xlabel("rotation (°)")
        ax.grid(axis="y", color="#e4e3dd", lw=0.8)
    axes[0].set_ylabel("global MPJPE (cm)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
