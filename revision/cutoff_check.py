# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Screening of the input low-pass cutoff of TCN Lite (Sec. III-F: moving the 7 Hz cutoff within
5-13 Hz). The networks filter their inputs at 7 Hz (models/*.py, CUTOFF_FREQ), a value that was
not tuned; the analytical pipeline uses 13 Hz (Sec. III-D, selected in Sec. III-E). TCN Lite is retrained with
cutoffs of 5-13 Hz (seeds 42 and 1, shortened training of 90 epochs) by
reproducibility/cutoff_check.sh and scored here on the VALIDATION subjects only (global and
pelvis-relative MPJPE, P95-trimmed, as in the paper). The test subjects are never read.

Two commands:
  score FC SEED...   run from inside a training snapshot of cutoff FC (whose
                     models/nn_static_pivot.py filters the evaluation input at FC);
                     appends one JSON line per seed to --out
  summary            reads --out and writes runs/revision3d_leg/cutoff_check.{json,md}
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def score(fc, seeds, out):
    sys.path.insert(0, str(Path.cwd()))
    import models.nn_static_pivot as nsp
    import revision.common as C

    if float(nsp.CUTOFF_FREQ) != float(fc):
        raise SystemExit(f"this snapshot filters at {nsp.CUTOFF_FREQ} Hz, not {fc} Hz")
    runs = Path.cwd().parent
    keys = []
    for s in seeds:
        d = runs / f"fc{fc}_s{s}"
        ck = d / C.NET_CKPT["tcn"]
        if (d / "DONE").exists() and ck.exists():
            key = f"fc{fc}_s{s}"
            C.CKPTS[key] = {"tcn": str(ck)}
            keys.append((key, s, d))
        else:
            print(f"  missing run {d.name}")
    if not keys:
        return
    trials = C.build_trials(ana_cfgs={}, nets=tuple(k for k, _, _ in keys), split_subset="val_subjects", cache=None)
    with open(out, "a") as f:
        for key, s, d in keys:
            m = C.metrics(trials, f"tcn_{key}")
            row = {"fc": float(fc), "seed": int(s), "best_val": C.best_val(d, "tcn"),
                   **{k: float(v) for k, v in m.items()}}
            print(f"  {key}: MPJPE {100 * row['MPJPE']:.2f} cm, Rel. {100 * row['RelMPJPE']:.2f} cm")
            f.write(json.dumps(row) + "\n")


def summary(out):
    import revision.common as C

    rows = {}
    for line in Path(out).read_text().splitlines():
        r = json.loads(line)
        rows[(r["fc"], r["seed"])] = r  # the last score of a run wins
    by_fc = defaultdict(list)
    for (fc, _), r in sorted(rows.items()):
        by_fc[fc].append(r)
    res = {}
    for fc, rs in sorted(by_fc.items()):
        g = [100 * r["MPJPE"] for r in rs]
        rel = [100 * r["RelMPJPE"] for r in rs]
        res[f"{fc:g}"] = {"seeds": [r["seed"] for r in rs], "MPJPE_cm": g, "MPJPE_mean_cm": float(np.mean(g)),
                          "RelMPJPE_cm": rel, "RelMPJPE_mean_cm": float(np.mean(rel)),
                          "best_val": [r["best_val"] for r in rs]}
    (C.OUT / "cutoff_check.json").write_text(json.dumps(res, indent=1))
    lines = ["# Input cutoff of TCN Lite (validation subjects, shortened training of 90 epochs)", "",
             "| Cutoff (Hz) | Seeds | Global MPJPE per seed (cm) | Mean (cm) | Rel. MPJPE mean (cm) |",
             "|---|---|---|---|---|"]
    for fc, r in res.items():
        lines.append(f"| {fc} | {', '.join(map(str, r['seeds']))} | {', '.join(f'{v:.2f}' for v in r['MPJPE_cm'])} "
                     f"| {r['MPJPE_mean_cm']:.2f} | {r['RelMPJPE_mean_cm']:.2f} |")
    means = [r["MPJPE_mean_cm"] for r in res.values()]
    spread = max(max(r["MPJPE_cm"]) - min(r["MPJPE_cm"]) for r in res.values())
    lines += ["", f"Range of the means: {max(means) - min(means):.2f} cm; largest difference between the seeds "
                  f"of one cutoff: {spread:.2f} cm."]
    (C.OUT / "cutoff_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "summary"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--out", required=True, help="JSON-lines file of the per-run scores")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.args[0], a.args[1:], a.out)
    else:
        summary(a.out)


if __name__ == "__main__":
    main()
