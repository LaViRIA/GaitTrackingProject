# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
One-at-a-time sensitivity of the analytical pipeline around the selected
configuration of the paper, with the paper's MPJPE, on the 20
training subjects (selection set) and the 5 test subjects.

Usage: .venv/bin/python -m revision.sensitivity
"""
import json
from revision.common import OUT, build_trials, metrics, fmt_table, ANA_CFG

GRID = {
    "cutoff_freq": [5, 7, 9, 11, 13, 15],
    "filter_order": [2, 4, 6, 8],
    "pca_percentile": [0, 5, 20, 40, 60],
    "madgwick_gain": [0.005, 0.01, 0.02, 0.033, 0.05, 0.1],
    "calibration_samples": [40, 60, 100, 150],
    "pivot_height_threshold": [0.0, 0.005, 0.01, 0.02, 0.04],
    "swing_velocity_threshold": [0.1, 0.3, 0.7, 1.5, 1e9],
}


def main():
    cfgs = {"base": {}}
    for p, vals in GRID.items():
        for v in vals:
            if v != ANA_CFG[p]:
                cfgs[f"{p}={v}"] = {p: v}
    res = {}
    for subset in ("train_subjects", "test_subjects"):
        tr = build_trials(ana_cfgs=cfgs, nets=(), split_subset=subset)
        res[subset] = {k: metrics(tr, k)["MPJPE"] for k in cfgs}
    rows = []
    for p, vals in GRID.items():
        for v in vals:
            k = "base" if v == ANA_CFG[p] else f"{p}={v}"
            rows.append({"parameter": p, "value": ("off" if v == 1e9 else v) if True else v, "selected": "◀" if v == ANA_CFG[p] else "",
                         "MPJPE train (m)": res["train_subjects"][k], "MPJPE test (m)": res["test_subjects"][k]})
    md = ["# One-at-a-time sensitivity of the analytical pipeline\n",
          "Each row changes one parameter from the selected configuration (◀). MPJPE as in the paper (P95-trimmed), 80 training trials and 20 test trials.\n",
          fmt_table(rows, list(rows[0].keys()))]
    for subset in res:
        v = list(res[subset].values())
        md.append(f"\n{subset}: range over all variants {min(v):.4f}–{max(v):.4f} m (selected {res[subset]['base']:.4f} m).")
    (OUT / "sensitivity.md").write_text("\n".join(md) + "\n")
    (OUT / "sensitivity.json").write_text(json.dumps(res, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
