# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Tuning of the analytical pipeline against the 3D reference (Sec. III-E).

Coordinate descent over the hyperparameter grid (plus the hip-separation mode), on the 80
training trials only, minimising the global MPJPE (P95-trimmed, as in Table III) against
the 3D reference: starting from the initial configuration, each
parameter is swept with the others fixed and set to its best value; rounds repeat until
no parameter changes (at most 4 rounds). The test trials are not used.

Usage (3D mode, the default): .venv/bin/python -m revision.tune3d
Writes runs/revision3d_leg/tune3d.json and .md.
"""
import json

import process_all as pa
from revision.common import ANA_CFG, GT_MODE, OUT, build_trials, fmt_table, metrics

# Start of the search: the initial configuration, with the deployable 3D hips.
START = {**pa.ANALYTICAL_CFG["initial"], "hip_sep_mode": ANA_CFG["hip_sep_mode"]}

GRID = {
    "cutoff_freq": [7, 9, 11, 13],
    "filter_order": [5, 6, 7],
    "pca_percentile": [5, 10, 20, 30],
    "madgwick_gain": [0.01, 0.02, 0.033],
    "slerp_clip_min": [0.3, 0.5],  # slerp_clip_max = 1 - min
    "calibration_samples": [60, 70, 80, 100],
    "fusion_filter": ["madgwick", "ekf"],
    "pivot_height_threshold": [0.005, 0.01, 0.015],
    "swing_velocity_threshold": [0.3, 0.5, 0.7],
    "hip_sep_mode": ["tape", "k_scaled"],
}


def as_cfg(cur):
    c = dict(cur)
    c["slerp_clip_max"] = 1.0 - c["slerp_clip_min"]
    return c


def name(par, val):
    return f"{par}={val}"


def main():
    assert GT_MODE == "3d"
    cur = {k: START[k] for k in GRID}
    history = []
    for rnd in range(1, 5):
        changed = False
        for par, vals in GRID.items():
            cfgs = {name(par, v): as_cfg({**cur, par: v}) for v in vals}
            tr = build_trials(ana_cfgs=cfgs, nets=(), split_subset="train_subjects")
            res = {v: metrics(tr, name(par, v)) for v in vals}
            best = min(vals, key=lambda v: res[v]["MPJPE"])
            for v in vals:
                history.append({"round": rnd, "parameter": par, "value": v, "MPJPE": res[v]["MPJPE"],
                                "RelMPJPE": res[v]["RelMPJPE"], "selected": v == best})
            print(rnd, par, {v: round(res[v]["MPJPE"], 4) for v in vals}, "->", best, flush=True)
            if best != cur[par]:
                cur[par] = best
                changed = True
        if not changed:
            break
    final = build_trials(ana_cfgs={"final": as_cfg(cur), "initial": as_cfg({k: START[k] for k in GRID} | {"hip_sep_mode": "tape"})},
                         nets=(), split_subset="train_subjects")
    summary = {"selected": cur, "rounds": rnd, "train_final": metrics(final, "final"),
               "train_initial_cfg": metrics(final, "initial"), "history": history}
    (OUT / "tune3d.json").write_text(json.dumps(summary, indent=1, default=str))
    md = ["# Analytical pipeline re-tuned on the 3D reference (80 training trials)\n",
          f"Selected: `{cur}` after {rnd} round(s). Training MPJPE {summary['train_final']['MPJPE']:.4f} m "
          f"(initial configuration with tape hip width: {summary['train_initial_cfg']['MPJPE']:.4f} m).\n",
          fmt_table([h for h in history if h["round"] == rnd], ["parameter", "value", "MPJPE", "RelMPJPE", "selected"])]
    (OUT / "tune3d.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
