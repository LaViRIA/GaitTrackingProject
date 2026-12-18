# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Robustness and deployment realism (Sec. IV-G).

  * simulated mounting misalignment: the raw accelerometer and gyroscope data of
    the sensors are rotated by a fixed angle (all four sensors about the same sensor
    axis, or each sensor about a random axis), before filtering;
  * causal (forward-only) Butterworth filtering instead of zero-phase filtfilt;
  * segment lengths from the participant anthropometry (mcd header) instead of the
    optical markers;
  * causal + anthropometric together (deployable configuration).

Sensor axes (dataset README): +X along the segment (up), +Z forward, Y medio-lateral.

Usage: .venv/bin/python -m revision.robustness
"""

import json

import numpy as np

from revision.common import ANA_CFG, OUT, Perturbation, build_trials, metrics, fmt_table

METHODS = {"analytical": "Analytical", "tcn_released": "TCN Lite", "trans_released": "Transformer"}
SENSORS = ["RF", "RT", "LF", "LT"]


def run(p, label, rows, extra=None):
    tr = build_trials(pert=p, nets=("released",))
    r = {"Condition": label}
    for k, name in METHODS.items():
        r[name] = metrics(tr, k)["MPJPE"]
    r.update(extra or {})
    rows.append(r)
    print(r, flush=True)
    return r


def main():
    rows = []
    run(Perturbation(), "baseline", rows)
    axes = {"X (long axis, strap twist)": 0, "Y (medio-lateral)": 1, "Z (antero-posterior)": 2}
    for ax_name, ax in axes.items():
        for deg in (5, 10, 20):
            rv = np.zeros(3)
            rv[ax] = deg
            run(Perturbation(rotation_deg={s: rv for s in SENSORS}), f"all sensors {deg}° about {ax_name}", rows)
    rng = np.random.default_rng(1)
    rand_rows = []
    for deg in (5, 10, 20):
        reps = []
        for rep in range(5):
            rv = {}
            for s in SENSORS:
                u = rng.normal(size=3)
                rv[s] = deg * u / np.linalg.norm(u)
            reps.append(run(Perturbation(rotation_deg=rv), f"random axis {deg}° rep {rep}", []))
        agg = {"Condition": f"each sensor {deg}° about a random axis (5 draws, mean ± SD)"}
        for name in METHODS.values():
            v = [r[name] for r in reps]
            agg[name] = f"{np.mean(v):.4f} ± {np.std(v):.4f}"
        rows.append(agg)
        rand_rows.extend(reps)
    run(Perturbation(causal=True), "causal input filter", rows)
    run(Perturbation(anthro_lengths=True), "anthropometric segment lengths", rows)
    run(Perturbation(causal=True, anthro_lengths=True), "causal filter + anthropometric lengths", rows)
    md = ["# Robustness to sensor placement and deployment conditions (global MPJPE, m, P95-trimmed)\n",
          fmt_table(rows, ["Condition"] + list(METHODS.values())),
          "\nNetworks are evaluated without retraining. 'causal' replaces the zero-phase input filter by a forward-only Butterworth filter of the same order and cutoff (" + f"{ANA_CFG['cutoff_freq']} Hz analytical, 7 Hz networks" + "); the networks remain non-causal within their 0.25 s window. 'anthropometric' replaces the femur and tibia lengths computed from the optical markers by the tape measurements stored in each trial header."]
    (OUT / "robustness.md").write_text("\n".join(md) + "\n")
    (OUT / "robustness.json").write_text(json.dumps({"rows": rows, "random": rand_rows}, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
