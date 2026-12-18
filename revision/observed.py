# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Re-evaluation on observed optical frames only (selection bias from frames with all markers
detected; handling of missing ArUco detections).

The evaluation of the manuscript interpolates every marker linearly onto the IMU
timestamps over the span covered by all markers, including gaps of up to several
seconds. Here each joint-frame is kept only if its marker was actually detected
within ±20 ms of the IMU timestamp (camera at 30 fps, frame period 33 ms).

Usage: .venv/bin/python -m revision.observed
"""

import json

import numpy as np

import process_all as pa
from revision.common import OUT, build_trials, fmt_table

MK = {0: "hip_position", 1: "hip_position", 2: "R_knee_position", 3: "L_knee_position",
      4: "R_ankle_position", 5: "L_ankle_position"}
METHODS = {
    "analytical": "Analytical",
    "tcn_released": "TCN Lite (released)",
    "trans_released": "Transformer (released)",
}
TOL = 20.0


def observed_masks(t):
    mcd = pa.read_mcd_file(t["mcd_path"], cutoff_freq=None)
    n = len(t["gt"])
    ti = mcd["time"][t["first_valid"]: t["first_valid"] + n].astype(float)
    ad = pa.read_aruco_file(t["aruco_path"])
    M = np.zeros((n, 6), dtype=bool)
    gap = np.zeros((n, 6))
    for j, mk in MK.items():
        td = np.sort(ad[mk]["time"].astype(float))
        k = np.clip(np.searchsorted(td, ti), 1, len(td) - 1)
        d = np.minimum(np.abs(ti - td[k - 1]), np.abs(td[k] - ti))
        M[:, j] = d <= TOL
        gap[:, j] = d
    return M, gap


def trimmed_mpjpe(E_list, M_list, pct=95.0):
    vals = []
    for j in range(6):
        e = np.concatenate([E[:, j][M[:, j]] for E, M in zip(E_list, M_list)])
        if pct < 100:
            e = e[e <= np.percentile(e, pct)]
        vals.append(e.mean())
    return float(np.mean(vals)), vals


def main():
    trials = build_trials(nets=("released",), cache="baseline.pkl")
    masks = {t["id"]: observed_masks(t) for t in trials}
    md = ["# Evaluation on observed optical frames only\n"]
    allM = np.concatenate([masks[t["id"]][0] for t in trials])
    allG = np.concatenate([masks[t["id"]][1] for t in trials])
    names = ["hip", "hip", "knee R", "knee L", "ankle R", "ankle L"]
    md.append("Share of evaluated IMU frames whose marker was detected within ±20 ms, and share lying in a gap longer than 100 ms (i.e. > 100 ms from the nearest detection):\n")
    rows = [{"joint marker": names[j], "observed": f"{allM[:, j].mean()*100:.1f} %", "in gap > 100 ms": f"{(allG[:, j] > 100).mean()*100:.1f} %", "in gap > 300 ms": f"{(allG[:, j] > 300).mean()*100:.1f} %"} for j in [0, 2, 3, 4, 5]]
    md.append(fmt_table(rows, list(rows[0].keys())))
    rows = []
    for k, name in METHODS.items():
        E_all, M_all, M_one = [], [], []
        for t in trials:
            v = t["valid"][k]
            E = np.linalg.norm(t["preds"][k] - t["gt"], axis=2)
            E_all.append(E[v])
            M_all.append(np.ones_like(masks[t["id"]][0][v]))
            M_one.append(masks[t["id"]][0][v])
        full, _ = trimmed_mpjpe(E_all, M_all)
        obs, per = trimmed_mpjpe(E_all, M_one)
        full_u, _ = trimmed_mpjpe(E_all, M_all, 100)
        obs_u, _ = trimmed_mpjpe(E_all, M_one, 100)
        rows.append({"Method": name, "MPJPE (paper, interpolated GT)": full, "MPJPE observed only": obs,
                     "untrimmed, interpolated": full_u, "untrimmed, observed": obs_u,
                     "knee (obs.)": float(np.mean(per[2:4])), "ankle (obs.)": float(np.mean(per[4:6]))})
    md.append("\n## MPJPE (m), P95-trimmed per joint as in the paper unless noted\n")
    md.append(fmt_table(rows, list(rows[0].keys())))
    ana = rows[0]["MPJPE observed only"]
    md.append("\nReduction vs analytical on observed frames: " + "; ".join(f"{r['Method']} {100*(1-r['MPJPE observed only']/ana):+.1f} %" for r in rows[1:]))
    md.append("\nNote: 3D reference (ArUco marker poses); the far-side hip is constructed from the near (camera-side) hip marker, so it counts as observed whenever that marker is detected.")
    (OUT / "observed.md").write_text("\n".join(md) + "\n")
    (OUT / "observed.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
