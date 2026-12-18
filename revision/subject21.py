# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""Why does Subject 21 drift? Per-trial features vs the training distribution."""
import json
import numpy as np
import process_all as pa
import models.nn_static_pivot as nsp
from revision.common import OUT, ROOT, fmt_table

def feats(m, a):
    mcd = pa.read_mcd_file(m, cutoff_freq=7)
    f = {}
    for s in ["RF", "RT", "LF", "LT"]:
        g = mcd[f"acceleration_{s}"][:100].mean(0)
        # sensor +X should point up (README): tilt = angle between rest gravity and +X
        f[f"tilt_{s}"] = float(np.degrees(np.arccos(np.clip(g[0] / np.linalg.norm(g), -1, 1))))
        f[f"gyro_rms_{s}"] = float(np.sqrt((mcd[f"gyro_{s}"][100:] ** 2).sum(1).mean()))
        f[f"acc_sd_{s}"] = float(np.linalg.norm(mcd[f"acceleration_{s}"][100:].std(0)))
    ad = pa.adjust_aruco_data(pa.read_aruco_file(a), mcd["measures"]["direction"])
    h = ad["hip_position"]
    f["speed"] = float(abs(h["data"][-1, 0] - h["data"][0, 0]) / ((h["time"][-1] - h["time"][0]) / 1000))
    f["femur"] = mcd["measures"]["femur_length"]; f["tibia"] = mcd["measures"]["tibia_length"]
    f["hip_width"] = mcd["measures"]["hip_width"]; f["height"] = mcd["measures"]["height"]
    return f

def main():
    split = json.load(open(ROOT / "data_split.json"))
    train = {str(s) for s in split["train_subjects"]}
    rows = []
    for m, a, s in nsp.discover_captures(ROOT / "DataSet"):
        rows.append({"subject": str(s), "trial": m.split("/")[-1], **feats(m, a)})
    keys = [k for k in rows[0] if k not in ("subject", "trial")]
    T = np.array([[r[k] for k in keys] for r in rows if r["subject"] in train])
    mu, sd = T.mean(0), T.std(0) + 1e-9
    out = []
    for s in ["14", "15", "18", "21", "24"]:
        X = np.array([[r[k] for k in keys] for r in rows if r["subject"] == s])
        z = (X.mean(0) - mu) / sd
        top = np.argsort(-np.abs(z))[:5]
        out.append({"subject": s, "max |z|": float(np.abs(z).max()),
                    "most atypical features (z vs training)": ", ".join(f"{keys[i]} {z[i]:+.1f} ({X.mean(0)[i]:.2f})" for i in top)})
    md = ["# Test-subject features compared with the 20 training subjects\n",
          "Per-subject means of trial features, z-scored against the training trials. Tilt: angle (°) between the rest gravity vector and the sensor +X axis (nominally up); gyro RMS in rad/s; speed in m/s from the hip marker.\n",
          fmt_table(out, list(out[0].keys())),
          "\nTraining range: " + "; ".join(f"{k} {T[:, i].min():.2f}–{T[:, i].max():.2f}" for i, k in enumerate(keys) if k.startswith(("tilt", "speed", "femur", "tibia", "height")))]
    s21 = [r for r in rows if r["subject"] == "21"]
    md.append("\nSubject 21 trials: " + "; ".join(f"{r['trial']}: speed {r['speed']:.2f}, tilts RF {r['tilt_RF']:.0f}° RT {r['tilt_RT']:.0f}° LF {r['tilt_LF']:.0f}° LT {r['tilt_LT']:.0f}°" for r in s21))
    (OUT / "subject21.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

if __name__ == "__main__":
    main()
