# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Integration baselines and stage ablation of the analytical pipeline
(contribution of each component).

Baselines (same pelvis-relative pose as the analytical pipeline, different
global displacement):
  strapdown_femur  Madgwick orientation + unconstrained double integration of
                   the two femoral IMUs (pelvis displacement = mean of both).
  zupt_shank       Madgwick orientation + double integration of the two shank
                   IMUs with zero-velocity updates of the ankle (lever-arm
                   corrected) during the stance phases detected from the IMUs
                   by the analytical support-foot heuristic; pelvis
                   displacement = mean of both ankle displacements.

Analytical stage ablations (one change at a time):
  ekf, no_pca_heading, pelvis_right_femur, no_swing_override, oracle_pivot
  (support foot from the optical reference instead of the heuristic).

Usage: .venv/bin/python -m revision.baselines
"""

import json

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

import process_all as pa
from revision.common import (
    JOINTS, OUT, build_trials, metrics, run_analytical, fmt_table,
)

G = 9.81


def _world_free_acc(mcd, quats, key, rot_fix, cal):
    s = {"rf": "RF", "lf": "LF", "rt": "RT", "lt": "LT"}[key]
    acc, gyr = pa.reorient_data(mcd[f"acceleration_{s}"], mcd[f"gyro_{s}"], calibration_samples=cal)
    aw = quats[key].apply(acc)
    # gravity + static bias from the initial rest period
    aw = aw - aw[:cal].mean(0)
    ww = quats[key].apply(gyr)
    return rot_fix.apply(aw), rot_fix.apply(ww)


def _integrate(a, dt, v0=None):
    v = np.zeros_like(a)
    p = np.zeros_like(a)
    for i in range(1, len(a)):
        v[i] = v[i - 1] + 0.5 * (a[i] + a[i - 1]) * dt[i - 1]
        p[i] = p[i - 1] + 0.5 * (v[i] + v[i - 1]) * dt[i - 1]
    return v, p


def _assemble(rec, pelvis):
    hc = (rec["hip_r"] + rec["hip_l"]) / 2.0
    return {j: rec[j] - hc + pelvis for j in JOINTS}


def strapdown_femur(files):
    rec, I = run_analytical(files, return_internals=True)
    mcd, q, rf, cal = I["mcd"], I["quats"], I["rot_fix"], I["cfg"]["calibration_samples"]
    dt = np.diff(mcd["time"]) / 1000.0
    disp = []
    for k in ("rf", "lf"):
        a, _ = _world_free_acc(mcd, q, k, rf, cal)
        a[:cal] = 0.0  # at rest
        disp.append(_integrate(a, dt)[1])
    return _assemble(rec, np.mean(disp, axis=0))


def zupt_shank(files):
    rec, I = run_analytical(files, return_internals=True)
    mcd, q, rf, cal = I["mcd"], I["quats"], I["rot_fix"], I["cfg"]["calibration_samples"]
    tl = mcd["measures"]["tibia_length"]
    dt = np.diff(mcd["time"]) / 1000.0
    right_pivot = I["right_pivot"]
    disp = []
    for k, stance in (("rt", right_pivot), ("lt", ~right_pivot)):
        a, w = _world_free_acc(mcd, q, k, rf, cal)
        # lever arm from the sensor (mid-tibia) to the ankle, in the optical frame
        lever = rf.apply(q[k].apply(np.array([0.0, 0.0, -tl / 2.0])))
        stance = stance.copy()
        stance[:cal] = True
        v = np.zeros_like(a)
        p = np.zeros_like(a)
        for i in range(1, len(a)):
            v[i] = v[i - 1] + 0.5 * (a[i] + a[i - 1]) * dt[i - 1]
            if stance[i]:
                # zero ankle velocity: v_sensor + w x lever = 0
                v[i] = -np.cross(w[i], lever[i])
            p[i] = p[i - 1] + 0.5 * (v[i] + v[i - 1]) * dt[i - 1]
        ankle = p + lever - lever[0]
        disp.append(ankle)
    return _assemble(rec, np.mean(disp, axis=0))


def oracle_pivot(mcd, aruco_path):
    """Support foot from the optical reference: the ankle with the lower
    forward speed (low-pass 4 Hz), interpolated to the IMU timestamps."""
    direction = mcd["measures"]["direction"]
    ad = pa.adjust_aruco_data(pa.read_aruco_file(aruco_path), direction)
    t_imu = mcd["time"].astype(float)
    speeds = {}
    for side in ("R", "L"):
        d = ad[f"{side}_ankle_position"]
        t = d["time"].astype(float)
        x = interp1d(t, d["data"][:, 0], bounds_error=False, fill_value=(d["data"][0, 0], d["data"][-1, 0]))(t_imu)
        b, a_ = butter(4, 4.0 / 50.0)
        speeds[side] = np.abs(np.gradient(filtfilt(b, a_, x)) * 100.0)
    return speeds["R"] < speeds["L"]


ANA_VARIANTS = {
    "analytical": {},
    "ekf": {"fusion_filter": "ekf"},
    "no_pca_heading": {"pca_percentile": 100},
    "pelvis_right_femur": {"slerp_clip_min": 0.0, "slerp_clip_max": 0.0},
    "no_swing_override": {"swing_velocity_threshold": 1e9},
    "oracle_pivot": {},
    "h_oracle_pivot": {},
}
LABELS = {
    "analytical": "Analytical pipeline (full)",
    "ekf": "  EKF instead of Madgwick",
    "no_pca_heading": "  without PCA heading alignment",
    "pelvis_right_femur": "  pelvis = right femur (no SLERP)",
    "no_swing_override": "  without swing override",
    "oracle_pivot": "  support foot from optical reference (oracle: slower ankle)",
    "h_oracle_pivot": "  support foot from optical reference (oracle: lower ankle)",
    "strapdown_femur": "Strapdown double integration (femoral IMUs)",
    "zupt_shank": "Strapdown + ZUPT (shank IMUs; stance = analytical support foot)",
    "zupt_shank_imu": "Strapdown + ZUPT (shank IMUs; stance = low-rate IMU detector)",
    "zupt_shank_gt_stance": "Strapdown + ZUPT (shank IMUs; stance from optical reference)",
    "tcn_released": "TCN Lite (released)",
    "trans_released": "Transformer (released)",
}


def main():
    trials = build_trials(
        ana_cfgs=ANA_VARIANTS,
        nets=("released",),
        pivot_override_fn={"oracle_pivot": oracle_pivot, "h_oracle_pivot": oracle_pivot_height},
        extra_ana_fns={"strapdown_femur": strapdown_femur, "zupt_shank": zupt_shank,
                       "zupt_shank_imu": zupt_shank_imu, "zupt_shank_gt_stance": zupt_shank_gt_stance},
        cache="baselines_v2.pkl",
    )
    rows = []
    for k, lab in LABELS.items():
        m = metrics(trials, k)
        # endpoint pelvis error
        ends = []
        for t in trials:
            v = t["valid"][k]
            ends.append(np.linalg.norm(t["preds"][k][v][-1, :2].mean(0) - t["gt"][v][-1, :2].mean(0)))
        rows.append({"Method": lab, "MPJPE": m["MPJPE"], "MPJPE untrimmed": m["MPJPE_untrimmed"],
                     "Rel. MPJPE": m["RelMPJPE"], "pelvis endpoint (m)": float(np.mean(ends)),
                     "ΔMPJPE vs full": m["MPJPE"] - metrics(trials, "analytical")["MPJPE"] if k in ANA_VARIANTS else ""})
    md = ["# Baselines and analytical stage ablation\n",
          "All rows use the same 20 test trials and the paper's P95-trimmed metrics. The two integration baselines reuse the analytical pelvis-relative pose, so they differ only in the global displacement.\n",
          fmt_table(rows, list(rows[0].keys()))]
    # support-foot detection accuracy of the heuristic vs the optical oracle
    acc = []
    for _, m_, a_ in __import__("revision.common", fromlist=["test_files"]).test_files():
        _, I = run_analytical((m_, a_), return_internals=True)
        o = oracle_pivot(I["mcd"], a_)
        acc.append(np.mean(I["right_pivot"][100:] == o[100:]))
    md.append(f"\nAgreement of the IMU support-foot heuristic with the optical support foot (after the 1 s rest): {np.mean(acc)*100:.1f} ± {np.std(acc)*100:.1f} % of samples.")
    (OUT / "baselines.md").write_text("\n".join(md) + "\n")
    (OUT / "baselines.json").write_text(json.dumps(rows, indent=1, default=float))
    print("\n".join(md))



def gt_stance_on_imu_time(mcd, aruco_path, frac=0.25):
    """Per-leg stance from the optical ankle forward speed, on the IMU timestamps."""
    direction = mcd["measures"]["direction"]
    ad = pa.adjust_aruco_data(pa.read_aruco_file(aruco_path), direction)
    t_imu = mcd["time"].astype(float)
    out = {}
    b, a_ = butter(4, 4.0 / 50.0)
    for side in ("R", "L"):
        d = ad[f"{side}_ankle_position"]
        x = interp1d(d["time"].astype(float), d["data"][:, 0], bounds_error=False,
                     fill_value=(d["data"][0, 0], d["data"][-1, 0]))(t_imu)
        v = np.abs(np.gradient(filtfilt(b, a_, x)) * 100.0)
        out[side] = v < frac * np.percentile(v, 95)
    return out


def oracle_pivot_height(mcd, aruco_path):
    """Support foot = the optical ankle that is lower (height), on IMU time."""
    direction = mcd["measures"]["direction"]
    ad = pa.adjust_aruco_data(pa.read_aruco_file(aruco_path), direction)
    t_imu = mcd["time"].astype(float)
    z = {}
    b, a_ = butter(4, 4.0 / 50.0)
    for side in ("R", "L"):
        d = ad[f"{side}_ankle_position"]
        zz = interp1d(d["time"].astype(float), d["data"][:, 2], bounds_error=False,
                      fill_value=(d["data"][0, 2], d["data"][-1, 2]))(t_imu)
        z[side] = filtfilt(b, a_, zz)
    return z["R"] < z["L"]


def _zupt_with(files, stance_fn):
    rec, I = run_analytical(files, return_internals=True)
    mcd, q, rf, cal = I["mcd"], I["quats"], I["rot_fix"], I["cfg"]["calibration_samples"]
    tl = mcd["measures"]["tibia_length"]
    dt = np.diff(mcd["time"]) / 1000.0
    st = stance_fn(mcd, files[1], I)
    disp = []
    for k, side in (("rt", "R"), ("lt", "L")):
        a, w = _world_free_acc(mcd, q, k, rf, cal)
        lever = rf.apply(q[k].apply(np.array([0.0, 0.0, -tl / 2.0])))
        stance = st[side].copy()
        stance[:cal] = True
        v = np.zeros_like(a)
        p = np.zeros_like(a)
        for i in range(1, len(a)):
            v[i] = v[i - 1] + 0.5 * (a[i] + a[i - 1]) * dt[i - 1]
            if stance[i]:
                v[i] = -np.cross(w[i], lever[i])
            p[i] = p[i - 1] + 0.5 * (v[i] + v[i - 1]) * dt[i - 1]
        disp.append(p + lever - lever[0])
    return _assemble(rec, np.mean(disp, axis=0))


def _imu_stance(mcd, aruco_path, I, win=5):
    """Shank stance detector from IMU only: low angular rate and specific force close to g."""
    out = {}
    for s in ("R", "L"):
        g = np.linalg.norm(mcd[f"gyro_{s}T"], axis=1)
        a = np.linalg.norm(mcd[f"acceleration_{s}T"], axis=1)
        ker = np.ones(win) / win
        gs = np.convolve(g, ker, "same")
        as_ = np.convolve(np.abs(a - G), ker, "same")
        out[s] = (gs < np.percentile(gs, 40)) & (as_ < 1.5)
    return out


def zupt_shank_imu(files):
    return _zupt_with(files, _imu_stance)


def zupt_shank_gt_stance(files):
    return _zupt_with(files, lambda mcd, ap, I: gt_stance_on_imu_time(mcd, ap))


if __name__ == "__main__":
    main()
