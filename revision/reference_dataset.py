"""
Optical reference uncertainty proxies and dataset statistics over all 120 trials
(R1 MC5, MC12, minors on frame rate, missing detections, durations; R2 #5, #7; R3).

  * ArUco stream: effective frame rate, detection rate and gaps per marker
  * rigid-segment length variability (femur: camera-side hip-knee; tibia: knee-ankle)
  * high-frequency position noise (residual above 6 Hz) per axis
  * jitter during the initial standing rest
  * IMU stream: sampling rate, packet gaps, trial duration
  * IMU-camera synchronisation check: lag maximising the correlation between
    the optical knee angle and the IMU-only analytical knee angle

Usage: .venv/bin/python -m revision.reference_dataset
"""

import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

import process_all as pa
import models.nn_static_pivot as nsp
from revision.common import OUT, ROOT, run_analytical, fmt_table

MARKERS = ["hip_position", "R_knee_position", "L_knee_position", "R_ankle_position", "L_ankle_position"]


def hp_resid(x, fs, fc=6.0):
    b, a = butter(4, fc / (fs / 2))
    return x - filtfilt(b, a, x, axis=0)


def knee_angle(h, k, a):
    u, w = h - k, a - k
    c = np.sum(u * w, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-9)
    return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def per_trial(args):
    subj, mcd_path, aruco_path = args
    out = {"subject": subj, "trial": os.path.relpath(mcd_path, ROOT)}  # machine-independent path
    # raw aruco (all timestamps incl. empty cells)
    import csv
    with open(aruco_path) as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    t_all = np.array([int(r["time"]) for r in rows])
    t_all = t_all[t_all >= 0]
    dts = np.diff(t_all)
    out["aruco_fps"] = 1000.0 / np.median(dts)
    out["aruco_frames"] = len(t_all)
    with open(mcd_path) as f:
        meas = pa.csv_comment(f.readline())
    direction = meas["direction"]
    near = direction  # direction R: right leg faces the camera (hidden leg = L)
    ad = pa.read_aruco_file(aruco_path)
    for mk in MARKERS:
        tm = ad[mk]["time"]
        out[f"det_{mk}"] = len(tm) / max(len(t_all), 1)
        present = np.isin(t_all, tm)
        # longest run of missing frames, in ms
        gaps, run = [], 0
        for p in present:
            if not p:
                run += 1
            elif run:
                gaps.append(run)
                run = 0
        if run:
            gaps.append(run)
        out[f"maxgap_ms_{mk}"] = (max(gaps) if gaps else 0) * np.median(dts)
    fs = out["aruco_fps"]

    # common frames of all markers
    common = set(ad[MARKERS[0]]["time"])
    for mk in MARKERS[1:]:
        common &= set(ad[mk]["time"])
    common = np.array(sorted(common))
    out["frames_all_markers"] = len(common) / max(len(t_all), 1)
    P = {}
    for mk in MARKERS:
        idx = np.searchsorted(ad[mk]["time"], common)
        P[mk] = ad[mk]["data"][idx]
    # resample to a uniform grid for filtering (linear, within common frames)
    tg = np.arange(common[0], common[-1], 1000.0 / fs)
    U = {mk: interp1d(common, P[mk], axis=0)(tg) for mk in MARKERS}
    s = near
    fem = np.linalg.norm(U["hip_position"] - U[f"{s}_knee_position"], axis=1)
    tib_n = np.linalg.norm(U[f"{s}_knee_position"] - U[f"{s}_ankle_position"], axis=1)
    o = "L" if s == "R" else "R"
    tib_f = np.linalg.norm(U[f"{o}_knee_position"] - U[f"{o}_ankle_position"], axis=1)
    for name, L in (("femur_near", fem), ("tibia_near", tib_n), ("tibia_far", tib_f)):
        out[f"{name}_mean"] = L.mean()
        out[f"{name}_sd"] = L.std()
    # high-frequency noise per axis (residual above 6 Hz), pooled over markers
    R = np.concatenate([hp_resid(U[mk], fs) for mk in MARKERS])
    out["hf_sd_x"], out["hf_sd_y"], out["hf_sd_z"] = R.std(0)
    # depth (Y) spread: total SD of Y per marker (lateral should be ~constant)
    out["y_sd"] = np.mean([U[mk][:, 1].std() for mk in MARKERS])

    # IMU stream
    mcd = pa.read_mcd_file(mcd_path, cutoff_freq=None)
    ti = mcd["time"]
    di = np.diff(ti)
    out["imu_fs"] = 1000.0 / np.mean(di)
    out["imu_dt_sd_ms"] = di.std()
    out["imu_gaps_gt15ms"] = int(np.sum(di > 15))
    out["imu_max_gap_ms"] = float(di.max())
    out["duration_s"] = (ti[-1] - ti[0]) / 1000.0
    out["imu_samples"] = len(ti)
    out["overlap_s"] = (min(ti[-1], t_all[-1]) - max(ti[0], t_all[0])) / 1000.0

    # synchronisation check: optical vs IMU-only analytical knee angle of the near leg
    try:
        rec = run_analytical((mcd_path, aruco_path))
        ka_imu = knee_angle(rec[f"hip_{s.lower()}"], rec[f"knee_{s.lower()}"], rec[f"ankle_{s.lower()}"])
        ka_opt = knee_angle(U["hip_position"], U[f"{s}_knee_position"], U[f"{s}_ankle_position"])
        # both on a 100 Hz grid over the overlap
        t0, t1 = max(ti[0], tg[0]) + 1000, min(ti[-1], tg[-1]) - 200
        grid = np.arange(t0, t1, 10.0)
        a_ = interp1d(ti, ka_imu)(grid)
        b_ = interp1d(tg, ka_opt)(grid)
        a_ = (a_ - a_.mean()) / a_.std()
        b_ = (b_ - b_.mean()) / b_.std()
        lags = np.arange(-30, 31)  # +-300 ms
        cc = []
        for l in lags:
            x = a_[max(0, l): len(a_) + min(0, l)]
            y = b_[max(0, -l): len(b_) + min(0, -l)]
            cc.append(np.corrcoef(x, y)[0, 1])
        out["sync_lag_ms"] = float(lags[int(np.argmax(cc))] * 10)
        out["sync_peak_r"] = float(np.max(cc))
    except Exception as e:  # pragma: no cover
        out["sync_lag_ms"] = np.nan
        out["sync_err"] = str(e)
    # accelerometer saturation: samples in which any accelerometer axis of any node is at the int16
    # full scale of the MPU-6050 (|raw| >= 32767)
    with open(mcd_path) as f:
        lines = f.read().splitlines()[2:]
    acc = [c.split(";") for c in lines]
    acc = [r for r in acc if len(r) >= 12]
    sat = [any(abs(int(v)) >= 32767 for k in (2, 5, 8, 11) for v in r[k].split(",")) for r in acc]
    out["acc_samples"] = len(sat)
    out["acc_saturated_samples"] = int(np.sum(sat))
    out["height"] = meas.get("height")
    out["age"] = meas.get("age")
    out["femur_anthro"] = meas.get("femur_length")
    out["tibia_anthro"] = meas.get("tibia_length")
    out["hip_width"] = meas.get("hip_width")
    out["direction"] = direction
    return out


def ms(x, d=2, scale=1.0):
    x = np.asarray(x, float) * scale
    x = x[np.isfinite(x)]
    return f"{x.mean():.{d}f} ± {x.std():.{d}f} (range {x.min():.{d}f}–{x.max():.{d}f})"


def main():
    files = [(str(s), m, a) for m, a, s in nsp.discover_captures(ROOT / "DataSet")]
    with Pool(16) as p:
        R = p.map(per_trial, files)
    md = ["# Optical reference uncertainty and dataset statistics (all 120 trials)\n"]
    g = lambda k: [r[k] for r in R if k in r]  # noqa: E731
    md.append("## Dataset\n")
    subj = {r["subject"]: r for r in R}
    md.append(f"- Trials: {len(R)} from {len(subj)} subjects; directions: {sum(r['direction']=='R' for r in R)} R / {sum(r['direction']=='L' for r in R)} L.")
    md.append(f"- Trial duration (IMU): {ms(g('duration_s'))} s; total {np.sum(g('duration_s'))/60:.1f} min; IMU samples per trial {ms(g('imu_samples'),0)}; total {int(np.sum(g('imu_samples')))} samples.")
    md.append(f"- IMU–camera overlap per trial: {ms(g('overlap_s'))} s.")
    md.append(f"- IMU sampling rate: {ms(g('imu_fs'),1)} Hz; timestamp jitter SD {ms(g('imu_dt_sd_ms'),2)} ms; intervals > 15 ms per trial: {ms(g('imu_gaps_gt15ms'),1)}; longest gap {np.max(g('imu_max_gap_ms')):.0f} ms.")
    md.append(f"- Camera (ArUco) frame rate: {ms(g('aruco_fps'),1)} fps; frames per trial {ms(g('aruco_frames'),0)}.")
    hts = [subj[s]['height'] for s in subj if subj[s]['height']]
    ages = [subj[s]['age'] for s in subj if subj[s]['age']]
    md.append(f"- Participants: height {ms(hts)} m; age {ms(ages,1)} years; anthropometric femur {ms([subj[s]['femur_anthro'] for s in subj],3)} m, tibia {ms([subj[s]['tibia_anthro'] for s in subj],3)} m, hip width {ms([subj[s]['hip_width'] for s in subj],3)} m.")
    split = json.loads((ROOT / "data_split.json").read_text())
    split_rows = []
    for label, sids in (
        (f"All ({len(subj)})", sorted(subj, key=int)),
        (f"Training ({len(split['train_subjects'])})", [str(x) for x in split["train_subjects"]]),
        (f"Validation ({len(split['val_subjects'])})", [str(x) for x in split["val_subjects"]]),
        (f"Test ({len(split['test_subjects'])})", [str(x) for x in split["test_subjects"]]),
    ):
        split_rows.append({
            "subset": label,
            "age (years)": ms([subj[s]["age"] for s in sids], 1),
            "height (m)": ms([subj[s]["height"] for s in sids], 2),
            "femur (m)": ms([subj[s]["femur_anthro"] for s in sids], 3),
            "tibia (m)": ms([subj[s]["tibia_anthro"] for s in sids], 3),
            "hip breadth (m)": ms([subj[s]["hip_width"] for s in sids], 3),
        })
    md.append("\n### Anthropometry by split (Table S6)\n")
    md.append(fmt_table(split_rows, list(split_rows[0].keys())) + "\n")
    test = {str(x) for x in split["test_subjects"]}
    for lab, rs in (("all trials", R), ("test trials", [r for r in R if r["subject"] in test])):
        n, k = sum(r["acc_samples"] for r in rs), sum(r["acc_saturated_samples"] for r in rs)
        md.append(f"- Accelerometer saturation ({lab}): {k} of {n} samples ({100 * k / n:.3f} %) have an axis at full scale.")
    md.append("\n## Marker detection\n")
    rows = []
    for mk in MARKERS:
        rows.append({"marker": mk.replace("_position", ""), "detection rate": f"{np.mean(g('det_'+mk))*100:.1f} % (min {np.min(g('det_'+mk))*100:.1f} %)",
                     "longest gap per trial (ms)": f"median {np.median(g('maxgap_ms_'+mk)):.0f}, max {np.max(g('maxgap_ms_'+mk)):.0f}"})
    md.append(fmt_table(rows, list(rows[0].keys())))
    md.append(f"\nFrames with all five markers detected: {ms(g('frames_all_markers'),3,100)} %. Missing detections are linearly interpolated onto the IMU timestamps within the time span covered by all markers (evaluate_full_neural_vs_analytical.get_ground_truth_global_trajectory).")
    md.append("\n## Uncertainty proxies of the optical reference\n")
    md.append(f"- Within-trial SD of the 3D hip–knee marker distance (camera side): {ms(g('femur_near_sd'),1,100)} cm (mean length {ms(g('femur_near_mean'),3)} m).")
    md.append(f"- Within-trial SD of the 3D knee–ankle marker distance: near leg {ms(g('tibia_near_sd'),1,100)} cm; far leg {ms(g('tibia_far_sd'),1,100)} cm.")
    md.append(f"- High-frequency noise (residual above 6 Hz) per axis: X {ms(g('hf_sd_x'),2,100)} cm, Y (depth) {ms(g('hf_sd_y'),2,100)} cm, Z {ms(g('hf_sd_z'),2,100)} cm.")
    md.append(f"- Total SD of the depth (Y) coordinate of a marker within a trial: {ms(g('y_sd'),1,100)} cm.")
    if g("rest_sd"):
        md.append(f"- Marker jitter during the initial standing rest: {ms(g('rest_sd'),2,100)} cm (SD per axis, averaged).")
    md.append("\nA rigid segment has constant length, so the length SD bounds the combined error of two markers plus skin motion. Under independent errors the per-marker uncertainty is about SD/√2.")
    md.append("\n## IMU–camera synchronisation check\n")
    lag = np.array(g("sync_lag_ms"), float)
    md.append(f"Lag that maximises the correlation between the optical knee angle and the IMU-only analytical knee angle (near leg, ±300 ms search): {ms(lag,1)} ms; median {np.nanmedian(lag):.0f} ms; |lag| ≤ 30 ms in {np.mean(np.abs(lag)<=30)*100:.0f} % of trials; peak correlation {ms(g('sync_peak_r'),2)}.")
    (OUT / "reference_dataset.md").write_text("\n".join(md) + "\n")
    (OUT / "reference_dataset.json").write_text(json.dumps(R, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
