"""
Full-3D optical reference from the ArUco marker poses (revision).

The reference used in the manuscript is sagittal-plane: both hips take the X and Z
of the single camera-side hip marker, and every joint is placed on a fixed lateral
plane at +-hip_width/2 (evaluate_full_neural_vs_analytical.get_ground_truth_global_trajectory).
The ArUco files, however, give the full pose (position + orientation quaternion,
w-x-y-z) of every detected marker in a gravity-aligned frame (X walking direction,
Y depth away from the camera, Z up). Here the six joint centres are built in 3D:

  * knees and ankles: joint centre = marker - n * d, where n is the marker normal
    (unit axis of the marker pointing towards the camera, i.e. closest to -Y) and d
    the inset from the skin marker to the joint centre. Markers sit on the lateral
    side of the near leg and on the medial side of the far leg, both facing the
    camera, so the joint centre lies behind the marker (away from the camera) for
    both legs.
  * hips: the single hip marker is on the camera-side pelvis. Near hip-joint centre
    = marker - n * d_hip; far hip-joint centre = near centre + l * s, where l is
    the pelvis lateral axis given by the hip marker orientation (pointing away from
    the camera) and s the hip-joint-centre separation. s is taken per trial as the
    median lateral (Y) distance between the two knee joint centres over the frames
    in which both knee markers are detected (frontal alignment of hip and knee
    centres in straight walking: 16.6 +- 2.2 cm over the 100 trials). The depth
    d_hip of the near hip-joint centre behind the hip marker is calibrated per trial
    by bilateral symmetry: on average, the pelvis midline lies on the midline of the
    two knee joint centres. (hip_width - s)/2 is reported for comparison.
    Calibrating s by equalising the two femur lengths was tried first and is
    ill-conditioned (the femur length is nearly insensitive to s).
  * depth (Y) of every marker and the marker axes are low-pass filtered (zero
    phase, FILTER_HZ) on a uniform 30.3 Hz grid; X and Z are interpolated exactly
    as in the manuscript's reference, so that collapsing Y to the fixed planes
    reproduces it.

Usage (self-check): .venv/bin/python -m revision.gt3d
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

import process_all as pa

JOINTS = ["hip_r", "hip_l", "knee_r", "knee_l", "ankle_r", "ankle_l"]
MARKERS = {"hip": "hip", "knee_r": "R_knee", "knee_l": "L_knee", "ankle_r": "R_ankle", "ankle_l": "L_ankle"}
D_KNEE, D_ANKLE, D_HIP = 0.05, 0.035, None  # D_HIP None: (hip_width - s)/2
FILTER_HZ = 6.0
FS_CAM = 30.3
TOL_MS = 20.0


def _smooth_on_grid(t, v, t_out, cutoff):
    """Interpolate v(t) onto a uniform camera-rate grid, low-pass it, and sample at t_out."""
    grid = np.arange(t[0], t[-1] + 1e-9, 1000.0 / FS_CAM)
    vg = interp1d(t, v, axis=0, kind="linear")(grid)
    if cutoff and len(grid) > 15:
        b, a = butter(3, cutoff / (FS_CAM / 2.0))
        vg = filtfilt(b, a, vg, axis=0)
    return interp1d(grid, vg, axis=0, kind="linear", bounds_error=False, fill_value=(vg[0], vg[-1]))(t_out)


def _normal(quats):
    """Marker axis closest to world -Y (towards the camera), per frame (N,3)."""
    m = R.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()  # (N,3,3), columns = marker axes
    mean_axes = m.mean(0)  # columns
    k = int(np.argmax(np.abs(mean_axes[1, :])))  # axis with the largest |Y| component
    sgn = -np.sign(mean_axes[1, k])  # make it point towards -Y
    return sgn * m[:, :, k]


def build_gt3d(mcd_path, aruco_path, d_knee=D_KNEE, d_ankle=D_ANKLE, d_hip=D_HIP,
               filter_hz=FILTER_HZ, hip_sep=None, flat=False):
    """Returns dict(gt (n,6,3), observed (n,6) bool, valid_time_mask (N,), hip_sep, ...)
    on the same IMU timestamps as the manuscript's reference.

    flat=True reproduces the manuscript's sagittal reference (for regression checks).
    """
    mcd = pa.read_mcd_file(mcd_path, cutoff_freq=None)
    direction = mcd["measures"]["direction"]
    ad = pa.adjust_aruco_data(pa.read_aruco_file(aruco_path), direction)
    mcd_time = mcd["time"].astype(float)

    t_min, t_max = -np.inf, np.inf
    for mk in MARKERS.values():
        tt = ad[f"{mk}_position"]["time"].astype(float)
        t_min, t_max = max(t_min, tt.min()), min(t_max, tt.max())
    vmask = (mcd_time >= t_min) & (mcd_time <= t_max)
    ti = mcd_time[vmask]
    n = len(ti)

    pos, nrm, obs = {}, {}, {}
    for key, mk in MARKERS.items():
        tt = ad[f"{mk}_position"]["time"].astype(float)
        p = ad[f"{mk}_position"]["data"]
        xz = interp1d(tt, p, axis=0, kind="linear")(ti)  # as in the manuscript's reference
        if not flat:
            xz[:, 1] = _smooth_on_grid(tt, p[:, 1], ti, filter_hz)
        pos[key] = xz
        to = ad[f"{mk}_orientation"]["time"].astype(float)
        nv = _normal(ad[f"{mk}_orientation"]["data"])
        nv = _smooth_on_grid(to, nv, ti, filter_hz)
        nrm[key] = nv / np.linalg.norm(nv, axis=1, keepdims=True)
        td = np.sort(tt)
        k = np.clip(np.searchsorted(td, ti), 1, len(td) - 1)
        obs[key] = np.minimum(np.abs(ti - td[k - 1]), np.abs(td[k] - ti)) <= TOL_MS

    hw = float(mcd["measures"].get("hip_width", 0.25))
    near = "l" if direction == "L" else "r"
    far = "r" if near == "l" else "l"
    gt = np.zeros((n, 6, 3))
    if flat:
        side = {"r": (+1.0 if direction == "L" else -1.0) * hw / 2, "l": -(+1.0 if direction == "L" else -1.0) * hw / 2}
        hip = pos["hip"].copy()
        for s in ("r", "l"):
            gt[:, JOINTS.index(f"hip_{s}")] = np.c_[hip[:, 0], np.full(n, side[s]), hip[:, 2]]
            for seg in ("knee", "ankle"):
                p = pos[f"{seg}_{s}"]
                gt[:, JOINTS.index(f"{seg}_{s}")] = np.c_[p[:, 0], np.full(n, side[s]), p[:, 2]]
        return {"gt": gt, "observed": np.ones((n, 6), bool), "valid_time_mask": vmask, "hip_sep": hw,
                "direction": direction, "hip_width": hw}

    for s in ("r", "l"):
        gt[:, JOINTS.index(f"knee_{s}")] = pos[f"knee_{s}"] - nrm[f"knee_{s}"] * d_knee
        gt[:, JOINTS.index(f"ankle_{s}")] = pos[f"ankle_{s}"] - nrm[f"ankle_{s}"] * d_ankle
    lat = -nrm["hip"]  # pelvis lateral axis, pointing away from the camera
    if hip_sep is None:
        kb = obs[f"knee_{near}"] & obs[f"knee_{far}"]
        dy = gt[:, JOINTS.index(f"knee_{far}"), 1] - gt[:, JOINTS.index(f"knee_{near}"), 1]
        hip_sep = float(np.median(dy[kb])) if kb.sum() > 10 else 0.166
    if d_hip is None:
        # bilateral symmetry: on average the pelvis midline lies on the knee midline
        kb = obs[f"knee_{near}"] & obs[f"knee_{far}"] & obs["hip"]
        if kb.sum() > 10:
            kmid = (gt[kb, JOINTS.index(f"knee_{near}"), 1] + gt[kb, JOINTS.index(f"knee_{far}"), 1]) / 2.0
            num = pos["hip"][kb, 1] + lat[kb, 1] * hip_sep / 2.0 - kmid
            d_hip = float(num.mean() / nrm["hip"][kb, 1].mean())
        else:
            d_hip = max(0.0, (hw - hip_sep) / 2.0)
    hip_near = pos["hip"] - nrm["hip"] * d_hip
    on = obs["hip"] & obs[f"knee_{near}"]
    femur_near = np.linalg.norm(gt[on, JOINTS.index(f"knee_{near}")] - hip_near[on], axis=1).mean()
    gt[:, JOINTS.index(f"hip_{near}")] = hip_near
    gt[:, JOINTS.index(f"hip_{far}")] = hip_near + lat * hip_sep

    observed = np.zeros((n, 6), bool)
    observed[:, JOINTS.index(f"hip_{near}")] = obs["hip"]
    observed[:, JOINTS.index(f"hip_{far}")] = obs["hip"]
    for s in ("r", "l"):
        observed[:, JOINTS.index(f"knee_{s}")] = obs[f"knee_{s}"]
        observed[:, JOINTS.index(f"ankle_{s}")] = obs[f"ankle_{s}"]
    return {"gt": gt, "observed": observed, "valid_time_mask": vmask, "hip_sep": hip_sep,
            "direction": direction, "hip_width": hw, "femur_near": float(femur_near), "near": near, "d_hip": d_hip}


def _self_check():
    import json
    from revision.common import OUT, test_files
    import evaluate_full_neural_vs_analytical as ev
    import models.nn_static_pivot as nsp

    rows = []
    for subset in ("train_subjects", "test_subjects"):
        for subj, mcd_path, aruco_path in test_files(subset=subset):
            r = build_gt3d(mcd_path, aruco_path)
            f = build_gt3d(mcd_path, aruco_path, flat=True)
            row = {"id": f"S{subj}_{mcd_path.split('/')[-1]}", "subset": subset, "hip_sep": r["hip_sep"],
                   "hip_width": r["hip_width"], "d_hip": r["d_hip"]}
            if subset == "test_subjects":
                cap = nsp.prepare_static_capture(mcd_path, aruco_path)
                ref = ev.get_ground_truth_global_trajectory(mcd_path, aruco_path, cap).reshape(-1, 6, 3)
                row["flat_vs_manuscript_max_mm"] = float(np.abs(ref - f["gt"]).max() * 1000)
            g, o = r["gt"], r["observed"]
            for s in ("r", "l"):
                side = "near" if s == r["near"] else "far"
                for name, a, b in (("femur", f"hip_{s}", f"knee_{s}"), ("tibia", f"knee_{s}", f"ankle_{s}")):
                    ia, ib = JOINTS.index(a), JOINTS.index(b)
                    m = o[:, ia] & o[:, ib]
                    if m.sum() > 10:
                        L = np.linalg.norm(g[m, ia] - g[m, ib], axis=1)
                        row[f"{name}_{side}_mean"] = float(L.mean())
                        row[f"{name}_{side}_sd"] = float(L.std())
            pel = g[:, :2].mean(1)
            row["pelvis_lateral_sd_cm"] = float(pel[:, 1].std() * 100)
            row["pelvis_lateral_range_cm"] = float(np.ptp(pel[:, 1]) * 100)
            rows.append(row)
    (OUT / "gt3d_check.json").write_text(json.dumps(rows, indent=1))
    keys = [k for k in rows[0] if k not in ("id", "subset")]
    for k in sorted({k for r in rows for k in r} - {"id", "subset"}):
        v = np.array([r[k] for r in rows if k in r], float)
        print(f"{k:32s} {v.mean():8.4f} ± {v.std():.4f}  [{v.min():.4f}, {v.max():.4f}]  n={len(v)}")


if __name__ == "__main__":
    _self_check()
