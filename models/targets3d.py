"""
Shared full-3D training targets and augmentation for the networks (revision, 3D switch).

GT_MODE (env GAIT_GT_MODE, alias TCN_GT_MODE; default "3d") selects the reference:
  * "3d": joint centres from the ArUco marker poses (revision/gt3d.py);
  * "sagittal": the reference of the first submission (both hips at the single hip
    marker's X/Z, every joint on a fixed lateral plane at +-hip_width/2), kept to
    reproduce the original results (manuscript appendix).

ROT_AUG_DEG (env GAIT_ROT_AUG_DEG, alias TCN_ROT_AUG_DEG; default 0): simulated
sensor misplacement during training (random-axis rotation per window and sensor).

LEG_SCALE (env GAIT_LEG_SCALE; default 1 in 3D mode, 0 in sagittal mode): leg-length-
normalised pose targets. The pose head of TCN Lite, TTL Lite and the Transformer then
predicts the pelvis-relative pose in units of the subject's leg length (femur + tibia,
from the anthropometric inputs), and the output is multiplied back to metres
(pose = head(x) * L / L_REF). Without it, the networks trained on 20 subjects ignore the
leg-length input and predict the same leg for everyone. The flag is stored in each
checkpoint as the buffer `leg_scale`; checkpoints without it load with the scaling off.
"""
import os

import numpy as np
from scipy.spatial.transform import Rotation


def _env(name, alias, default):
    v = os.environ.get(name)
    if v is None or v == "":
        v = os.environ.get(alias)
    return default if v is None or v == "" else v


GT_MODE = _env("GAIT_GT_MODE", "TCN_GT_MODE", "3d")
if GT_MODE not in ("3d", "sagittal"):
    raise ValueError(f"GAIT_GT_MODE must be '3d' or 'sagittal', got {GT_MODE!r}")
ROT_AUG_DEG = float(_env("GAIT_ROT_AUG_DEG", "TCN_ROT_AUG_DEG", "0"))
# Hip-joint-centre separation of the analytical pipeline = K_HIP * tape hip width (median
# s / hip_width over the 80 training trials of the 3D reference, revision/gt3d.py).
K_HIP = 0.546
N_IMU = 4
LEG_SCALE = float(_env("GAIT_LEG_SCALE", "GAIT_LEG_SCALE", "1" if GT_MODE == "3d" else "0"))
L_REF = 0.8  # m, fixed reference leg length (keeps the head output near its usual scale)
BONE_NORM = 0.45  # anthropometric inputs are femur / BONE_NORM, tibia / BONE_NORM (columns -4, -3 of x)


def segment_lengths(j3):
    """Mean femur and tibia lengths (both legs) of a (n, 6, 3) joint array
    ordered hip_r, hip_l, knee_r, knee_l, ankle_r, ankle_l."""
    fl = float(np.mean([np.linalg.norm(j3[:, 2 + s] - j3[:, s], axis=1).mean() for s in (0, 1)]))
    tl = float(np.mean([np.linalg.norm(j3[:, 4 + s] - j3[:, 2 + s], axis=1).mean() for s in (0, 1)]))
    return fl, tl


def lengths3d(mcd_path, aruco_path):
    """Femur and tibia lengths from the 3D reference: the anthropometric inputs of the
    3D-trained networks, in training and in evaluation."""
    from revision.gt3d import build_gt3d

    return segment_lengths(build_gt3d(mcd_path, aruco_path)["gt"])


def apply_gt3d(mcd_path, aruco_path, valid_time_mask):
    """Full-3D pose targets on the frames of valid_time_mask (length N).

    Returns dict(gt_relative (N,18) pelvis-relative joints, gt_hip (N,3) pelvis centre,
    gt_hip_disp (N,3) per-frame pelvis displacement incl. lateral, femur_length,
    tibia_length, joints (n_valid,6,3))."""
    from revision.gt3d import build_gt3d

    g3 = build_gt3d(mcd_path, aruco_path)
    if not np.array_equal(g3["valid_time_mask"], valid_time_mask):
        raise ValueError("3D reference does not cover the same frames")
    j3 = g3["gt"]
    n_all = len(valid_time_mask)
    pel3 = j3[:, :2].mean(axis=1)
    gt_relative = np.zeros((n_all, 18))
    gt_relative[valid_time_mask] = (j3 - pel3[:, None, :]).reshape(len(pel3), -1)
    gt_hip = np.zeros((n_all, 3))
    gt_hip[valid_time_mask] = pel3
    gt_hip_disp = np.zeros((n_all, 3))
    vi = np.where(valid_time_mask)[0]
    if len(vi) > 1:
        gt_hip_disp[vi[1:]] = np.diff(pel3, axis=0)
    fl, tl = segment_lengths(j3)
    return {"gt_relative": gt_relative, "gt_hip": gt_hip, "gt_hip_disp": gt_hip_disp,
            "femur_length": fl, "tibia_length": tl, "joints": j3}


def rotate_sensors(sensor, max_deg=None, n_imu=N_IMU):
    """In place: rotate the accelerometer and gyroscope triplets of each IMU (6 columns
    per IMU, acc then gyro) about a random axis by an angle ~U(0, max_deg)."""
    max_deg = ROT_AUG_DEG if max_deg is None else max_deg
    if max_deg <= 0:
        return sensor
    for i in range(n_imu):
        axis = np.random.normal(size=3)
        axis /= np.linalg.norm(axis)
        m = Rotation.from_rotvec(np.deg2rad(np.random.uniform(0, max_deg)) * axis).as_matrix().astype(np.float32)
        sensor[:, i * 6:i * 6 + 3] = sensor[:, i * 6:i * 6 + 3] @ m.T
        sensor[:, i * 6 + 3:i * 6 + 6] = sensor[:, i * 6 + 3:i * 6 + 6] @ m.T
    return sensor


def add_leg_scale(module, on=None):
    """Register the leg_scale buffer on a pose network (call in __init__). Checkpoints
    saved without it load with the scaling off."""
    import torch

    module.register_buffer("leg_scale", torch.tensor(float(LEG_SCALE if on is None else on)))

    def _pre_hook(state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + "leg_scale", torch.tensor(0.0))

    module._register_load_state_dict_pre_hook(_pre_hook)


def apply_leg_scale(module, x, pred_pose):
    """pred_pose [b, t, 18] in leg-length units -> metres, with L from the inputs x [b, t, 28]."""
    leg = (x[..., -4] + x[..., -3]).float() * BONE_NORM
    factor = 1.0 + module.leg_scale * (leg / L_REF - 1.0)
    return pred_pose * factor.unsqueeze(-1).to(pred_pose.dtype)


def arch_overrides():
    """Architecture overrides for the architecture search (env GAIT_ARCH: a JSON object of
    constructor keyword arguments, e.g. '{"tcn_channels": [16, 32, 64]}'). Empty when unset,
    so the module defaults (the architectures of the paper) are used. The values are stored
    in each checkpoint's config["arch"] and read back by revision/common.load_*."""
    import json
    s = os.environ.get("GAIT_ARCH", "").strip()
    if s:
        return json.loads(s)
    # GAIT_ARCH_ID=<family>:<id> looks the candidate up in revision/arch_grid.py (used by the
    # training queue, whose env passing does not survive JSON with spaces or brackets)
    aid = os.environ.get("GAIT_ARCH_ID", "").strip()
    if aid:
        from revision.arch_grid import arch_of

        return arch_of(aid)
    return {}


def config_tags(applies_aug=True):
    """Recorded in every checkpoint's config (rot_aug_deg is 0 for the networks that do
    not apply the rotation augmentation: static network, pivot classifier)."""
    return {"gt_mode": GT_MODE, "rot_aug_deg": ROT_AUG_DEG if applies_aug else 0.0,
            "leg_scale": LEG_SCALE if applies_aug else 0.0}
