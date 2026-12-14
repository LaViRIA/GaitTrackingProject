"""
Neural network: Multi-task Transformer (BiLSTM + Transformer)
==========================================================
Architecture:
  - Initial 1D convolutional extractor.
  - BiLSTM (Bidirectional Long Short-Term Memory) layer for short/medium-range dependencies.
  - Transformer encoder with multi-head self-attention and positional encoding.
  - Multi-task regression head (relative 3D pose + hip displacement).
  - Composite deep loss function (deep_multitask_loss).

Purpose:
  - Complete 3D kinematic gait reconstruction, modelling spatial and temporal attention
    across all the time steps of the sequence.

Output directory: nn-results/transformer_multitask/
Checkpoints: nn-results/transformer_multitask/checkpoints/best_multitask_model_trans.pt

Usage:
    python -m models.nn_transformer_multitask                         # Training + full evaluation
    python -m models.nn_transformer_multitask --eval-only             # Evaluation only, with the saved model
    python -m models.nn_transformer_multitask --epochs 500 --lr 1e-4  # Custom hyperparameters

Author: GaitTracking Project
"""

import os
import sys
import time
import json
import glob
import random
import argparse
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.stats import pearsonr

import torch
from models.targets3d import GT_MODE, ROT_AUG_DEG, apply_gt3d, rotate_sensors, config_tags, add_leg_scale, apply_leg_scale, arch_overrides
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

# Import the existing data-loading utilities
from process_all import (
    read_mcd_file,
    read_aruco_file,
    adjust_aruco_data,
    measures_calculation,
    process_files,
    low_pass_filter,
    split_char,
)

# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

DATASET_PATH = Path("DataSet")  # default: DataSet/ in the repository root (override with --dataset)
DATA_SPLIT_PATH = (
    Path(__file__).resolve().parent / "data_split.json"
    if (Path(__file__).resolve().parent / "data_split.json").exists()
    else Path("data_split.json")
)
RESULTS_DIR = Path("nn-results/transformer_multitask")
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
CHECKPOINT_NAME = "best_multitask_model_trans.pt"
CHECKPOINT_PATH = CHECKPOINT_DIR / CHECKPOINT_NAME
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Data ──────────────────────────────────────────────────────────────
WINDOW_SIZE = 150  # default CLI window length (1.5s at 100Hz; paper uses 25 via --window-size)
WINDOW_STRIDE = 25  # default CLI stride (paper uses 3 via --window-stride)
CUTOFF_FREQ = 7  # Hz, low-pass filter of the MCD
FILTER_ORDER = 6  # Butterworth filter order

# ── Model ─────────────────────────────────────────────────────────────
CNN_CHANNELS = [4, 8, 16]
LSTM_HIDDEN = 12
LSTM_LAYERS = 3
N_ATTENTION_HEADS = 12
N_ATTENTION_LAYERS = 3
DROPOUT = 0.20

# ── Training ─────────────────────────────────────────────────────────
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-5
EPOCHS = 300
PATIENCE = 60  # Early stopping
GRAD_CLIP = 1.0

# ── Loss weights ─────────────────────────────────────────────────────
BONE_LOSS_WEIGHT = 0.1
SMOOTH_LOSS_WEIGHT = 0.01
HEIGHT_LOSS_WEIGHT = 0.02
GLOBAL_JOINT_LOSS_WEIGHT = (
    0.0  # Disabled: redundant with mse_pose + mse_traj (avoids cross noise)
)
DISP_LOSS_WEIGHT = (
    0.5  # Recalibrated with the dm scale (x10) to balance pose/disp gradients
)
TRAJ_LOSS_WEIGHT = 0.3  # Trajectory integrated within the window (odometry)
SPEED_LOSS_WEIGHT = 0.1  # Instantaneous scalar speed (cadence)
BIAS_LOSS_WEIGHT = 0.5  # Zero-mean bias loss (anti cumulative drift)
DISP_SCALE_FACTOR = (
    10.0  # x10 factor (decimetres) to balance squared magnitudes against the pose
)

# ── Joints ──────────────────────────────────────────────────────────
JOINT_NAMES = ["hip_r", "hip_l", "knee_r", "knee_l", "ankle_r", "ankle_l"]
N_JOINTS = 6
N_COORDS = 3
OUTPUT_DIM = N_JOINTS * N_COORDS  # 18

# ── Sensors: 4 IMUs × (3 accel + 3 gyro) ───────────────────────────
IMU_NAMES = ["RF", "LF", "RT", "LT"]
SENSOR_CHANNELS = len(IMU_NAMES) * 6  # 24

# ── Anthropometric features: femur_length, tibia_length, hip_width, direction ─
ANTHROPOMETRIC_DIM = 4

INPUT_DIM = SENSOR_CHANNELS + ANTHROPOMETRIC_DIM  # 28

W = 72  # Width of the text boxes


# ═══════════════════════════════════════════════════════════════════════
#  DATA LOADING AND PREPARATION
# ═══════════════════════════════════════════════════════════════════════


def discover_captures(dataset_path: Path) -> list[tuple[str, str, str]]:
    """
    Find every MCD/ArUco pair in the dataset.

    Returns:
        List of (mcd_path, aruco_path, subject_id).
    """
    subjects = sorted(glob.glob("*", root_dir=str(dataset_path)))
    # Keep numeric subjects, exclude subject 0 (calibration)
    subjects = sorted([s for s in subjects if s.isdigit() and s != "0"], key=int)

    captures = []
    for s in subjects:
        for i in range(4):
            mcd_file = dataset_path / s / f"mcd-{i}.csv"
            aruco_file = dataset_path / s / f"arUcos-{i}.csv"
            if mcd_file.exists() and aruco_file.exists():
                captures.append((str(mcd_file), str(aruco_file), s))

    return captures


def prepare_capture(
    mcd_path: str, aruco_path: str, crop: bool = True, window_size: int = WINDOW_SIZE
) -> dict | None:
    """
    Process an MCD/ArUco file pair and return aligned sensor data
    and ground-truth positions.

    Args:
        mcd_path: Path to the sensor file
        aruco_path: Path to the ground-truth file
        crop: If True (default), crop the data to the period with valid ArUco.
              If False, return all the sensor data and set gt_mask to flag validity.

    Returns:
        dict with:
            - 'sensor_data': np.ndarray [N, 24] (filtered IMU channels)
            - 'timestamps': np.ndarray [N] (ms)
            - 'gt_relative': np.ndarray [N, 18] (6 joints × 3, relative to the hip)
            - 'gt_hip': np.ndarray [N, 3] (absolute ArUco hip position)
            - 'gt_mask': np.ndarray [N] (bool, True where the GT is valid)
            - 'femur_length': float
            - 'tibia_length': float
            - 'direction': str ('L' or 'R')
        None if there is an error or insufficient data.
    """
    try:
        # Load the MCD data (already filtered and in the correct units)
        mcd_data = read_mcd_file(
            mcd_path, cutoff_freq=CUTOFF_FREQ, filter_order=FILTER_ORDER
        )

        # Load the ArUco data
        aruco_data = read_aruco_file(aruco_path)
        direction = mcd_data["measures"]["direction"]

        # Shift ArUco to the origin (subtract the initial ankle position)
        aruco_data = adjust_aruco_data(aruco_data, direction)

        # Map the ArUco keys to the pipeline format
        aruco_processed = {
            "hip": aruco_data["hip_position"],
            "knee_r": aruco_data["R_knee_position"],
            "knee_l": aruco_data["L_knee_position"],
            "ankle_r": aruco_data["R_ankle_position"],
            "ankle_l": aruco_data["L_ankle_position"],
        }

        # Noise filtering of the depth (Y axis)
        t_aruco = aruco_processed["hip"]["time"]
        if len(t_aruco) > 1:
            # Compute the mean sampling frequency (fs) in Hz
            fs_aruco = 1000.0 / max(np.mean(np.diff(t_aruco)), 1.0)
            for key in aruco_processed:
                y_data = aruco_processed[key]["data"][:, 1]
                # Low-pass filter to smooth the noisy depth
                try:
                    y_filtered = low_pass_filter(
                        y_data, cutoff_freq=2.0, fs=fs_aruco, order=3
                    )
                    aruco_processed[key]["data"][:, 1] = y_filtered
                except Exception:
                    pass  # In case there are too few samples for the filter

        # (The femur and tibia bone lengths are computed from the real 3D distances between markers)

        # ── Stack the sensor channels: [N, 24] ───────────────────────
        mcd_time = mcd_data["time"]
        N = len(mcd_time)

        sensor_data = np.zeros((N, SENSOR_CHANNELS), dtype=np.float64)
        for idx, imu in enumerate(IMU_NAMES):
            sensor_data[:, idx * 6 : idx * 6 + 3] = mcd_data[f"acceleration_{imu}"]
            sensor_data[:, idx * 6 + 3 : idx * 6 + 6] = mcd_data[f"gyro_{imu}"]

        # ── Interpolate the ArUco positions to the MCD timestamps ────
        # Find the valid time range where ALL ArUco joints
        # (hip centre, knees and ankles) have data available
        aruco_raw_keys = ["hip", "knee_r", "knee_l", "ankle_r", "ankle_l"]
        t_min_all = -np.inf
        t_max_all = np.inf

        for key in aruco_raw_keys:
            aruco_t = aruco_processed[key]["time"].astype(float)
            t_min_all = max(t_min_all, aruco_t.min())
            t_max_all = min(t_max_all, aruco_t.max())

        valid_time_mask = (mcd_time >= t_min_all) & (mcd_time <= t_max_all)
        n_valid = int(np.sum(valid_time_mask))

        if n_valid < window_size:
            return None

        valid_mcd_time = mcd_time[valid_time_mask]

        # Interpolate the ArUco hip centre
        hip_t = aruco_processed["hip"]["time"].astype(float)
        hip_pos = aruco_processed["hip"]["data"]
        hip_interp = [interp1d(hip_t, hip_pos[:, i], kind="linear") for i in range(3)]
        hip_at_mcd = np.column_stack([hip_interp[i](valid_mcd_time) for i in range(3)])

        # Interpolate knees and ankles to the MCD timestamps
        joints_at_mcd = {}
        for key in ["knee_r", "knee_l", "ankle_r", "ankle_l"]:
            aruco_t = aruco_processed[key]["time"].astype(float)
            aruco_pos = aruco_processed[key]["data"]

            joint_interp = [
                interp1d(aruco_t, aruco_pos[:, i], kind="linear") for i in range(3)
            ]
            joints_at_mcd[key] = np.column_stack(
                [joint_interp[i](valid_mcd_time) for i in range(3)]
            )

        # ── Depth in straight walking: hip centre Y=0 and sagittal planes ±1/2 hip_width ──
        # Get the anthropometric hip width from the MCD measurements
        raw_hw = float(mcd_data["measures"].get("hip_width", 0.25))
        hip_width = raw_hw if raw_hw > 0.05 else 0.25
        half_hw = hip_width / 2.0

        # Sign of Y according to the walking direction ('L' -> hip_r at +Y, 'R' -> hip_r at -Y)
        side_sign = +1.0 if direction == "L" else -1.0
        half_hw_r = +half_hw * side_sign
        half_hw_l = -half_hw * side_sign

        # Fix the pelvic centre at Y = 0.0 (walking in the sagittal plane)
        hip_at_mcd[:, 1] = 0.0

        # ── Build the relative GT with 6 joints ──────────────────────
        # Order: hip_r, hip_l, knee_r, knee_l, ankle_r, ankle_l
        gt_relative = np.zeros((N, N_JOINTS * N_COORDS))

        knee_r_at_mcd = joints_at_mcd["knee_r"]
        knee_l_at_mcd = joints_at_mcd["knee_l"]
        ankle_r_at_mcd = joints_at_mcd["ankle_r"]
        ankle_l_at_mcd = joints_at_mcd["ankle_l"]

        # Positions relative to the hip centre [0, 0, 0]
        hip_r_rel = np.column_stack(
            [np.zeros(n_valid), np.full(n_valid, half_hw_r), np.zeros(n_valid)]
        )
        hip_l_rel = np.column_stack(
            [np.zeros(n_valid), np.full(n_valid, half_hw_l), np.zeros(n_valid)]
        )

        knee_r_rel = np.column_stack(
            [
                knee_r_at_mcd[:, 0] - hip_at_mcd[:, 0],
                np.full(n_valid, half_hw_r),
                knee_r_at_mcd[:, 2] - hip_at_mcd[:, 2],
            ]
        )
        knee_l_rel = np.column_stack(
            [
                knee_l_at_mcd[:, 0] - hip_at_mcd[:, 0],
                np.full(n_valid, half_hw_l),
                knee_l_at_mcd[:, 2] - hip_at_mcd[:, 2],
            ]
        )

        ankle_r_rel = np.column_stack(
            [
                ankle_r_at_mcd[:, 0] - hip_at_mcd[:, 0],
                np.full(n_valid, half_hw_r),
                ankle_r_at_mcd[:, 2] - hip_at_mcd[:, 2],
            ]
        )
        ankle_l_rel = np.column_stack(
            [
                ankle_l_at_mcd[:, 0] - hip_at_mcd[:, 0],
                np.full(n_valid, half_hw_l),
                ankle_l_at_mcd[:, 2] - hip_at_mcd[:, 2],
            ]
        )

        all_rel_joints = [
            hip_r_rel,
            hip_l_rel,
            knee_r_rel,
            knee_l_rel,
            ankle_r_rel,
            ankle_l_rel,
        ]

        for j_idx, rel_pos in enumerate(all_rel_joints):
            gt_relative[valid_time_mask, j_idx * 3 : (j_idx + 1) * 3] = rel_pos

        # ── Estimate bone lengths (femur and tibia) directly from the 3D distances between markers ──
        femur_r_dists = np.linalg.norm(knee_r_rel - hip_r_rel, axis=1)
        femur_l_dists = np.linalg.norm(knee_l_rel - hip_l_rel, axis=1)
        tibia_r_dists = np.linalg.norm(ankle_r_rel - knee_r_rel, axis=1)
        tibia_l_dists = np.linalg.norm(ankle_l_rel - knee_l_rel, axis=1)

        femur_length = float(np.mean(np.concatenate([femur_r_dists, femur_l_dists])))
        tibia_length = float(np.mean(np.concatenate([tibia_r_dists, tibia_l_dists])))

        # Store the absolute hip position (pelvic centre Y=0)
        gt_hip = np.zeros((N, 3))
        gt_hip[valid_time_mask] = hip_at_mcd

        # Per-frame hip displacement (discrete velocity)
        gt_hip_disp = np.zeros((N, 3))
        hip_disp_valid = np.diff(hip_at_mcd, axis=0)
        hip_disp_valid[:, 1] = 0.0  # No lateral Y displacement for straight walking
        valid_indices = np.where(valid_time_mask)[0]
        if len(valid_indices) > 1:
            gt_hip_disp[valid_indices[1:]] = hip_disp_valid

        # 3D targets: joint centres from the ArUco marker poses (models/targets3d.py).
        if GT_MODE == "3d":
            _t3 = apply_gt3d(mcd_path, aruco_path, valid_time_mask)
            gt_relative, gt_hip, gt_hip_disp = _t3["gt_relative"], _t3["gt_hip"], _t3["gt_hip_disp"]
            femur_length, tibia_length = _t3["femur_length"], _t3["tibia_length"]

        # Crop to the valid region for training efficiency
        if crop:
            first_valid = int(np.argmax(valid_time_mask))
            last_valid = N - int(np.argmax(valid_time_mask[::-1])) - 1
        else:
            first_valid = 0
            last_valid = N - 1

        return {
            "sensor_data": sensor_data[first_valid : last_valid + 1],
            "timestamps": mcd_time[first_valid : last_valid + 1],
            "gt_relative": gt_relative[first_valid : last_valid + 1],
            "gt_hip": gt_hip[first_valid : last_valid + 1],
            "gt_hip_disp": gt_hip_disp[first_valid : last_valid + 1],
            "gt_mask": valid_time_mask[first_valid : last_valid + 1],
            "first_valid": first_valid,
            "last_valid": last_valid,
            "femur_length": femur_length,
            "tibia_length": tibia_length,
            "hip_width": hip_width,
            "direction": direction,
        }

    except Exception as e:
        print(f"  [ERROR] {Path(mcd_path).name}: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════
#  DATASET
# ═══════════════════════════════════════════════════════════════════════


class GaitDataset(Dataset):
    """
    PyTorch dataset with sliding windows over gait captures.

    Each sample is:
        x: Tensor [window_size, INPUT_DIM]  (sensors + anthropometry)
        y_pose: Tensor [window_size, OUTPUT_DIM] (GT relative positions)
        y_disp: Tensor [window_size, 3] (GT per-frame hip displacement)
        anthro: Tensor [4] (femur_len, tibia_len, hip_width, direction)
    """

    # Typical value to normalize bone lengths (~range [0.6, 1.2])
    BONE_NORM = 0.45

    def __init__(
        self,
        captures: list[dict],
        window_size: int = WINDOW_SIZE,
        stride: int = WINDOW_STRIDE,
        normalize: bool = True,
        stats: dict | None = None,
        augment: bool = False,
    ):
        self.window_size = window_size
        self.augment = augment
        self.windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        all_sensor_chunks: list[np.ndarray] = []

        for cap in captures:
            sensor = cap["sensor_data"]
            gt_pose = cap["gt_relative"]
            gt_disp = cap.get("gt_hip_disp", np.zeros((len(sensor), 3)))
            mask = cap["gt_mask"]

            anthropometric = np.array(
                [
                    cap["femur_length"] / self.BONE_NORM,  # Normalized ~[0.6, 1.2]
                    cap["tibia_length"] / self.BONE_NORM,  # Normalized ~[0.6, 1.2]
                    cap["hip_width"] / self.BONE_NORM,
                    1.0 if cap["direction"] == "R" else 0.0,
                ],
                dtype=np.float32,
            )

            n_samples = len(sensor)
            for start in range(0, n_samples - window_size + 1, stride):
                end = start + window_size
                if np.all(mask[start:end]):
                    self.windows.append(
                        (
                            sensor[start:end].astype(np.float32),
                            gt_pose[start:end].astype(np.float32),
                            gt_disp[start:end].astype(np.float32),
                            anthropometric,
                        )
                    )
                    all_sensor_chunks.append(sensor[start:end])

        # Normalization statistics (z-score per channel)
        if stats is not None:
            self.mean = stats["mean"]
            self.std = stats["std"]
        elif len(all_sensor_chunks) > 0:
            all_sensor_arr = np.concatenate(all_sensor_chunks, axis=0)
            self.mean = all_sensor_arr.mean(axis=0).astype(np.float32)
            self.std = all_sensor_arr.std(axis=0).astype(np.float32)
            self.std[self.std < 1e-8] = 1.0
        else:
            self.mean = np.zeros(SENSOR_CHANNELS, dtype=np.float32)
            self.std = np.ones(SENSOR_CHANNELS, dtype=np.float32)

        self.normalize = normalize

    def get_stats(self) -> dict:
        """Return the normalization statistics for val/test."""
        return {"mean": self.mean, "std": self.std}

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        sensor, gt_pose, gt_disp, anthropometric = self.windows[idx]
        sensor = sensor.copy()  # Do not modify the original
        gt_pose = gt_pose.copy()
        gt_disp = gt_disp.copy()

        # Simulated sensor misplacement (GAIT_ROT_AUG_DEG; models/targets3d.py), on the
        # filtered physical signals before normalisation (rotation commutes with the filter).
        if self.augment and ROT_AUG_DEG > 0:
            rotate_sensors(sensor, ROT_AUG_DEG)

        if self.normalize:
            sensor = (sensor - self.mean) / self.std

        # ── Data augmentation (training only) ────────────────────────
        if self.augment:
            # 1. Temporal subsampling (time warping)
            if random.random() < 0.5:
                seq_len = len(sensor)
                crop_ratio = np.random.uniform(0.85, 0.95)
                crop_len = int(seq_len * crop_ratio)
                start_idx = np.random.randint(0, seq_len - crop_len + 1)

                sensor_crop = sensor[start_idx : start_idx + crop_len]
                gt_pose_crop = gt_pose[start_idx : start_idx + crop_len]
                gt_disp_crop = gt_disp[start_idx : start_idx + crop_len]

                x_old = np.linspace(0, 1, crop_len)
                x_new = np.linspace(0, 1, seq_len)

                sensor = interp1d(x_old, sensor_crop, axis=0, kind="linear")(
                    x_new
                ).astype(np.float32)
                gt_pose = interp1d(x_old, gt_pose_crop, axis=0, kind="linear")(
                    x_new
                ).astype(np.float32)
                gt_disp = interp1d(x_old, gt_disp_crop, axis=0, kind="linear")(
                    x_new
                ).astype(np.float32)
                # Scale the displacement by the time-warp factor (stretching fewer frames slows motion)
                gt_disp = gt_disp * (crop_len / seq_len)

            # 2. Amplitude scaling
            if random.random() < 0.5:
                scale = np.random.uniform(0.9, 1.1)
                sensor = sensor * scale

            # 3. Frame dropout (packet loss)
            if random.random() < 0.5:
                drop_indices = np.random.choice(
                    len(sensor), size=int(len(sensor) * 0.02), replace=False
                )
                for idx_drop in drop_indices:
                    if idx_drop > 0:
                        sensor[idx_drop] = sensor[idx_drop - 1]

            # 4. Gaussian jitter (σ = 0.02 of the normalized signal)
            sensor = sensor + np.random.randn(*sensor.shape).astype(np.float32) * 0.02

            # 5. Channel dropout: mask 1 complete IMU (6 channels) with 5% probability
            if np.random.rand() < 0.05:
                imu_idx = np.random.randint(0, len(IMU_NAMES))
                sensor[:, imu_idx * 6 : (imu_idx + 1) * 6] = 0.0

        # Broadcast the anthropometric measurements to all timesteps
        anthro_broadcast = np.tile(anthropometric, (self.window_size, 1))
        x = np.concatenate([sensor, anthro_broadcast], axis=1)

        return (
            torch.from_numpy(x),
            torch.from_numpy(gt_pose),
            torch.from_numpy(gt_disp),
            torch.from_numpy(anthropometric),
        )


# ═══════════════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════


class Conv1DBlock(nn.Module):
    """1D convolutional block with BatchNorm, GELU and Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=kernel_size // 2,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # Residual connection if the dimensions match
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        # x: [batch, channels, seq_len]
        residual = self.residual(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)
        return x + residual


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for time sequences."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        return x + self.pe[:, : x.size(1), :]


class GaitMultiTaskNet(nn.Module):
    """
    Deep multi-task neural network for gait reconstruction (Option C).
    Combines 3D joint kinematics and pelvic inertial odometry with kinematic anchoring.

    Architecture:
      - Shared backbone: 1D CNN → BiLSTM (3 layers) → Multi-Head Self-Attention
      - Head 1 (Pose Head): 3D joint pose [batch, seq_len, 18]
      - Head 2 (Displacement Head): 3D pelvic displacement [batch, seq_len, 3]
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        output_dim: int = OUTPUT_DIM,
        cnn_channels: list[int] = None,
        lstm_hidden: int = LSTM_HIDDEN,
        lstm_layers: int = LSTM_LAYERS,
        n_heads: int = N_ATTENTION_HEADS,
        n_attn_layers: int = N_ATTENTION_LAYERS,
        dropout: float = DROPOUT,
        cnn_kernel: int = 7,
        head_hidden: int = None,
    ):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = CNN_CHANNELS
        if head_hidden is None:
            head_hidden = lstm_hidden

        # ── 1. Projection and 1D convolutional backbone ──────────────
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, cnn_channels[0]),
            nn.GELU(),
        )

        self.cnn_blocks = nn.ModuleList()
        channels = [cnn_channels[0]] + cnn_channels
        for i in range(len(cnn_channels)):
            self.cnn_blocks.append(
                Conv1DBlock(
                    channels[i], channels[i + 1], kernel_size=cnn_kernel, dropout=dropout
                )
            )

        # ── 2. BiLSTM Temporal ───────────────────────────────────────
        # lstm_layers = 0 (architecture ablation): a linear projection replaces the BiLSTM
        if lstm_layers > 0:
            self.lstm = nn.LSTM(
                cnn_channels[-1],
                lstm_hidden,
                lstm_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if lstm_layers > 1 else 0,
            )
        else:
            self.lstm = None
            self.lstm_proj = nn.Linear(cnn_channels[-1], lstm_hidden * 2)
        self.lstm_norm = nn.LayerNorm(lstm_hidden * 2)

        # ── 3. Multi-Head Self-Attention ─────────────────────────────
        self.pos_encoding = PositionalEncoding(lstm_hidden * 2)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=lstm_hidden * 2,
            nhead=n_heads,
            dim_feedforward=lstm_hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # n_attn_layers = 0 (architecture ablation): no self-attention
        self.attention = (
            nn.TransformerEncoder(encoder_layer, num_layers=n_attn_layers, enable_nested_tensor=False)
            if n_attn_layers > 0 else nn.Identity()
        )

        # ── 4. Multi-task output heads ───────────────────────────────
        # Head 1: relative pose [18]
        self.pose_head = nn.Sequential(
            nn.LayerNorm(lstm_hidden * 2),
            nn.Linear(lstm_hidden * 2, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.GELU(),
            nn.Linear(head_hidden // 2, output_dim),
        )

        # Head 2: pelvic displacement [3] — larger capacity for odometry
        self.disp_head = nn.Sequential(
            nn.LayerNorm(lstm_hidden * 2),
            nn.Linear(lstm_hidden * 2, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.GELU(),
            nn.Linear(head_hidden // 2, 3),
        )
        add_leg_scale(self)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(self, x):
        h = self.input_proj(x)
        h_cnn = h.transpose(1, 2)
        for block in self.cnn_blocks:
            h_cnn = block(h_cnn)
        h = h_cnn.transpose(1, 2)

        h_lstm = self.lstm(h)[0] if self.lstm is not None else self.lstm_proj(h)
        h_lstm = self.lstm_norm(h_lstm)
        h_pos = self.pos_encoding(h_lstm)
        features = self.attention(h_pos)

        pred_pose = self.pose_head(features)
        pred_pose = apply_leg_scale(self, x, pred_pose)
        pred_disp = self.disp_head(features)
        return pred_pose, pred_disp

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def print_model_summary(model: nn.Module):
    """Print a detailed table of the model architecture, layers and parameters."""
    print()
    print("═" * 80)
    print("  MULTI-TASK NEURAL NETWORK ARCHITECTURE (GaitMultiTaskNet)")
    print("═" * 80)
    print(f"  {'Module / Block':<32} │ {'Layer type':<24} │ {'Parameters':>15}")
    print("  " + "─" * 76)

    total_params = 0
    trainable_params = 0

    for name, child in model.named_children():
        p_count = sum(p.numel() for p in child.parameters())
        p_train = sum(p.numel() for p in child.parameters() if p.requires_grad)
        total_params += p_count
        trainable_params += p_train
        layer_type = child.__class__.__name__
        print(f"  {name:<32} │ {layer_type:<24} │ {p_count:>15,}")

    print("  " + "─" * 76)
    print(f"  {'TOTAL TRAINABLE PARAMETERS':<59} │ {trainable_params:>15,}")
    print("═" * 80)
    print()


# ═══════════════════════════════════════════════════════════════════════
#  DEDICATED LOSS FUNCTIONS AND DEEP MULTI-TASK LOSS
# ═══════════════════════════════════════════════════════════════════════


def bone_length_loss(
    predictions: torch.Tensor, anthropometric: torch.Tensor
) -> torch.Tensor:
    """Penalize deviations from the expected bone lengths."""
    pred_joints = predictions.view(
        predictions.shape[0], predictions.shape[1], N_JOINTS, N_COORDS
    )

    # Indices: hip_r=0, hip_l=1, knee_r=2, knee_l=3, ankle_r=4, ankle_l=5
    hip_r = pred_joints[:, :, 0, :]
    hip_l = pred_joints[:, :, 1, :]
    knee_r = pred_joints[:, :, 2, :]
    knee_l = pred_joints[:, :, 3, :]
    ankle_r = pred_joints[:, :, 4, :]
    ankle_l = pred_joints[:, :, 5, :]

    femur_r_len = torch.norm(knee_r - hip_r, dim=-1)
    femur_l_len = torch.norm(knee_l - hip_l, dim=-1)

    tibia_r_len = torch.norm(ankle_r - knee_r, dim=-1)
    tibia_l_len = torch.norm(ankle_l - knee_l, dim=-1)

    femur_target = (anthropometric[:, 0] * GaitDataset.BONE_NORM).unsqueeze(1)
    tibia_target = (anthropometric[:, 1] * GaitDataset.BONE_NORM).unsqueeze(1)

    loss = (
        F.mse_loss(femur_r_len, femur_target.expand_as(femur_r_len))
        + F.mse_loss(femur_l_len, femur_target.expand_as(femur_l_len))
        + F.mse_loss(tibia_r_len, tibia_target.expand_as(tibia_r_len))
        + F.mse_loss(tibia_l_len, tibia_target.expand_as(tibia_l_len))
    ) / 4.0

    return loss


def smoothness_loss(predictions: torch.Tensor) -> torch.Tensor:
    """Penalize abrupt changes (jitter) in the predictions."""
    if predictions.shape[1] < 3:
        return torch.tensor(0.0, device=predictions.device)

    velocity = predictions[:, 1:, :] - predictions[:, :-1, :]
    acceleration = velocity[:, 1:, :] - velocity[:, :-1, :]
    return torch.mean(acceleration**2)


def deep_multitask_loss(
    pred_pose: torch.Tensor,
    pred_disp: torch.Tensor,
    target_pose: torch.Tensor,
    target_disp: torch.Tensor,
    anthropometric: torch.Tensor,
    bone_weight: float = BONE_LOSS_WEIGHT,
    smooth_weight: float = SMOOTH_LOSS_WEIGHT,
    disp_weight: float = DISP_LOSS_WEIGHT,
    traj_weight: float = TRAJ_LOSS_WEIGHT,
    height_weight: float = HEIGHT_LOSS_WEIGHT,
    global_weight: float = GLOBAL_JOINT_LOSS_WEIGHT,
    speed_weight: float = SPEED_LOSS_WEIGHT,
    bias_weight: float = BIAS_LOSS_WEIGHT,
    disp_scale: float = DISP_SCALE_FACTOR,
) -> tuple[torch.Tensor, dict]:
    """
    Balanced deep multi-task 3D loss with an anti-drift penalty.
    Jointly optimizes:
      1. Relative 3D joint pose (knees and ankles)
      2. Instantaneous 3D pelvic displacement rescaled to dm (X, Y, Z)
      3. Instantaneous 3D scalar speed ||Δp|| (stride cadence)
      4. Integrated 3D trajectory (cumsum) with horizontal emphasis (X, Y)
      5. Zero mean bias within the window (long-term anti-drift)
      6. Z-height anchoring to the ground derived from the GT ankles
      7. Bone consistency and temporal smoothness
    """
    # Loss-term ablation (revision): TCN_LOSS_ZERO=bias,traj,... zeroes those weights
    # (same hook as models/nn_tcn_lite.py). Unset by default, so training is unchanged.
    _zero = {t.strip() for t in os.environ.get("TCN_LOSS_ZERO", "").split(",") if t.strip()}
    if _zero:
        disp_weight = 0.0 if "disp" in _zero else disp_weight
        speed_weight = 0.0 if "speed" in _zero else speed_weight
        traj_weight = 0.0 if "traj" in _zero else traj_weight
        bias_weight = 0.0 if "bias" in _zero else bias_weight
        height_weight = 0.0 if "height" in _zero else height_weight
        bone_weight = 0.0 if "bone" in _zero else bone_weight
        smooth_weight = 0.0 if "smooth" in _zero else smooth_weight

    # 1. 3D joint pose loss in metres [m^2]
    mse_pose = F.mse_loss(pred_pose, target_pose)

    # 2. 3D pelvic displacement loss rescaled to decimetres (x10)
    # Numerically balances the gradient signal (~10^-3) against the joint pose
    p_disp_s = pred_disp * disp_scale
    t_disp_s = target_disp * disp_scale
    mse_disp = F.mse_loss(p_disp_s, t_disp_s)

    # 3. Instantaneous 3D scalar speed (stride cadence)
    pred_speed = torch.norm(p_disp_s, dim=-1)
    target_speed = torch.norm(t_disp_s, dim=-1)
    mse_speed = F.mse_loss(pred_speed, target_speed)

    # 4. 3D trajectory integrated within the window (cumsum)
    pred_hip_cumsum = torch.cumsum(pred_disp, dim=1)
    target_hip_cumsum = torch.cumsum(target_disp, dim=1)
    mse_traj = F.mse_loss(pred_hip_cumsum * disp_scale, target_hip_cumsum * disp_scale)

    # 5. Cumulative mean bias loss (anti-drift): forces the mean error to be 0
    disp_mean_err = torch.mean(p_disp_s - t_disp_s, dim=1)  # [B, 3]
    mse_bias = torch.mean(disp_mean_err**2)

    # 6. Kinematic Z-height anchoring to the ground using the GT ankles
    target_j = target_pose.view(
        target_pose.shape[0], target_pose.shape[1], N_JOINTS, N_COORDS
    )
    # Indices: hip_r=0, hip_l=1, knee_r=2, knee_l=3, ankle_r=4, ankle_l=5
    target_ankle_r_z = target_j[:, :, 4, 2]
    target_ankle_l_z = target_j[:, :, 5, 2]

    # Kinematic hip height relative to the stance foot (from GT)
    target_h_kin = -torch.minimum(target_ankle_r_z, target_ankle_l_z)
    target_h_kin_rel = target_h_kin - target_h_kin[:, 0:1]

    pred_disp_z_cumsum = pred_hip_cumsum[:, :, 2]
    mse_height = F.mse_loss(pred_disp_z_cumsum, target_h_kin_rel)

    # 7. Optional global 3D loss (disabled by default to decouple noisy gradients)
    if global_weight > 0.0:
        pred_j = pred_pose.view(
            pred_pose.shape[0], pred_pose.shape[1], N_JOINTS, N_COORDS
        )
        pred_hip_exp = pred_hip_cumsum.unsqueeze(2)
        target_hip_exp = target_hip_cumsum.unsqueeze(2)
        mse_global = F.mse_loss(pred_j + pred_hip_exp, target_j + target_hip_exp)
    else:
        mse_global = torch.tensor(0.0, device=pred_pose.device)

    # 8. Physical constraints
    bone = bone_length_loss(pred_pose, anthropometric)
    smooth = smoothness_loss(pred_pose) + smoothness_loss(pred_disp)

    total = (
        mse_pose
        + disp_weight * mse_disp
        + speed_weight * mse_speed
        + traj_weight * mse_traj
        + bias_weight * mse_bias
        + height_weight * mse_height
        + global_weight * mse_global
        + bone_weight * bone
        + smooth_weight * smooth
    )

    return total, {
        "total": total.item(),
        "mse_pose": mse_pose.item(),
        "mse_disp": mse_disp.item(),
        "mse_speed": mse_speed.item(),
        "mse_traj": mse_traj.item(),
        "mse_bias": mse_bias.item(),
        "mse_height": mse_height.item(),
        "mse_global": mse_global.item(),
        "bone": bone.item(),
        "smooth": smooth.item(),
    }


# ═══════════════════════════════════════════════════════════════════════
#  UNIFIED MULTI-TASK TRAINING
# ═══════════════════════════════════════════════════════════════════════


def train_multitask_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    epoch: int = 0,
    total_epochs: int = 0,
) -> dict:
    """Run one multi-task training epoch."""
    model.train()
    total_loss = 0.0
    total_pose = 0.0
    total_disp = 0.0
    total_traj = 0.0
    total_height = 0.0
    total_global = 0.0
    total_bone = 0.0
    total_smooth = 0.0
    total_bias = 0.0
    n_batches = 0
    total_batches = len(loader)

    for x, y_pose, y_disp, anthro in loader:
        x = x.to(DEVICE)
        y_pose = y_pose.to(DEVICE)
        y_disp = y_disp.to(DEVICE)
        anthro = anthro.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda", enabled=(DEVICE.type == "cuda")):
            pred_pose, pred_disp = model(x)
            loss, loss_dict = deep_multitask_loss(
                pred_pose, pred_disp, y_pose, y_disp, anthro
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss_dict["total"]
        total_pose += loss_dict["mse_pose"]
        total_disp += loss_dict["mse_disp"]
        total_traj += loss_dict["mse_traj"]
        total_height += loss_dict["mse_height"]
        total_global += loss_dict["mse_global"]
        total_bone += loss_dict["bone"]
        total_smooth += loss_dict["smooth"]
        total_bias += loss_dict["mse_bias"]
        n_batches += 1

        # Compact progress bar during the epoch
        if total_epochs > 0:
            bar_len = 15
            progress = n_batches / total_batches
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(
                f"\r  Epoch {epoch:3d}/{total_epochs} │{bar}│ Batch {n_batches}/{total_batches} │ Train: {total_loss/n_batches:.4f}",
                end="",
                flush=True,
            )

    return {
        "total": total_loss / n_batches,
        "pose": total_pose / n_batches,
        "disp": total_disp / n_batches,
        "traj": total_traj / n_batches,
        "height": total_height / n_batches,
        "global": total_global / n_batches,
        "bone": total_bone / n_batches,
        "smooth": total_smooth / n_batches,
        "bias": total_bias / n_batches,
    }


@torch.no_grad()
def validate_multitask(model: nn.Module, loader: DataLoader) -> dict:
    """Run multi-task validation."""
    model.eval()
    total_loss = 0.0
    total_pose = 0.0
    total_disp = 0.0
    total_traj = 0.0
    total_height = 0.0
    total_global = 0.0
    total_bone = 0.0
    total_smooth = 0.0
    total_bias = 0.0
    n_batches = 0

    for x, y_pose, y_disp, anthro in loader:
        x = x.to(DEVICE)
        y_pose = y_pose.to(DEVICE)
        y_disp = y_disp.to(DEVICE)
        anthro = anthro.to(DEVICE)

        with autocast("cuda", enabled=(DEVICE.type == "cuda")):
            pred_pose, pred_disp = model(x)
            _, loss_dict = deep_multitask_loss(
                pred_pose, pred_disp, y_pose, y_disp, anthro
            )

        total_loss += loss_dict["total"]
        total_pose += loss_dict["mse_pose"]
        total_disp += loss_dict["mse_disp"]
        total_traj += loss_dict["mse_traj"]
        total_height += loss_dict["mse_height"]
        total_global += loss_dict["mse_global"]
        total_bone += loss_dict["bone"]
        total_smooth += loss_dict["smooth"]
        total_bias += loss_dict["mse_bias"]
        n_batches += 1

    if n_batches == 0:
        return {
            "total": float("inf"),
            "pose": 0,
            "disp": 0,
            "traj": 0,
            "height": 0,
            "global": 0,
            "bone": 0,
            "smooth": 0,
            "bias": 0,
        }

    return {
        "total": total_loss / n_batches,
        "pose": total_pose / n_batches,
        "disp": total_disp / n_batches,
        "traj": total_traj / n_batches,
        "height": total_height / n_batches,
        "global": total_global / n_batches,
        "bone": total_bone / n_batches,
        "smooth": total_smooth / n_batches,
        "bias": total_bias / n_batches,
    }


def train_multitask_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    patience: int = PATIENCE,
    checkpoint_tag: str = "",
) -> dict:
    """
    Train the multi-task network with early stopping and combined gradients.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scaler = GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    # CosineAnnealing with warm restarts: restarts the LR every T_0 epochs
    # to escape local minima
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2, eta_min=lr * 0.01
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_pose": [],
        "val_pose": [],
        "train_height": [],
        "val_height": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_state = None

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print()
    print("═" * W)
    print("  UNIFIED MULTI-TASK TRAINING (Option C)")
    print("═" * W)
    print(f"  Parameters:        {model.count_parameters():,}")
    print(f"  Train batches:     {len(train_loader)}")
    print(f"  Val batches:       {len(val_loader)}")
    print(f"  Max epochs:        {epochs}")
    print(f"  Early stopping:    {patience} epochs")
    if checkpoint_tag:
        print(f"  Checkpoint tag:    {checkpoint_tag}")
    print("═" * W)
    print()

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        tr = train_multitask_epoch(
            model, train_loader, optimizer, scaler, epoch=epoch, total_epochs=epochs
        )
        va = validate_multitask(model, val_loader)
        scheduler.step()  # CosineAnnealingWarmRestarts: step per epoch

        history["train_loss"].append(tr["total"])
        history["val_loss"].append(va["total"])
        history["train_pose"].append(tr["pose"])
        history["val_pose"].append(va["pose"])
        history["train_height"].append(tr["height"])
        history["val_height"].append(va["height"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if va["total"] < best_val_loss:
            best_val_loss = va["total"]
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            ckpt_name = (
                f"best_multitask_model_trans_{checkpoint_tag}.pt"
                if checkpoint_tag
                else CHECKPOINT_NAME
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": best_state,
                    "val_loss": best_val_loss,
                },
                CHECKPOINT_DIR / ckpt_name,
            )
        else:
            patience_counter += 1

        elapsed = time.time() - t_epoch
        current_lr = optimizer.param_groups[0]["lr"]

        if patience_counter == 0:
            print(
                f"\r  Epoch {epoch:3d}/{epochs} │ Train: {tr['total']:.4f} │ Val: {va['total']:.4f} * │ LR: {current_lr:.1e} │ {elapsed:.1f}s"
            )
        elif epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"\r  Epoch {epoch:3d}/{epochs} │ Train: {tr['total']:.4f} │ Val: {va['total']:.4f}   │ LR: {current_lr:.1e} │ {elapsed:.1f}s"
            )

        if patience_counter >= patience:
            print(
                f"\n  Multi-task early stopping at epoch {epoch} (best: {best_epoch})"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    total_time = time.time() - t_start
    print(f"\n  Multi-task training completed in {total_time / 60:.1f} min")
    print(f"  Best val loss: {best_val_loss:.6f} (epoch {best_epoch})")

    return history


# ═══════════════════════════════════════════════════════════════════════
#  FULL-SEQUENCE MULTI-TASK PREDICTION
# ═══════════════════════════════════════════════════════════════════════


@torch.no_grad()
def predict_full_sequence_multitask(
    model: nn.Module,
    sensor_data: np.ndarray,
    anthropometric: np.ndarray,
    norm_stats: dict,
    window_size: int = WINDOW_SIZE,
    stride: int = None,
    initial_hip: np.ndarray = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Predict relative positions and pelvic displacement with the multi-task network.

    Returns:
        (pred_pose [N, 18], pred_disp [N, 3], pred_hip_global [N, 3], valid_mask [N])
    """
    if stride is None:
        stride = window_size // 2

    model.eval()
    N = len(sensor_data)
    pred_pose_sum = np.zeros((N, OUTPUT_DIM), dtype=np.float64)
    pred_disp_sum = np.zeros((N, 3), dtype=np.float64)
    counts = np.zeros(N, dtype=np.float64)

    sensor_norm = (sensor_data.astype(np.float32) - norm_stats["mean"]) / norm_stats[
        "std"
    ]

    anthro_broadcast = np.tile(anthropometric.astype(np.float32), (window_size, 1))

    for start in range(0, N - window_size + 1, stride):
        end = start + window_size
        x = np.concatenate([sensor_norm[start:end], anthro_broadcast], axis=1).astype(
            np.float32
        )
        x_tensor = torch.from_numpy(x).unsqueeze(0).to(DEVICE)

        with autocast("cuda", enabled=(DEVICE.type == "cuda")):
            pred_pose_t, pred_disp_t = model(x_tensor)

        pred_pose_np = pred_pose_t.float().cpu().numpy()[0]
        pred_disp_np = pred_disp_t.float().cpu().numpy()[0]

        pred_pose_sum[start:end] += pred_pose_np
        pred_disp_sum[start:end] += pred_disp_np
        counts[start:end] += 1

    valid = counts > 0
    pred_pose_sum[valid] /= counts[valid, np.newaxis]
    pred_disp_sum[valid] /= counts[valid, np.newaxis]

    # Safety clamp: limit the per-frame displacement to a physically reasonable maximum
    # (~5 m/s @ 100Hz = 0.05 m/frame, enough for sprinting; prevents catastrophic divergence)
    MAX_DISP_PER_FRAME = 0.05
    pred_disp_sum = np.clip(pred_disp_sum, -MAX_DISP_PER_FRAME, MAX_DISP_PER_FRAME)

    # Integration of the pelvic displacement with Z-height ground-anchoring correction
    if initial_hip is not None and len(initial_hip) > 0:
        base_hip = initial_hip[0].copy()
    else:
        base_hip = np.zeros(3)

    # Continuous kinematic anchoring in Z
    pred_j_all = pred_pose_sum.reshape(-1, N_JOINTS, N_COORDS)
    # Indices: hip_r=0, hip_l=1, knee_r=2, knee_l=3, ankle_r=4, ankle_l=5
    ankles_z = np.minimum(pred_j_all[:, 4, 2], pred_j_all[:, 5, 2])
    kinematic_h_z = -ankles_z  # Hip height relative to the stance foot

    pred_hip_cumsum = np.cumsum(pred_disp_sum, axis=0) + base_hip

    # Replace the inertially integrated Z by the kinematic height anchor + origin offset
    pred_hip_global = pred_hip_cumsum.copy()
    pred_hip_global[:, 2] = base_hip[2] + (kinematic_h_z - kinematic_h_z[0])

    return pred_pose_sum, pred_disp_sum, pred_hip_global, valid


# ═══════════════════════════════════════════════════════════════════════
#  EVALUATION
# ═══════════════════════════════════════════════════════════════════════


def compute_mpjpe(
    predictions: np.ndarray, targets: np.ndarray, percentile: float = 100.0
) -> dict[str, float]:
    """
    Mean Per Joint Position Error (MPJPE) in metres.

    Args:
        predictions: [N, 18] predicted positions (relative or global)
        targets: [N, 18] GT positions
        percentile: Upper percentile to evaluate (default: 100.0 for the whole set; 95.0 to trim outliers)

    Returns:
        dict with the MPJPE per joint and the overall mean.
    """
    pred = predictions.reshape(-1, N_JOINTS, N_COORDS)
    tgt = targets.reshape(-1, N_JOINTS, N_COORDS)

    # Euclidean error per joint: [N, N_JOINTS]
    per_joint_error = np.linalg.norm(pred - tgt, axis=-1)

    result = {}
    for j, name in enumerate(JOINT_NAMES):
        err = per_joint_error[:, j]
        if percentile is not None and percentile < 100.0:
            threshold = np.percentile(err, percentile)
            err = err[err <= threshold]
        result[name] = float(np.mean(err))
    result["mean"] = float(np.mean([result[name] for name in JOINT_NAMES]))

    return result


def compute_mae_per_joint(
    predictions: np.ndarray, targets: np.ndarray, percentile: float = 100.0
) -> dict[str, float]:
    """MAE (Mean Absolute Error) per joint in metres."""
    pred = predictions.reshape(-1, N_JOINTS, N_COORDS)
    tgt = targets.reshape(-1, N_JOINTS, N_COORDS)

    result = {}
    for j, name in enumerate(JOINT_NAMES):
        abs_diff = np.abs(pred[:, j, :] - tgt[:, j, :]).flatten()
        if percentile is not None and percentile < 100.0:
            threshold = np.percentile(abs_diff, percentile)
            abs_diff = abs_diff[abs_diff <= threshold]
        mae = float(np.mean(abs_diff))
        result[name] = mae
    result["mean"] = float(np.mean([result[name] for name in JOINT_NAMES]))

    return result


def compute_rmse_per_joint(
    predictions: np.ndarray, targets: np.ndarray, percentile: float = 100.0
) -> dict[str, float]:
    """RMSE per joint in metres."""
    pred = predictions.reshape(-1, N_JOINTS, N_COORDS)
    tgt = targets.reshape(-1, N_JOINTS, N_COORDS)

    result = {}
    for j, name in enumerate(JOINT_NAMES):
        diff_sq = ((pred[:, j, :] - tgt[:, j, :]) ** 2).flatten()
        if percentile is not None and percentile < 100.0:
            threshold = np.percentile(diff_sq, percentile)
            diff_sq = diff_sq[diff_sq <= threshold]
        rmse = float(np.sqrt(np.mean(diff_sq)))
        result[name] = rmse
    result["mean"] = float(np.mean([result[name] for name in JOINT_NAMES]))

    return result


def compute_pearson_per_joint(
    predictions: np.ndarray, targets: np.ndarray
) -> dict[str, dict[str, float]]:
    """Pearson correlation per joint and axis."""
    pred = predictions.reshape(-1, N_JOINTS, N_COORDS)
    tgt = targets.reshape(-1, N_JOINTS, N_COORDS)
    axis_labels = ["X", "Y", "Z"]

    result = {}
    for j, name in enumerate(JOINT_NAMES):
        joint_corr = {}
        for ax_i, ax_name in enumerate(axis_labels):
            p = pred[:, j, ax_i]
            t = tgt[:, j, ax_i]
            if np.std(p) > 1e-10 and np.std(t) > 1e-10:
                r_val, p_val = pearsonr(p, t)
            else:
                r_val, p_val = 0.0, 1.0
            joint_corr[ax_name] = {"r": float(r_val), "p_value": float(p_val)}
        result[name] = joint_corr

    return result


def compute_bland_altman(
    predictions: np.ndarray, targets: np.ndarray
) -> dict[str, dict[str, float]]:
    """Bland-Altman analysis per axis."""
    axis_labels = ["X", "Y", "Z"]
    result = {}

    for ax_i, ax_name in enumerate(axis_labels):
        pred_ax = predictions[:, ax_i::3]  # All joints, axis ax_i
        tgt_ax = targets[:, ax_i::3]

        pred_flat = pred_ax.flatten()
        tgt_flat = tgt_ax.flatten()

        mean_vals = (pred_flat + tgt_flat) / 2.0
        diff_vals = pred_flat - tgt_flat

        bias = float(np.mean(diff_vals))
        std_diff = float(np.std(diff_vals))
        result[ax_name] = {
            "bias": bias,
            "std_diff": std_diff,
            "upper_loa": bias + 1.96 * std_diff,
            "lower_loa": bias - 1.96 * std_diff,
        }

    return result


def compute_displacement_metrics(
    all_pred_hip: np.ndarray,
    all_gt_hip: np.ndarray,
    all_pred_disp: np.ndarray,
    all_gt_disp: np.ndarray,
    epe_list: list[float],
) -> dict:
    """
    Error metrics for the autonomous pelvic displacement (ATE & EPE).

    Returns:
        dict with ATE, EPE, Pearson r per axis and speed RMSE.
    """
    hip_diff = all_pred_hip - all_gt_hip  # [N, 3]
    ate_per_frame = np.linalg.norm(hip_diff, axis=1)  # [N]

    ate_mean = float(np.mean(ate_per_frame))
    ate_std = float(np.std(ate_per_frame))
    ate_max = float(np.max(ate_per_frame))

    ate_x = float(np.mean(np.abs(hip_diff[:, 0])))
    ate_y = float(np.mean(np.abs(hip_diff[:, 1])))
    ate_z = float(np.mean(np.abs(hip_diff[:, 2])))

    epe_mean = float(np.mean(epe_list)) if len(epe_list) > 0 else 0.0
    epe_max = float(np.max(epe_list)) if len(epe_list) > 0 else 0.0

    disp_diff = all_pred_disp - all_gt_disp
    disp_rmse = float(np.sqrt(np.mean(disp_diff**2)))

    corr_dict = {}
    for i, ax in enumerate(["X", "Y", "Z"]):
        if np.std(all_pred_hip[:, i]) > 1e-6 and np.std(all_gt_hip[:, i]) > 1e-6:
            r_val, _ = pearsonr(all_pred_hip[:, i], all_gt_hip[:, i])
        else:
            r_val = 0.0
        corr_dict[ax] = float(r_val)

    return {
        "ate_mean": ate_mean,
        "ate_std": ate_std,
        "ate_max": ate_max,
        "ate_x": ate_x,
        "ate_y": ate_y,
        "ate_z": ate_z,
        "epe_mean": epe_mean,
        "epe_max": epe_max,
        "disp_rmse": disp_rmse,
        "pearson": corr_dict,
    }


def evaluate_on_captures(
    model: nn.Module,
    captures: list[dict],
    norm_stats: dict,
    label: str = "Test",
    file_paths: list[tuple[str, str]] | None = None,
    window_size: int = WINDOW_SIZE,
) -> dict:
    """
    Evaluate the multi-task network on a list of complete captures.
    If file_paths are given, also produce the full comparison
    with the analytical pipeline for every metric.

    Returns:
        dict with all the evaluation metrics (NN and analytical).
    """
    all_predictions = []
    all_targets = []
    all_hip_preds = []
    all_hip_gts = []
    all_disp_preds = []
    all_disp_gts = []
    epe_list = []

    # For the analytical pipeline
    all_ana_predictions = []
    all_ana_hip_preds = []
    all_ana_disp_preds = []
    epe_list_ana = []

    for idx, cap in enumerate(captures):
        anthropometric = np.array(
            [
                cap["femur_length"] / GaitDataset.BONE_NORM,
                cap["tibia_length"] / GaitDataset.BONE_NORM,
                cap["hip_width"] / GaitDataset.BONE_NORM,
                1.0 if cap["direction"] == "R" else 0.0,
            ],
            dtype=np.float32,
        )

        pred_pose, pred_disp, pred_hip_global, valid = predict_full_sequence_multitask(
            model,
            cap["sensor_data"],
            anthropometric,
            norm_stats,
            window_size=window_size,
            initial_hip=cap["gt_hip"],
        )

        # Use only timesteps with valid GT and prediction
        mask = cap["gt_mask"] & valid
        if np.sum(mask) < 10:
            continue

        pred_valid = pred_pose[mask]
        gt_valid = cap["gt_relative"][mask]

        hip_pred_valid = pred_hip_global[mask]
        hip_gt_valid = cap["gt_hip"][mask]

        disp_pred_valid = pred_disp[mask]
        disp_gt_valid = cap["gt_hip_disp"][mask]

        all_predictions.append(pred_valid)
        all_targets.append(gt_valid)
        all_hip_preds.append(hip_pred_valid)
        all_hip_gts.append(hip_gt_valid)
        all_disp_preds.append(disp_pred_valid)
        all_disp_gts.append(disp_gt_valid)

        final_diff = float(np.linalg.norm(hip_pred_valid[-1] - hip_gt_valid[-1]))
        epe_list.append(final_diff)

        # Analytical inference if the files are available
        if file_paths is not None and idx < len(file_paths):
            mcd_path, aruco_path = file_paths[idx]
            try:
                ana_res = process_files((mcd_path, aruco_path), use_3d=False)
                if ana_res is not None:
                    rec = ana_res[2]
                    hip_center = (rec["hip_r"] + rec["hip_l"]) / 2.0
                    first_valid = cap.get("first_valid", 0)
                    cap_len = len(cap["sensor_data"])

                    ana_rel_cap = np.zeros((cap_len, N_JOINTS * N_COORDS))
                    for j_idx, j_name in enumerate(JOINT_NAMES):
                        ana_rel_cap[:, j_idx * 3 : (j_idx + 1) * 3] = (
                            rec[j_name] - hip_center
                        )[first_valid : first_valid + cap_len]

                    ana_hip_global_cap = hip_center[first_valid : first_valid + cap_len]
                    if len(ana_hip_global_cap) > 0 and len(cap["gt_hip"]) > 0:
                        ana_offset = cap["gt_hip"][0] - ana_hip_global_cap[0]
                        ana_hip_global_cap = ana_hip_global_cap + ana_offset

                    ana_disp_cap = np.zeros((cap_len, 3))
                    ana_disp_diff = np.diff(ana_hip_global_cap, axis=0)
                    if len(ana_disp_diff) > 0:
                        ana_disp_cap[1:] = ana_disp_diff

                    all_ana_predictions.append(ana_rel_cap[mask])
                    all_ana_hip_preds.append(ana_hip_global_cap[mask])
                    all_ana_disp_preds.append(ana_disp_cap[mask])
                    epe_list_ana.append(
                        float(
                            np.linalg.norm(
                                ana_hip_global_cap[mask][-1] - hip_gt_valid[-1]
                            )
                        )
                    )
            except Exception:
                pass

    if len(all_predictions) == 0:
        print(f"  [WARN] No valid predictions for {label}")
        return {}

    # Concatenate all the NN predictions
    all_pred = np.concatenate(all_predictions, axis=0)
    all_tgt = np.concatenate(all_targets, axis=0)
    all_hip_p = np.concatenate(all_hip_preds, axis=0)
    all_hip_g = np.concatenate(all_hip_gts, axis=0)
    all_disp_p = np.concatenate(all_disp_preds, axis=0)
    all_disp_g = np.concatenate(all_disp_gts, axis=0)

    # ── Global 3D reconstruction (real-world space) ───────────────────
    all_pred_global = np.zeros_like(all_pred)
    all_tgt_global = np.zeros_like(all_tgt)
    for j in range(N_JOINTS):
        all_pred_global[:, j * 3 : (j + 1) * 3] = (
            all_pred[:, j * 3 : (j + 1) * 3] + all_hip_p
        )
        all_tgt_global[:, j * 3 : (j + 1) * 3] = (
            all_tgt[:, j * 3 : (j + 1) * 3] + all_hip_g
        )

    # NN metrics - relative pose (pelvis at [0, 0, 0])
    mpjpe = compute_mpjpe(all_pred, all_tgt, percentile=100.0)
    mpjpe_p95 = compute_mpjpe(all_pred, all_tgt, percentile=95.0)
    mae = compute_mae_per_joint(all_pred, all_tgt, percentile=100.0)
    mae_p95 = compute_mae_per_joint(all_pred, all_tgt, percentile=95.0)
    rmse = compute_rmse_per_joint(all_pred, all_tgt, percentile=100.0)
    rmse_p95 = compute_rmse_per_joint(all_pred, all_tgt, percentile=95.0)
    pearson = compute_pearson_per_joint(all_pred, all_tgt)
    bland_altman = compute_bland_altman(all_pred, all_tgt)
    displacement_metrics = compute_displacement_metrics(
        all_hip_p, all_hip_g, all_disp_p, all_disp_g, epe_list
    )

    # NN metrics - global 3D pose (camera / real-world space with odometry)
    global_mpjpe_100 = compute_mpjpe(all_pred_global, all_tgt_global, percentile=100.0)
    global_mpjpe_p95 = compute_mpjpe(all_pred_global, all_tgt_global, percentile=95.0)
    global_mae_100 = compute_mae_per_joint(
        all_pred_global, all_tgt_global, percentile=100.0
    )
    global_mae_p95 = compute_mae_per_joint(
        all_pred_global, all_tgt_global, percentile=95.0
    )
    global_rmse_100 = compute_rmse_per_joint(
        all_pred_global, all_tgt_global, percentile=100.0
    )
    global_rmse_p95 = compute_rmse_per_joint(
        all_pred_global, all_tgt_global, percentile=95.0
    )

    # Analytical metrics (if available)
    has_ana = (
        len(all_ana_predictions) == len(all_predictions)
        and len(all_ana_predictions) > 0
    )
    if has_ana:
        all_ana_pred = np.concatenate(all_ana_predictions, axis=0)
        all_ana_hip_p = np.concatenate(all_ana_hip_preds, axis=0)
        all_ana_disp_p = np.concatenate(all_ana_disp_preds, axis=0)

        all_ana_global = np.zeros_like(all_ana_pred)
        for j in range(N_JOINTS):
            all_ana_global[:, j * 3 : (j + 1) * 3] = (
                all_ana_pred[:, j * 3 : (j + 1) * 3] + all_ana_hip_p
            )

        mpjpe_ana = compute_mpjpe(all_ana_pred, all_tgt, percentile=100.0)
        mpjpe_ana_p95 = compute_mpjpe(all_ana_pred, all_tgt, percentile=95.0)
        mae_ana = compute_mae_per_joint(all_ana_pred, all_tgt, percentile=100.0)
        mae_ana_p95 = compute_mae_per_joint(all_ana_pred, all_tgt, percentile=95.0)
        rmse_ana = compute_rmse_per_joint(all_ana_pred, all_tgt, percentile=100.0)
        rmse_ana_p95 = compute_rmse_per_joint(all_ana_pred, all_tgt, percentile=95.0)
        pearson_ana = compute_pearson_per_joint(all_ana_pred, all_tgt)
        bland_altman_ana = compute_bland_altman(all_ana_pred, all_tgt)
        displacement_metrics_ana = compute_displacement_metrics(
            all_ana_hip_p, all_hip_g, all_ana_disp_p, all_disp_g, epe_list_ana
        )

        global_mpjpe_ana_100 = compute_mpjpe(
            all_ana_global, all_tgt_global, percentile=100.0
        )
        global_mpjpe_ana_p95 = compute_mpjpe(
            all_ana_global, all_tgt_global, percentile=95.0
        )
        global_mae_ana_100 = compute_mae_per_joint(
            all_ana_global, all_tgt_global, percentile=100.0
        )
        global_mae_ana_p95 = compute_mae_per_joint(
            all_ana_global, all_tgt_global, percentile=95.0
        )
        global_rmse_ana_100 = compute_rmse_per_joint(
            all_ana_global, all_tgt_global, percentile=100.0
        )
        global_rmse_ana_p95 = compute_rmse_per_joint(
            all_ana_global, all_tgt_global, percentile=95.0
        )
    else:
        mpjpe_ana = mpjpe_ana_p95 = mae_ana = mae_ana_p95 = rmse_ana = rmse_ana_p95 = (
            pearson_ana
        ) = bland_altman_ana = displacement_metrics_ana = None
        global_mpjpe_ana_100 = global_mpjpe_ana_p95 = global_mae_ana_100 = (
            global_mae_ana_p95
        ) = global_rmse_ana_100 = global_rmse_ana_p95 = None

    # Print the results
    print()
    print("═" * W)
    title_label = (
        f"  COMPARATIVE EVALUATION – {label} (NN vs analytical pipeline)"
        if has_ana
        else f"  EVALUATION – {label}"
    )
    print(title_label)
    print("═" * W)

    print(f"\n  1) MPJPE relative pose (pelvis fixed at [0, 0, 0])")
    print(f"  {'─' * 76}")
    if has_ana:
        print(
            f"     {'Joint':<14}  {'NN (100%)':>10}  {'NN (P95%)':>10}  {'Analytical(100%)':>16}  {'Analytical(P95%)':>16}  {'Winner':>9}"
        )
        print(
            f"     {'─' * 14}  {'─' * 10}  {'─' * 10}  {'─' * 16}  {'─' * 16}  {'─' * 9}"
        )
        win_m = "NN" if mpjpe_p95["mean"] < mpjpe_ana_p95["mean"] else "Analytical"
        print(
            f"     {'General':<14}  {mpjpe['mean']:>8.4f} m  {mpjpe_p95['mean']:>8.4f} m  {mpjpe_ana['mean']:>14.4f} m  {mpjpe_ana_p95['mean']:>14.4f} m  {win_m:>9}"
        )
        for name in JOINT_NAMES:
            win_j = "NN" if mpjpe_p95[name] < mpjpe_ana_p95[name] else "Analytical"
            print(
                f"     {name:<14}  {mpjpe[name]:>8.4f} m  {mpjpe_p95[name]:>8.4f} m  {mpjpe_ana[name]:>14.4f} m  {mpjpe_ana_p95[name]:>14.4f} m  {win_j:>9}"
            )
    else:
        print(
            f"     Overall MPJPE:  {mpjpe['mean']:.4f} m  (95th percentile: {mpjpe_p95['mean']:.4f} m)"
        )
        for name in JOINT_NAMES:
            print(
                f"     {name:<14}  {mpjpe[name]:.4f} m  (P95: {mpjpe_p95[name]:.4f} m)"
            )

    print(f"\n  2) MAE relative pose per joint")
    print(f"  {'─' * 76}")
    if has_ana:
        print(
            f"     {'Joint':<14}  {'NN (100%)':>10}  {'NN (P95%)':>10}  {'Analytical(100%)':>16}  {'Analytical(P95%)':>16}  {'Winner':>9}"
        )
        print(
            f"     {'─' * 14}  {'─' * 10}  {'─' * 10}  {'─' * 16}  {'─' * 16}  {'─' * 9}"
        )
        win_mae = "NN" if mae_p95["mean"] < mae_ana_p95["mean"] else "Analytical"
        print(
            f"     {'General':<14}  {mae['mean']:>8.4f} m  {mae_p95['mean']:>8.4f} m  {mae_ana['mean']:>14.4f} m  {mae_ana_p95['mean']:>14.4f} m  {win_mae:>9}"
        )
        for name in JOINT_NAMES:
            win_j = "NN" if mae_p95[name] < mae_ana_p95[name] else "Analytical"
            print(
                f"     {name:<14}  {mae[name]:>8.4f} m  {mae_p95[name]:>8.4f} m  {mae_ana[name]:>14.4f} m  {mae_ana_p95[name]:>14.4f} m  {win_j:>9}"
            )
    else:
        print(
            f"     Overall MAE:    {mae['mean']:.4f} m  (95th percentile: {mae_p95['mean']:.4f} m)"
        )
        for name in JOINT_NAMES:
            print(f"     {name:<14}  {mae[name]:.4f} m  (P95: {mae_p95[name]:.4f} m)")

    print(f"\n  3) RMSE relative pose per joint")
    print(f"  {'─' * 76}")
    if has_ana:
        print(
            f"     {'Joint':<14}  {'NN (100%)':>10}  {'NN (P95%)':>10}  {'Analytical(100%)':>16}  {'Analytical(P95%)':>16}  {'Winner':>9}"
        )
        print(
            f"     {'─' * 14}  {'─' * 10}  {'─' * 10}  {'─' * 16}  {'─' * 16}  {'─' * 9}"
        )
        win_r = "NN" if rmse_p95["mean"] < rmse_ana_p95["mean"] else "Analytical"
        print(
            f"     {'General':<14}  {rmse['mean']:>8.4f} m  {rmse_p95['mean']:>8.4f} m  {rmse_ana['mean']:>14.4f} m  {rmse_ana_p95['mean']:>14.4f} m  {win_r:>9}"
        )
        for name in JOINT_NAMES:
            win_j = "NN" if rmse_p95[name] < rmse_ana_p95[name] else "Analytical"
            print(
                f"     {name:<14}  {rmse[name]:>8.4f} m  {rmse_p95[name]:>8.4f} m  {rmse_ana[name]:>14.4f} m  {rmse_ana_p95[name]:>14.4f} m  {win_j:>9}"
            )
    else:
        print(
            f"     Overall RMSE:   {rmse['mean']:.4f} m  (95th percentile: {rmse_p95['mean']:.4f} m)"
        )
        for name in JOINT_NAMES:
            print(f"     {name:<14}  {rmse[name]:.4f} m  (P95: {rmse_p95[name]:.4f} m)")

    print(f"\n  4) Pearson correlation r (pose per axis)")
    print(f"  {'─' * 76}")
    if has_ana:
        print(
            f"     {'Joint':<14}  {'NN (r_X / r_Y / r_Z)':>26}  {'Analytical (r_X / r_Y / r_Z)':>26}"
        )
        print(f"     {'─' * 14}  {'─' * 26}  {'─' * 26}")
        for name in JOINT_NAMES:
            rx_nn, ry_nn, rz_nn = (
                pearson[name]["X"]["r"],
                pearson[name]["Y"]["r"],
                pearson[name]["Z"]["r"],
            )
            rx_an, ry_an, rz_an = (
                pearson_ana[name]["X"]["r"],
                pearson_ana[name]["Y"]["r"],
                pearson_ana[name]["Z"]["r"],
            )
            print(
                f"     {name:<14}  {rx_nn:>7.3f} / {ry_nn:>7.3f} / {rz_nn:>7.3f}  "
                f"{rx_an:>7.3f} / {ry_an:>7.3f} / {rz_an:>7.3f}"
            )
    else:
        print(f"     {'Joint':<14}  {'r_X':>8}  {'r_Y':>8}  {'r_Z':>8}")
        print(f"     {'─' * 14}  {'─' * 8}  {'─' * 8}  {'─' * 8}")
        for name in JOINT_NAMES:
            rx = pearson[name]["X"]["r"]
            ry = pearson[name]["Y"]["r"]
            rz = pearson[name]["Z"]["r"]
            print(f"     {name:<14}  {rx:>8.3f}  {ry:>8.3f}  {rz:>8.3f}")

    print(f"\n  5) Bland-Altman analysis (bias ± 95% limits of agreement)")
    print(f"  {'─' * 76}")
    if has_ana:
        print(
            f"     {'Axis':<6}  {'NN bias [LoA low, LoA high]':>34}  {'Analytical bias [LoA low, LoA high]':>36}"
        )
        print(f"     {'─' * 6}  {'─' * 34}  {'─' * 36}")
        for ax in ["X", "Y", "Z"]:
            b_nn = bland_altman[ax]
            b_an = bland_altman_ana[ax]
            str_nn = f"{b_nn['bias']:+.3f} [{b_nn['lower_loa']:+.3f}, {b_nn['upper_loa']:+.3f}]"
            str_an = f"{b_an['bias']:+.3f} [{b_an['lower_loa']:+.3f}, {b_an['upper_loa']:+.3f}]"
            print(f"     {ax:<6}  {str_nn:>34}  {str_an:>36}")
    else:
        print(f"     {'Axis':<6}  {'Bias':>10}  {'LoA low':>10}  {'LoA high':>10}")
        print(f"     {'─' * 6}  {'─' * 10}  {'─' * 10}  {'─' * 10}")
        for ax in ["X", "Y", "Z"]:
            b = bland_altman[ax]
            print(
                f"     {ax:<6}  {b['bias']:>+10.4f}  {b['lower_loa']:>+10.4f}  {b['upper_loa']:>+10.4f}"
            )

    print(
        f"\n  6) 3D pelvic displacement and odometry (accumulation with kinematic anchoring)"
    )
    print(f"  {'─' * 76}")
    if has_ana:
        d_nn = displacement_metrics
        d_an = displacement_metrics_ana
        print(f"     {'Metric':<30}  {'NN':>12}  {'Analytical':>15}  {'Winner':>12}")
        print(f"     {'─' * 30}  {'─' * 12}  {'─' * 15}  {'─' * 12}")
        w_ate = "NN" if d_nn["ate_mean"] < d_an["ate_mean"] else "Analytical"
        print(
            f"     {'Global ATE (3D hip error)':<30}  {d_nn['ate_mean']*100:>9.2f} cm  {d_an['ate_mean']*100:>12.2f} cm  {w_ate:>12}"
        )
        print(
            f"     {'ATE X axis (forward progression)':<30}  {d_nn['ate_x']*100:>9.2f} cm  {d_an['ate_x']*100:>12.2f} cm"
        )
        print(
            f"     {'ATE Y axis (lateral displ.)':<30}  {d_nn['ate_y']*100:>9.2f} cm  {d_an['ate_y']*100:>12.2f} cm"
        )
        print(
            f"     {'ATE Z axis (vertical oscillation)':<30}  {d_nn['ate_z']*100:>9.2f} cm  {d_an['ate_z']*100:>12.2f} cm"
        )
        w_epe = "NN" if d_nn["epe_mean"] < d_an["epe_mean"] else "Analytical"
        print(
            f"     {'EPE (final drift)':<30}  {d_nn['epe_mean']*100:>9.2f} cm  {d_an['epe_mean']*100:>12.2f} cm  {w_epe:>12}"
        )
        w_rx = (
            "NN" if d_nn["pearson"]["X"] > d_an["pearson"]["X"] else "Analytical"
        )
        print(
            f"     {'Correlation r (forward X)':<30}  {d_nn['pearson']['X']:>12.4f}  {d_an['pearson']['X']:>15.4f}  {w_rx:>12}"
        )
        w_rz = (
            "NN" if d_nn["pearson"]["Z"] > d_an["pearson"]["Z"] else "Analytical"
        )
        print(
            f"     {'Correlation r (oscillation Z)':<30}  {d_nn['pearson']['Z']:>12.4f}  {d_an['pearson']['Z']:>15.4f}  {w_rz:>12}"
        )
    else:
        print(
            f"     ATE (Absolute Trajectory Error): {displacement_metrics['ate_mean'] * 100:.2f} cm ± {displacement_metrics['ate_std'] * 100:.2f} cm"
        )
        print(
            f"     ATE X axis (forward progression): {displacement_metrics['ate_x'] * 100:.2f} cm"
        )
        print(
            f"     ATE Y axis (lateral displ.):      {displacement_metrics['ate_y'] * 100:.2f} cm"
        )
        print(
            f"     ATE Z axis (vertical oscillation): {displacement_metrics['ate_z'] * 100:.2f} cm"
        )
        print(
            f"     EPE (final drift at the end):     {displacement_metrics['epe_mean'] * 100:.2f} cm (Max: {displacement_metrics['epe_max'] * 100:.2f} cm)"
        )
        print(
            f"     Correlation r (forward X axis):   {displacement_metrics['pearson']['X']:.4f}"
        )
        print(
            f"     Correlation r (oscillation Z axis): {displacement_metrics['pearson']['Z']:.4f}"
        )

    # ── 7) Global 3D MPJPE (real-world space) ─────────────────────────
    print(
        f"\n  7) Global 3D MPJPE (real-world space / with accumulated displacement)"
    )
    print(f"  {'─' * 76}")
    if has_ana:
        print(
            f"     {'Joint':<14}  {'NN (100%)':>10}  {'NN (P95%)':>10}  {'Analytical(100%)':>16}  {'Analytical(P95%)':>16}  {'Winner':>9}"
        )
        print(
            f"     {'─' * 14}  {'─' * 10}  {'─' * 10}  {'─' * 16}  {'─' * 16}  {'─' * 9}"
        )
        win_gm = (
            "NN"
            if global_mpjpe_p95["mean"] < global_mpjpe_ana_p95["mean"]
            else "Analytical"
        )
        print(
            f"     {'General':<14}  {global_mpjpe_100['mean']:>8.4f} m  {global_mpjpe_p95['mean']:>8.4f} m  {global_mpjpe_ana_100['mean']:>14.4f} m  {global_mpjpe_ana_p95['mean']:>14.4f} m  {win_gm:>9}"
        )
        for name in JOINT_NAMES:
            win_gj = (
                "NN"
                if global_mpjpe_p95[name] < global_mpjpe_ana_p95[name]
                else "Analytical"
            )
            print(
                f"     {name:<14}  {global_mpjpe_100[name]:>8.4f} m  {global_mpjpe_p95[name]:>8.4f} m  {global_mpjpe_ana_100[name]:>14.4f} m  {global_mpjpe_ana_p95[name]:>14.4f} m  {win_gj:>9}"
            )
    else:
        print(
            f"     Overall global MPJPE:  {global_mpjpe_100['mean']:.4f} m  (95th percentile: {global_mpjpe_p95['mean']:.4f} m)"
        )
        for name in JOINT_NAMES:
            print(
                f"     {name:<14}  {global_mpjpe_100[name]:.4f} m  (P95: {global_mpjpe_p95[name]:.4f} m)"
            )

    # ── 8) Global 3D MAE and RMSE ─────────────────────────────────────
    print(f"\n  8) Global 3D MAE and RMSE (real-world space)")
    print(f"  {'─' * 76}")
    if has_ana:
        print(
            f"     Overall global MAE:   NN = {global_mae_100['mean']:.4f} m (P95: {global_mae_p95['mean']:.4f} m) │ "
            f"Analytical = {global_mae_ana_100['mean']:.4f} m (P95: {global_mae_ana_p95['mean']:.4f} m)"
        )
        print(
            f"     Overall global RMSE:  NN = {global_rmse_100['mean']:.4f} m (P95: {global_rmse_p95['mean']:.4f} m) │ "
            f"Analytical = {global_rmse_ana_100['mean']:.4f} m (P95: {global_rmse_ana_p95['mean']:.4f} m)"
        )
    else:
        print(
            f"     Overall global MAE:   {global_mae_100['mean']:.4f} m  (95th percentile: {global_mae_p95['mean']:.4f} m)"
        )
        print(
            f"     Overall global RMSE:  {global_rmse_100['mean']:.4f} m  (95th percentile: {global_rmse_p95['mean']:.4f} m)"
        )

    print("═" * W)

    return {
        "mpjpe": mpjpe,
        "mpjpe_p95": mpjpe_p95,
        "mae": mae,
        "mae_p95": mae_p95,
        "rmse": rmse,
        "rmse_p95": rmse_p95,
        "global_mpjpe": global_mpjpe_100,
        "global_mpjpe_p95": global_mpjpe_p95,
        "global_mae": global_mae_100,
        "global_mae_p95": global_mae_p95,
        "global_rmse": global_rmse_100,
        "global_rmse_p95": global_rmse_p95,
        "pearson": pearson,
        "bland_altman": bland_altman,
        "displacement": displacement_metrics,
        "mpjpe_ana": mpjpe_ana,
        "mpjpe_ana_p95": mpjpe_ana_p95 if has_ana else None,
        "mae_ana": mae_ana,
        "mae_ana_p95": mae_ana_p95 if has_ana else None,
        "rmse_ana": rmse_ana,
        "rmse_ana_p95": rmse_ana_p95 if has_ana else None,
        "global_mpjpe_ana": global_mpjpe_ana_100 if has_ana else None,
        "global_mpjpe_ana_p95": global_mpjpe_ana_p95 if has_ana else None,
        "global_mae_ana": global_mae_ana_100 if has_ana else None,
        "global_mae_ana_p95": global_mae_ana_p95 if has_ana else None,
        "global_rmse_ana": global_rmse_ana_100 if has_ana else None,
        "global_rmse_ana_p95": global_rmse_ana_p95 if has_ana else None,
        "pearson_ana": pearson_ana,
        "bland_altman_ana": bland_altman_ana,
        "displacement_ana": displacement_metrics_ana,
        "all_predictions": all_pred,
        "all_targets": all_tgt,
        "all_pred_global": all_pred_global,
        "all_tgt_global": all_tgt_global,
        "all_hip_preds": all_hip_preds,
        "all_hip_gts": all_hip_gts,
    }


# ═══════════════════════════════════════════════════════════════════════
#  COMPARISON WITH THE ANALYTICAL PIPELINE
# ═══════════════════════════════════════════════════════════════════════


def compare_with_analytical(
    model: nn.Module,
    test_captures: list[dict],
    test_file_paths: list[tuple[str, str]],
    norm_stats: dict,
    window_size: int = WINDOW_SIZE,
) -> dict:
    """
    Compare the multi-task network predictions with the existing analytical
    reconstruction (process_all.py), using ArUco as ground truth.

    Returns:
        dict with comparative metrics.
    """
    print()
    print("═" * W)
    print("  COMPARISON: multi-task neural network vs analytical pipeline")
    print("═" * W)

    nn_errors = []
    analytical_errors = []
    capture_labels = []

    for cap, (mcd_path, aruco_path) in zip(test_captures, test_file_paths):
        label = f"{Path(mcd_path).parent.name}/{Path(mcd_path).name}"

        # ── Multi-task NN prediction ─────────────────────────────────
        anthropometric = np.array(
            [
                cap["femur_length"] / GaitDataset.BONE_NORM,
                cap["tibia_length"] / GaitDataset.BONE_NORM,
                cap["hip_width"] / GaitDataset.BONE_NORM,
                1.0 if cap["direction"] == "R" else 0.0,
            ],
            dtype=np.float32,
        )

        nn_pred_pose, nn_pred_disp, nn_hip_global, nn_valid = (
            predict_full_sequence_multitask(
                model,
                cap["sensor_data"],
                anthropometric,
                norm_stats,
                window_size=window_size,
                initial_hip=cap["gt_hip"],
            )
        )
        nn_pred = nn_pred_pose

        # ── Analytical reconstruction ────────────────────────────────
        try:
            analytical_result = process_files((mcd_path, aruco_path), use_3d=False)
            if analytical_result is None:
                continue
        except Exception as e:
            print(f"  [SKIP] Analytical failed for {label}: {e}")
            continue

        _, _, reconstruction, aruco_processed, homogeneous_data, _, _ = (
            analytical_result
        )

        # Convert the analytical reconstruction to hip-relative positions
        hip_center = (reconstruction["hip_r"] + reconstruction["hip_l"]) / 2.0

        analytical_relative = {}
        for j_name in JOINT_NAMES:
            analytical_relative[j_name] = reconstruction[j_name] - hip_center

        # Compare at the valid timestamps
        mask = cap["gt_mask"] & nn_valid
        n_valid = int(np.sum(mask))
        if n_valid < 10:
            continue

        # Relative GT
        gt_rel = cap["gt_relative"][mask]

        # Relative NN
        nn_rel = nn_pred[mask]

        # Relative analytical (synchronized with the first_valid offset)
        first_valid = cap.get("first_valid", 0)
        cap_len = len(cap["sensor_data"])
        analytical_rel = np.zeros_like(nn_rel)

        for j_idx, j_name in enumerate(JOINT_NAMES):
            analytic_slice = analytical_relative[j_name][
                first_valid : first_valid + cap_len
            ]
            if len(analytic_slice) == cap_len:
                analytical_rel[:, j_idx * 3 : (j_idx + 1) * 3] = analytic_slice[mask]

        # MPJPE
        nn_mpjpe = compute_mpjpe(nn_rel, gt_rel)["mean"]
        analytical_mpjpe = compute_mpjpe(analytical_rel, gt_rel)["mean"]

        nn_errors.append(nn_mpjpe)
        analytical_errors.append(analytical_mpjpe)
        capture_labels.append(label)

        print(
            f"  {label:<30}  "
            f"NN: {nn_mpjpe:.4f} m  │  "
            f"Analytical: {analytical_mpjpe:.4f} m  │  "
            f"{'NN' if nn_mpjpe < analytical_mpjpe else 'Analytical'}"
        )

    if len(nn_errors) == 0:
        print("  [WARN] No captures could be compared")
        return {}

    nn_errors = np.array(nn_errors)
    analytical_errors = np.array(analytical_errors)

    print()
    print(f"  {'─' * 50}")
    print(
        f"  Mean NN MPJPE:             {np.mean(nn_errors):.4f} "
        f"± {np.std(nn_errors):.4f} m"
    )
    print(
        f"  Mean analytical MPJPE:     {np.mean(analytical_errors):.4f} "
        f"± {np.std(analytical_errors):.4f} m"
    )
    nn_wins = int(np.sum(nn_errors < analytical_errors))
    print(f"  NN wins in:                {nn_wins}/{len(nn_errors)} captures")
    improvement = (
        (np.mean(analytical_errors) - np.mean(nn_errors))
        / np.mean(analytical_errors)
        * 100
    )
    print(f"  Relative improvement:      {improvement:+.1f}%")
    print("═" * W)

    return {
        "nn_errors": nn_errors,
        "analytical_errors": analytical_errors,
        "labels": capture_labels,
        "nn_mean": float(np.mean(nn_errors)),
        "analytical_mean": float(np.mean(analytical_errors)),
        "improvement_pct": float(improvement),
    }


# ═══════════════════════════════════════════════════════════════════════
#  VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════


def plot_training_curves(history: dict, save_dir: Path):
    """Plot the training curves."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss total
    axes[0].plot(history["train_loss"], label="Train", color="#4472C4", alpha=0.8)
    axes[0].plot(history["val_loss"], label="Validation", color="#ED7D31", alpha=0.8)
    axes[0].set_title("Total loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale("log")

    # Pose Loss / MSE
    pose_tr_key = "train_pose" if "train_pose" in history else "train_mse"
    pose_va_key = "val_pose" if "val_pose" in history else "val_mse"
    if pose_tr_key in history and len(history[pose_tr_key]) > 0:
        axes[1].plot(
            history[pose_tr_key], label="Train Pose", color="#4472C4", alpha=0.8
        )
        axes[1].plot(history[pose_va_key], label="Val Pose", color="#ED7D31", alpha=0.8)
    axes[1].set_title("Joint pose MSE", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale("log")

    # Learning rate
    axes[2].plot(history["lr"], color="#70AD47")
    axes[2].set_title("Learning Rate", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].grid(True, alpha=0.3)
    axes[2].set_yscale("log")

    plt.suptitle(
        "Training curves – reconstruction neural network",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(save_dir / "training_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_dir / 'training_curves.png'}")


def plot_mpjpe_comparison(eval_metrics: dict, save_dir: Path):
    """Boxplot of the MPJPE per joint."""
    if "per_capture_mpjpe" not in eval_metrics:
        return

    per_capture = eval_metrics["per_capture_mpjpe"]

    fig, ax = plt.subplots(figsize=(10, 6))

    data_per_joint = {}
    for name in JOINT_NAMES:
        data_per_joint[name] = [cap[name] for cap in per_capture]

    positions = list(range(len(JOINT_NAMES)))
    bp = ax.boxplot(
        [data_per_joint[name] for name in JOINT_NAMES],
        positions=positions,
        patch_artist=True,
        widths=0.6,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels([n.replace("_", " ").title() for n in JOINT_NAMES])

    colors = ["#4472C4", "#ED7D31", "#A5A5A5", "#FFC000"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_title("MPJPE per joint (test set)", fontsize=14, fontweight="bold")
    ax.set_ylabel("MPJPE (m)")
    ax.grid(True, alpha=0.3, axis="y")

    # Global mean line
    global_mean = eval_metrics["mpjpe"]["mean"]
    ax.axhline(
        global_mean,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Global mean: {global_mean:.4f} m",
    )
    ax.legend()

    plt.tight_layout()
    fig.savefig(save_dir / "mpjpe_boxplot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_dir / 'mpjpe_boxplot.png'}")


def plot_trajectory_comparison(
    capture: dict,
    nn_pred: np.ndarray,
    nn_valid: np.ndarray,
    save_dir: Path,
    capture_label: str = "sample",
):
    """Plot comparative trajectories (NN vs GT) in the sagittal plane."""
    mask = capture["gt_mask"] & nn_valid
    if np.sum(mask) < 10:
        return

    gt = capture["gt_relative"][mask]
    pred = nn_pred[mask]
    time_s = (capture["timestamps"][mask] - capture["timestamps"][mask][0]) / 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Relative trajectories – {capture_label}",
        fontsize=14,
        fontweight="bold",
    )

    for j_idx, (j_name, ax) in enumerate(zip(JOINT_NAMES, axes.flatten())):
        gt_x = gt[:, j_idx * 3]
        gt_z = gt[:, j_idx * 3 + 2]
        pred_x = pred[:, j_idx * 3]
        pred_z = pred[:, j_idx * 3 + 2]

        ax.plot(time_s, gt_x, label="GT X", color="#4472C4", alpha=0.8)
        ax.plot(
            time_s, pred_x, label="NN X", color="#4472C4", linestyle="--", alpha=0.6
        )
        ax.plot(time_s, gt_z, label="GT Z", color="#ED7D31", alpha=0.8)
        ax.plot(
            time_s, pred_z, label="NN Z", color="#ED7D31", linestyle="--", alpha=0.6
        )

        ax.set_title(j_name.replace("_", " ").title(), fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Relative position (m)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(
        save_dir / f"trajectory_{capture_label}.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"  Saved: {save_dir / f'trajectory_{capture_label}.png'}")


def plot_nn_vs_analytical(comparison: dict, save_dir: Path):
    """Bar chart comparing NN vs analytical."""
    if not comparison or len(comparison.get("nn_errors", [])) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bars per capture
    n = len(comparison["nn_errors"])
    x = np.arange(n)
    width = 0.35

    axes[0].bar(
        x - width / 2,
        comparison["nn_errors"],
        width,
        label="Neural network",
        color="#4472C4",
        alpha=0.8,
    )
    axes[0].bar(
        x + width / 2,
        comparison["analytical_errors"],
        width,
        label="Analytical",
        color="#ED7D31",
        alpha=0.8,
    )
    axes[0].set_xlabel("Capture")
    axes[0].set_ylabel("MPJPE (m)")
    axes[0].set_title("MPJPE per capture", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")
    if n <= 20:
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(
            [label.split("/")[-1] for label in comparison["labels"]],
            rotation=45,
            ha="right",
            fontsize=7,
        )

    # Summary
    methods = ["Neural network", "Analytical"]
    means = [comparison["nn_mean"], comparison["analytical_mean"]]
    colors = ["#4472C4", "#ED7D31"]
    bars = axes[1].bar(methods, means, color=colors, alpha=0.8, width=0.5)
    axes[1].set_ylabel("Mean MPJPE (m)")
    axes[1].set_title("Global comparison", fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, means):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{val:.4f}",
            ha="center",
            fontweight="bold",
        )

    plt.suptitle(
        "Comparison: neural network vs analytical pipeline",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(save_dir / "nn_vs_analytical.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_dir / 'nn_vs_analytical.png'}")


def plot_bland_altman_nn(eval_metrics: dict, save_dir: Path):
    """Bland-Altman plots for the neural network."""
    if "bland_altman" not in eval_metrics:
        return

    ba = eval_metrics["bland_altman"]
    pred = eval_metrics["all_predictions"]
    tgt = eval_metrics["all_targets"]

    axis_labels = ["X", "Y", "Z"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "Bland-Altman: neural network vs ground truth",
        fontsize=14,
        fontweight="bold",
    )

    for ax_i, ax_name in enumerate(axis_labels):
        pred_ax = pred[:, ax_i::3].flatten()
        tgt_ax = tgt[:, ax_i::3].flatten()

        mean_vals = (pred_ax + tgt_ax) / 2.0
        diff_vals = pred_ax - tgt_ax
        ba_info = ba[ax_name]

        axes[ax_i].scatter(mean_vals, diff_vals, alpha=0.05, s=2, color="steelblue")
        axes[ax_i].axhline(
            ba_info["bias"],
            color="red",
            linestyle="-",
            linewidth=1.5,
            label=f"Bias: {ba_info['bias']:.4f} m",
        )
        axes[ax_i].axhline(
            ba_info["upper_loa"],
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"+1.96σ: {ba_info['upper_loa']:.4f} m",
        )
        axes[ax_i].axhline(
            ba_info["lower_loa"],
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"-1.96σ: {ba_info['lower_loa']:.4f} m",
        )
        axes[ax_i].set_xlabel(f"Mean {ax_name} (m)")
        axes[ax_i].set_ylabel(f"Difference {ax_name} (m)")
        axes[ax_i].set_title(f"Axis {ax_name}")
        axes[ax_i].legend(fontsize=7)
        axes[ax_i].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_dir / "bland_altman_nn.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_dir / 'bland_altman_nn.png'}")


def plot_error_heatmap(eval_metrics: dict, save_dir: Path):
    """Heatmap of the RMSE per joint and axis."""
    if "all_predictions" not in eval_metrics:
        return

    pred = eval_metrics["all_predictions"].reshape(-1, N_JOINTS, N_COORDS)
    tgt = eval_metrics["all_targets"].reshape(-1, N_JOINTS, N_COORDS)
    axis_labels = ["X", "Y", "Z"]

    # RMSE matrix: [n_joints, 3]
    rmse_matrix = np.zeros((N_JOINTS, N_COORDS))
    for j in range(N_JOINTS):
        for ax in range(N_COORDS):
            diff = pred[:, j, ax] - tgt[:, j, ax]
            rmse_matrix[j, ax] = np.sqrt(np.mean(diff**2))

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(rmse_matrix, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(N_COORDS))
    ax.set_xticklabels(axis_labels)
    ax.set_yticks(range(N_JOINTS))
    ax.set_yticklabels([n.replace("_", " ").title() for n in JOINT_NAMES])
    ax.set_xlabel("Axis")
    ax.set_ylabel("Joint")
    ax.set_title("RMSE per joint and axis (m)", fontweight="bold")

    for i in range(N_JOINTS):
        for j in range(N_COORDS):
            ax.text(
                j,
                i,
                f"{rmse_matrix[i, j]:.4f}",
                ha="center",
                va="center",
                color=(
                    "white" if rmse_matrix[i, j] > np.median(rmse_matrix) else "black"
                ),
                fontweight="bold",
            )

    plt.colorbar(im, ax=ax, label="RMSE (m)")
    plt.tight_layout()
    fig.savefig(save_dir / "rmse_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_dir / 'rmse_heatmap.png'}")


def create_3d_animation(
    capture: dict,
    nn_pred: np.ndarray,
    nn_valid: np.ndarray,
    save_path: Path,
    nn_hip_global: np.ndarray = None,
    title: str = "3D reconstruction: neural network vs ArUco ground truth",
    step_subsample: int = 2,
    interactive: bool = False,
):
    """
    Create and save/show a frame-by-frame comparative 3D animation
    of the lower-limb skeleton reconstructed by the neural network vs ArUco (GT).

    Args:
        capture: capture dict with gt_relative, gt_hip, gt_mask, timestamps
        nn_pred: np.ndarray [N, 18] relative positions predicted by the network
        nn_valid: np.ndarray [N] bool with prediction validity
        save_path: Output path for the animation file (.gif)
        nn_hip_global: np.ndarray [N, 3] autonomous global hip predicted by the network
        title: Plot title
        step_subsample: Frame subsampling (default: 2, 50fps if fs=100Hz)
        interactive: If True, show the interactive animation with plt.show()
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    mask = capture["gt_mask"] & nn_valid
    if np.sum(mask) < 10:
        print("  [WARN] Not enough valid samples for the 3D animation")
        return

    valid_indices = np.where(mask)[0][::step_subsample]
    n_frames = len(valid_indices)

    gt_rel = capture["gt_relative"][valid_indices]  # [n_frames, 18]
    pred_rel = nn_pred[valid_indices]  # [n_frames, 18]
    gt_hip = capture["gt_hip"][valid_indices]  # [n_frames, 3]

    pred_j = pred_rel.reshape(n_frames, N_JOINTS, N_COORDS)
    gt_j = gt_rel.reshape(n_frames, N_JOINTS, N_COORDS)

    # 6 joints: ankle_r, knee_r, hip_r, hip_l, knee_l, ankle_l
    # Indices: hip_r=0, hip_l=1, knee_r=2, knee_l=3, ankle_r=4, ankle_l=5
    nn_skeleton = np.zeros((n_frames, 6, 3))
    gt_skeleton = np.zeros((n_frames, 6, 3))

    for f in range(n_frames):
        hip_gt = gt_hip[f]
        hip_nn = (
            nn_hip_global[valid_indices[f]] if nn_hip_global is not None else hip_gt
        )

        # NN — use the predicted hip_r/hip_l directly
        nn_hip_r = pred_j[f, 0] + hip_nn
        nn_hip_l = pred_j[f, 1] + hip_nn
        nn_knee_r = pred_j[f, 2] + hip_nn
        nn_knee_l = pred_j[f, 3] + hip_nn
        nn_ankle_r = pred_j[f, 4] + hip_nn
        nn_ankle_l = pred_j[f, 5] + hip_nn

        nn_skeleton[f] = np.array(
            [nn_ankle_r, nn_knee_r, nn_hip_r, nn_hip_l, nn_knee_l, nn_ankle_l]
        )

        # GT (ArUco) — use the hip_r/hip_l estimated from the GT
        gt_hip_r = gt_j[f, 0] + hip_gt
        gt_hip_l = gt_j[f, 1] + hip_gt
        gt_knee_r = gt_j[f, 2] + hip_gt
        gt_knee_l = gt_j[f, 3] + hip_gt
        gt_ankle_r = gt_j[f, 4] + hip_gt
        gt_ankle_l = gt_j[f, 5] + hip_gt

        gt_skeleton[f] = np.array(
            [gt_ankle_r, gt_knee_r, gt_hip_r, gt_hip_l, gt_knee_l, gt_ankle_l]
        )

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    (line_nn,) = ax.plot(
        [],
        [],
        [],
        "o-",
        label="Neural network (NN)",
        color="#1F77B4",
        linewidth=3,
        markersize=6,
    )
    (line_gt,) = ax.plot(
        [],
        [],
        [],
        "o-",
        label="ArUco (Ground Truth)",
        color="#D62728",
        linewidth=3,
        markersize=6,
        alpha=0.7,
    )

    time_text = ax.text2D(
        0.05, 0.95, "", transform=ax.transAxes, fontsize=11, fontweight="bold"
    )

    ax.set_xlabel("X - Displacement (m)", labelpad=10)
    ax.set_ylabel("Y - Lateral (m)", labelpad=10)
    ax.set_zlabel("Z - Height (m)", labelpad=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=15)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)

    def init():
        line_nn.set_data_3d([], [], [])
        line_gt.set_data_3d([], [], [])
        time_text.set_text("")
        return line_nn, line_gt, time_text

    def update(frame):
        nn_pose = nn_skeleton[frame]
        gt_pose = gt_skeleton[frame]

        line_nn.set_data_3d(nn_pose[:, 0], nn_pose[:, 1], nn_pose[:, 2])
        line_gt.set_data_3d(gt_pose[:, 0], gt_pose[:, 1], gt_pose[:, 2])

        hip_x = gt_hip[frame, 0]
        ax.set_xlim(hip_x - 0.6, hip_x + 0.6)
        ax.set_ylim(-0.5, 0.5)
        ax.set_zlim(-0.1, 1.1)

        t_sec = frame * step_subsample * 0.01
        time_text.set_text(f"Frame: {frame+1}/{n_frames}  │  Time: {t_sec:.2f} s")
        return line_nn, line_gt, time_text

    anim = FuncAnimation(
        fig, update, init_func=init, frames=n_frames, interval=30, blit=False
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Rendering and saving the 3D GIF animation to {save_path}...")
    try:
        writer = PillowWriter(fps=25)
        anim.save(str(save_path), writer=writer)
        print(f"  3D animation saved successfully: {save_path}")
    except Exception as e:
        print(f"  [ERROR] Could not save the GIF file: {e}")

    if interactive:
        try:
            plt.show()
        except Exception as e:
            print(f"  [INFO] Could not open an interactive window: {e}")

    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════


def plot_displacement_analysis(eval_metrics: dict, save_dir: Path):
    """Plot the error analysis of the autonomous pelvic displacement."""
    if "displacement" not in eval_metrics or len(eval_metrics["all_hip_preds"]) == 0:
        return

    disp = eval_metrics["displacement"]
    all_hip_p = eval_metrics["all_hip_preds"]
    all_hip_g = eval_metrics["all_hip_gts"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Example: first capture of the test set
    hip_p_cap = all_hip_p[0]
    hip_g_cap = all_hip_g[0]
    time_axis = np.arange(len(hip_p_cap)) * 0.01  # 100 Hz

    # Subplot 1: X axis (forward progression)
    axes[0].plot(
        time_axis, hip_g_cap[:, 0], "k-", linewidth=2, label="ArUco Ground Truth"
    )
    axes[0].plot(
        time_axis, hip_p_cap[:, 0], "r--", linewidth=2, label="Neural network (autonomous)"
    )
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("X position (m)")
    axes[0].set_title(
        f"Forward displacement (X axis) — ATE: {disp['ate_x']*100:.2f} cm",
        fontweight="bold",
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Subplot 2: Z axis (vertical oscillation)
    axes[1].plot(
        time_axis, hip_g_cap[:, 2], "k-", linewidth=2, label="ArUco Ground Truth"
    )
    axes[1].plot(
        time_axis, hip_p_cap[:, 2], "b--", linewidth=2, label="Neural network (autonomous)"
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Z position (m)")
    axes[1].set_title(
        f"Vertical oscillation (Z axis) — ATE: {disp['ate_z']*100:.2f} cm",
        fontweight="bold",
    )
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(
        f"Pelvic displacement analysis — global ATE: {disp['ate_mean']*100:.2f} cm │ final EPE drift: {disp['epe_mean']*100:.2f} cm",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(save_dir / "displacement_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {save_dir / 'displacement_analysis.png'}")


def main():
    parser = argparse.ArgumentParser(
        description="Gait reconstruction with neural networks"
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluation only, with the saved model",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Generate a comparative 3D animation (NN vs ArUco)",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    parser.add_argument("--window-stride", type=int, default=WINDOW_STRIDE)
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DATASET_PATH),
        help="Path to the dataset",
    )
    parser.add_argument(
        "--n-val-subjects",
        type=int,
        default=3,
        help="Number of subjects in the validation set (default: 3)",
    )
    parser.add_argument(
        "--n-test-subjects",
        type=int,
        default=5,
        help="Number of subjects in the test set (default: 5)",
    )
    parser.add_argument(
        "--val-subjects",
        nargs="+",
        type=str,
        default=None,
        help="List of specific subject IDs for validation (e.g. 25 26 27)",
    )
    parser.add_argument(
        "--test-subjects",
        nargs="+",
        type=str,
        default=None,
        help="List of specific subject IDs for test (e.g. 28 29 30)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=PATIENCE,
        help=f"Training patience (default: {PATIENCE})",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to the model checkpoint",
    )
    parser.add_argument(
        "--shuffle-subjects",
        action="store_true",
        default=True,
        help="Randomly shuffle the subjects before splitting into train/val/test (default: True)",
    )
    parser.add_argument(
        "--no-shuffle-subjects",
        dest="shuffle_subjects",
        action="store_false",
        help="Disable the random subject shuffle (use numeric order by ID)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the subject shuffle and reproducibility (default: 42)",
    )
    parser.add_argument(
        "--checkpoint-tag",
        type=str,
        default="",
        help="Tag to identify the checkpoint (default: '')",
    )
    parser.add_argument(
        "--data-split",
        type=str,
        default=str(DATA_SPLIT_PATH),
        help="Path to the JSON file with the subject split (default: data_split.json)",
    )
    args = parser.parse_args()

    # Set the seeds for reproducibility
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    dataset_path = Path(args.dataset)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print()
    print("═" * W)
    print("  GAIT RECONSTRUCTION WITH NEURAL NETWORKS")
    print("═" * W)
    print(f"  Dataset:          {dataset_path}")
    print(f"  Data split:       {args.data_split}")
    print(f"  Device:           {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU:              {torch.cuda.get_device_name(0)}")
    print(f"  Window size:      {args.window_size}")
    print(f"  Window stride:    {args.window_stride}")
    print("═" * W)

    # ── 1. Discover captures ─────────────────────────────────────────
    print("\n  Discovering captures...")
    captures_info = discover_captures(dataset_path)
    print(f"  Found: {len(captures_info)} file pairs")

    if len(captures_info) == 0:
        print("  [ERROR] No files found in the dataset")
        sys.exit(1)

    # ── 2. Prepare data ──────────────────────────────────────────────
    print("\n   Loading and preparing captures...")
    subjects_data: dict[str, list[dict]] = {}
    file_paths_by_subject: dict[str, list[tuple[str, str]]] = {}

    total_captures = len(captures_info)
    success_count = 0
    failed_count = 0
    bar_len = 30

    for idx, (mcd_path, aruco_path, subject_id) in enumerate(captures_info, start=1):
        cap = prepare_capture(mcd_path, aruco_path, window_size=args.window_size)
        if cap is not None:
            if subject_id not in subjects_data:
                subjects_data[subject_id] = []
                file_paths_by_subject[subject_id] = []
            subjects_data[subject_id].append(cap)
            file_paths_by_subject[subject_id].append((mcd_path, aruco_path))
            success_count += 1
        else:
            failed_count += 1

        progress = idx / total_captures
        filled = int(bar_len * progress)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(
            f"\r  Loading captures │{bar}│ {idx}/{total_captures} ({progress*100:.1f}%) │ ok {success_count} │ failed {failed_count}",
            end="",
            flush=True,
        )

    print()  # New line at the end of the progress bar
    print(f"\n  Captures loaded successfully: {success_count}/{total_captures}")
    print(f"  Captures failed/skipped:      {failed_count}/{total_captures}")

    all_subjects = sorted(subjects_data.keys(), key=lambda x: int(x))

    if len(all_subjects) < 3:
        print("  [ERROR] At least 3 subjects are needed for train/val/test")
        sys.exit(1)

    # ── 3. Split by subject (configurable + data_split.json + shuffle) ──
    split_path = Path(args.data_split) if args.data_split else None
    if split_path and not split_path.exists():
        alt_path = Path(__file__).resolve().parent / split_path
        if alt_path.exists():
            split_path = alt_path

    loaded_from_split = False
    if (
        split_path
        and split_path.exists()
        and args.test_subjects is None
        and args.val_subjects is None
    ):
        try:
            with open(split_path, "r") as f:
                split_info = json.load(f)
            cand_train = [
                str(s)
                for s in split_info.get("train_subjects", [])
                if str(s) in subjects_data
            ]
            cand_val = [
                str(s)
                for s in split_info.get("val_subjects", [])
                if str(s) in subjects_data
            ]
            cand_test = [
                str(s)
                for s in split_info.get("test_subjects", [])
                if str(s) in subjects_data
            ]
            if len(cand_train) > 0 and len(cand_val) > 0 and len(cand_test) > 0:
                train_subjects = cand_train
                val_subjects = cand_val
                test_subjects = cand_test
                loaded_from_split = True
                print(f"\n  Data split loaded from {split_path}:")
                print(
                    f"    Train ({len(train_subjects)} subjects):      {train_subjects}"
                )
                print(f"    Validation ({len(val_subjects)} subjects): {val_subjects}")
                print(f"    Test ({len(test_subjects)} subjects):       {test_subjects}")
            else:
                print(
                    f"\n  [WARN] The file {split_path} does not contain enough valid subjects. An automatic split will be used."
                )
        except Exception as e:
            print(
                f"\n  [WARN] Error reading {split_path}: {e}. An automatic split will be used."
            )

    if not loaded_from_split:
        subjects_pool = list(all_subjects)
        if args.shuffle_subjects:
            rng = random.Random(args.seed)
            rng.shuffle(subjects_pool)

        if args.test_subjects is not None:
            test_subjects = [s for s in args.test_subjects if s in subjects_data]
        else:
            n_test = min(args.n_test_subjects, max(1, len(subjects_pool) - 2))
            test_subjects = subjects_pool[-n_test:]

        remaining_subjects = [s for s in subjects_pool if s not in test_subjects]

        if args.val_subjects is not None:
            val_subjects = [s for s in args.val_subjects if s in remaining_subjects]
        else:
            n_val = min(args.n_val_subjects, max(1, len(remaining_subjects) - 1))
            val_subjects = remaining_subjects[-n_val:]

        train_subjects = [s for s in remaining_subjects if s not in val_subjects]

        print(
            f"\n  Data split (Shuffle={args.shuffle_subjects}, Seed={args.seed}):"
        )
        print(f"    Train ({len(train_subjects)} subjects):      {train_subjects}")
        print(f"    Validation ({len(val_subjects)} subjects): {val_subjects}")
        print(f"    Test ({len(test_subjects)} subjects):       {test_subjects}")

    # Save the split used
    split_record = {
        "source": str(split_path) if loaded_from_split else "auto_generated",
        "train_subjects": [int(s) if s.isdigit() else s for s in train_subjects],
        "val_subjects": [int(s) if s.isdigit() else s for s in val_subjects],
        "test_subjects": [int(s) if s.isdigit() else s for s in test_subjects],
    }
    with open(RESULTS_DIR / "data_split_used.json", "w") as f:
        json.dump(split_record, f, indent=2)

    train_captures = []
    for s in train_subjects:
        train_captures.extend(subjects_data[s])

    val_captures = []
    for s in val_subjects:
        val_captures.extend(subjects_data[s])

    test_captures = []
    test_file_paths = []
    for s in test_subjects:
        test_captures.extend(subjects_data[s])
        test_file_paths.extend(file_paths_by_subject[s])

    print(f"    Train captures:  {len(train_captures)}")
    print(f"    Val captures:    {len(val_captures)}")
    print(f"    Test captures:   {len(test_captures)}")

    # ── 4. Create datasets ───────────────────────────────────────────
    print("\n  Creating datasets with sliding windows...")

    train_dataset = GaitDataset(
        train_captures,
        window_size=args.window_size,
        stride=args.window_stride,
        augment=True,  # Data augmentation: jitter + channel dropout
    )
    norm_stats = train_dataset.get_stats()

    val_dataset = GaitDataset(
        val_captures,
        window_size=args.window_size,
        stride=args.window_size,  # No overlap for validation
        stats=norm_stats,
    )

    print(f"    Train windows:   {len(train_dataset)}")
    print(f"    Val windows:     {len(val_dataset)}")

    if len(train_dataset) == 0:
        print("  [ERROR] No training windows were generated")
        sys.exit(1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # ── 5. Create the unified multi-task model ───────────────────────
    ARCH = arch_overrides()
    if ARCH:
        print(f"  Architecture overrides (GAIT_ARCH): {ARCH}")
    model = GaitMultiTaskNet(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        **ARCH,
    ).to(DEVICE)

    print_model_summary(model)

    # ── 6. Train or load the checkpoint ──────────────────────────────
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else (
            CHECKPOINT_DIR / f"best_multitask_model_trans_{args.checkpoint_tag}.pt"
            if args.checkpoint_tag
            else CHECKPOINT_PATH
        )
    )

    history = None
    if args.eval_only:
        if not checkpoint_path.exists():
            print(f"  [ERROR] No checkpoint found at {checkpoint_path}")
            sys.exit(1)
        print(f"\n  Loading GaitMultiTaskNet from {checkpoint_path}")
        checkpoint = torch.load(
            checkpoint_path, map_location=DEVICE, weights_only=False
        )
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        history = train_multitask_model(
            model,
            train_loader,
            val_loader,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
            checkpoint_tag=args.checkpoint_tag,
        )

        stats_to_save = {
            "mean": norm_stats["mean"].tolist(),
            "std": norm_stats["std"].tolist(),
        }
        with open(CHECKPOINT_DIR / "norm_stats.json", "w") as f:
            json.dump(stats_to_save, f)

        # Save norm_stats and the actual configuration inside the .pt checkpoint (avoids float64 bugs)
        ckpt_path = (
            CHECKPOINT_DIR / f"best_multitask_model_trans_{args.checkpoint_tag}.pt"
            if args.checkpoint_tag
            else CHECKPOINT_PATH
        )
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            ckpt["norm_stats"] = {"mean": norm_stats["mean"], "std": norm_stats["std"]}
            ckpt["config"] = {
                **config_tags(),
                "window_size": args.window_size,
                "window_stride": args.window_stride,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "epochs": args.epochs,
                "patience": args.patience,
                "seed": args.seed,
                "cutoff_freq": CUTOFF_FREQ,
                "filter_order": FILTER_ORDER,
                "train_subjects": train_subjects,
                "val_subjects": val_subjects,
                "test_subjects": test_subjects,
                "arch": ARCH,
                "cnn_channels": CNN_CHANNELS,
                "lstm_hidden": LSTM_HIDDEN,
                "lstm_layers": LSTM_LAYERS,
                "n_heads": N_ATTENTION_HEADS,
                "n_attn_layers": N_ATTENTION_LAYERS,
                "dropout": DROPOUT,
            }
            torch.save(ckpt, ckpt_path)

        # Save the history
        history_to_save = {k: [float(v) for v in vals] for k, vals in history.items()}
        with open(RESULTS_DIR / "training_history.json", "w") as f:
            json.dump(history_to_save, f, indent=2)

    # ── 7. Evaluation on the test set ────────────────────────────────
    print("\n  Evaluating on the test set...")
    eval_metrics = evaluate_on_captures(
        model,
        test_captures,
        norm_stats,
        label="Test Set",
        file_paths=test_file_paths,
        window_size=args.window_size,
    )

    # ── 8. Comparison with the analytical pipeline ───────────────────
    print("\n  Comparing with the analytical pipeline...")
    comparison = compare_with_analytical(
        model,
        test_captures,
        test_file_paths,
        norm_stats,
        window_size=args.window_size,
    )

    # ── 9. Evaluation plots ──────────────────────────────────────────
    print("\n  Generating evaluation plots...")
    if not args.eval_only and history:
        plot_training_curves(history, RESULTS_DIR)
    if eval_metrics:
        plot_mpjpe_comparison(eval_metrics, RESULTS_DIR)
        plot_bland_altman_nn(eval_metrics, RESULTS_DIR)
        plot_error_heatmap(eval_metrics, RESULTS_DIR)
        plot_displacement_analysis(eval_metrics, RESULTS_DIR)

    if comparison:
        plot_nn_vs_analytical(comparison, RESULTS_DIR)

    # Example trajectories and 3D animation (first capture of the test set)
    if len(test_captures) > 0:
        sample_subject = test_subjects[0]
        cap = test_captures[0]
        anthropometric = np.array(
            [
                cap["femur_length"] / GaitDataset.BONE_NORM,
                cap["tibia_length"] / GaitDataset.BONE_NORM,
                cap["hip_width"] / GaitDataset.BONE_NORM,
                1.0 if cap["direction"] == "R" else 0.0,
            ],
            dtype=np.float32,
        )
        pred_pose, pred_disp, pred_hip_global, nn_valid = (
            predict_full_sequence_multitask(
                model,
                cap["sensor_data"],
                anthropometric,
                norm_stats,
                window_size=args.window_size,
                initial_hip=cap["gt_hip"],
            )
        )
        plot_trajectory_comparison(
            cap,
            pred_pose,
            nn_valid,
            RESULTS_DIR,
            capture_label=f"test_{sample_subject}_0",
        )

        anim_gif_path = (
            RESULTS_DIR / f"3d_animation_nn_vs_aruco_subject_{sample_subject}.gif"
        )
        create_3d_animation(
            cap,
            pred_pose,
            nn_valid,
            anim_gif_path,
            nn_hip_global=pred_hip_global,
            title=f"Autonomous 3D reconstruction (neural network vs ArUco) – Subject {sample_subject}",
            interactive=args.animate,
        )

    # ── 10. Save final metrics ───────────────────────────────────────
    final_metrics = {}
    if eval_metrics:
        final_metrics["mpjpe"] = eval_metrics.get("mpjpe", {})
        final_metrics["mae"] = eval_metrics.get("mae", {})
        final_metrics["rmse"] = eval_metrics.get("rmse", {})
        final_metrics["bland_altman"] = eval_metrics.get("bland_altman", {})
        final_metrics["displacement"] = eval_metrics.get("displacement", {})
        final_metrics["global_mpjpe"] = eval_metrics.get("global_mpjpe", {})
        final_metrics["global_mpjpe_p95"] = eval_metrics.get("global_mpjpe_p95", {})
    if comparison:
        final_metrics["comparison"] = {
            "nn_mean_mpjpe": comparison.get("nn_mean", 0),
            "analytical_mean_mpjpe": comparison.get("analytical_mean", 0),
            "improvement_pct": comparison.get("improvement_pct", 0),
        }

    with open(RESULTS_DIR / "final_metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2, default=str)

    # ── Final summary ────────────────────────────────────────────────
    print()
    print("═" * W)
    print("  PROCESSING COMPLETE")
    print("═" * W)
    print(f"  Results saved to:          {RESULTS_DIR.resolve()}")
    print(f"  Model saved to:            {CHECKPOINT_DIR.resolve()}")
    if eval_metrics:
        print(f"  MPJPE (test):              " f"{eval_metrics['mpjpe']['mean']:.4f} m")
    if comparison:
        print(f"  MPJPE NN:                  {comparison['nn_mean']:.4f} m")
        print(f"  Analytical MPJPE:          " f"{comparison['analytical_mean']:.4f} m")
        print(f"  Improvement:               " f"{comparison['improvement_pct']:+.1f}%")
    print("═" * W)


if __name__ == "__main__":
    main()
