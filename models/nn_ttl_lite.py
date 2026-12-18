# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Neural network: TTL Lite (TCN + Transformer Lite)
==============================================
Architecture:
  - Hybrid network made of:
      1. Local TCN extractor (non-causal dilated 1D convolutions, symmetric padding).
      2. Recurrent BiLSTM layer for bidirectional sequential context.
      3. Transformer encoder with multi-head self-attention for long-range correlations.
      4. Multi-task regression head (3D pose + global displacement).
  - Composite deep loss function (deep_multitask_loss).

Purpose:
  - Capture both short-term gait dynamics (impacts/pivot via the TCN) and global periodic
    dependencies (stride cycles via the Transformer) at a compact computational cost.

Output directory: nn-results/ttl_lite/
Checkpoints: nn-results/ttl_lite/checkpoints/best_ttl_lite.pt

Usage:
    python -m models.nn_ttl_lite                  # Training (settings of the paper: train_all.sh)
    (test-set evaluation: evaluate_full_neural_vs_analytical.py)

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
from scipy.interpolate import interp1d

import torch
from models.targets3d import (
    ROT_AUG_DEG,
    apply_gt3d,
    rotate_sensors,
    config_tags,
    add_leg_scale,
    apply_leg_scale,
    arch_overrides,
)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

# Import the existing data-loading utilities
from process_all import read_mcd_file, read_aruco_file, adjust_aruco_data

# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

DATASET_PATH = Path("DataSet")  # default: DataSet/ in the repository root (override with --dataset)
DATA_SPLIT_PATH = Path("data_split.json")
RESULTS_DIR = Path("nn-results/ttl_lite")
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
CHECKPOINT_NAME = "best_ttl_lite.pt"
CHECKPOINT_PATH = CHECKPOINT_DIR / CHECKPOINT_NAME
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Data ──────────────────────────────────────────────────────────────
WINDOW_SIZE = 150  # default CLI window length (1.5s at 100Hz; paper uses 25 via --window-size)
WINDOW_STRIDE = 25  # default CLI stride (paper uses 3 via --window-stride)
CUTOFF_FREQ = 7  # Hz, low-pass filter of the MCD
FILTER_ORDER = 6  # Butterworth filter order

# ── Model (TTL Lite) ──────────────────────────────────────────────────
TCN_CHANNELS = [16, 16, 32]  # channels per TCN block
TCN_KERNEL_SIZES = [7, 7, 5]  # kernel size per block
TCN_DILATIONS = [1, 2, 4]  # dilation per block
LSTM_HIDDEN = 32  # hidden units of the BiLSTM
LSTM_LAYERS = 1  # BiLSTM layers
N_ATTENTION_HEADS = 2  # attention heads (Transformer)
N_ATTENTION_LAYERS = 2  # Transformer layers
HEAD_HIDDEN_DIM = 48  # neurons in the hidden layer of the multi-task heads
DROPOUT = 0.20  # higher dropout for a small dataset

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

        # ── Stack the sensor channels: [N, 24] ───────────────────────
        mcd_time = mcd_data["time"]
        N = len(mcd_time)

        sensor_data = np.zeros((N, SENSOR_CHANNELS), dtype=np.float64)
        for idx, imu in enumerate(IMU_NAMES):
            sensor_data[:, idx * 6 : idx * 6 + 3] = mcd_data[f"acceleration_{imu}"]
            sensor_data[:, idx * 6 + 3 : idx * 6 + 6] = mcd_data[f"gyro_{imu}"]

        # ── Valid time range of the markers on the MCD timestamps ────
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

        # Anthropometric hip width (tape), an input of the network
        hip_width = float(mcd_data["measures"].get("hip_width", 0.25))

        # 3D targets: joint centres from the ArUco marker poses (models/targets3d.py).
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
#  MODEL ARCHITECTURE — MULTI-TASK TCN LITE
# ═══════════════════════════════════════════════════════════════════════


class TCNBlock(nn.Module):
    """
    Temporal Convolutional Network block with dilated 1D convolution,
    BatchNorm, GELU, Dropout and a residual connection.

    The dilated convolution gives an exponentially growing receptive
    field without pooling or recurrence.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        # "Same" padding for dilation: (k-1)*d // 2
        padding = (kernel_size - 1) * dilation // 2

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

        # Residual connection with a 1×1 projection if the channels change
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        # x: [batch, channels, seq_len]
        residual = self.residual(x)
        x = self.conv(x)
        # Crop if the output is slightly longer than the input
        if x.size(2) != residual.size(2):
            x = x[:, :, : residual.size(2)]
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


class GaitMultiTaskNetTTLLite(nn.Module):
    """
    Lightweight multi-task neural network (TTL Lite) for gait reconstruction.

    Uses a TCN + BiLSTM + Transformer encoder architecture.
    Designed to capture complex temporal dependencies with a small number of parameters.

    Architecture:
      - Input Projection
      - TCN backbone: dilated Conv1D blocks
      - BiLSTM: bidirectional temporal modelling
      - Transformer Encoder: Self-Attention
      - Head 1 (Pose Head): 3D joint pose [batch, seq_len, 18]
      - Head 2 (Displacement Head): 3D pelvic displacement [batch, seq_len, 3]
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        output_dim: int = OUTPUT_DIM,
        tcn_channels: list[int] = None,
        tcn_kernel_sizes: list[int] = None,
        tcn_dilations: list[int] = None,
        lstm_hidden: int = LSTM_HIDDEN,
        lstm_layers: int = LSTM_LAYERS,
        n_heads: int = N_ATTENTION_HEADS,
        n_attn_layers: int = N_ATTENTION_LAYERS,
        head_hidden_dim: int = HEAD_HIDDEN_DIM,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        if tcn_channels is None:
            tcn_channels = TCN_CHANNELS
        if tcn_kernel_sizes is None:
            tcn_kernel_sizes = TCN_KERNEL_SIZES
        if tcn_dilations is None:
            tcn_dilations = TCN_DILATIONS

        # ── 1. Input projection ──────────────────────────────────────
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, tcn_channels[0]),
            nn.GELU(),
            nn.LayerNorm(tcn_channels[0]),
        )

        # ── 2. TCN backbone (dilated convolutions) ───────────────────
        self.tcn_blocks = nn.ModuleList()
        channels_in = [tcn_channels[0]] + tcn_channels[:-1]
        for i, (c_in, c_out) in enumerate(zip(channels_in, tcn_channels)):
            self.tcn_blocks.append(
                TCNBlock(
                    c_in,
                    c_out,
                    kernel_size=tcn_kernel_sizes[i],
                    dilation=tcn_dilations[i],
                    dropout=dropout,
                )
            )

        tcn_out_dim = tcn_channels[-1]

        # ── 3. BiLSTM Temporal ───────────────────────────────────────
        self.lstm = nn.LSTM(
            tcn_out_dim,
            lstm_hidden,
            lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )
        self.lstm_norm = nn.LayerNorm(lstm_hidden * 2)

        # ── 4. Multi-Head Self-Attention ─────────────────────────────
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
        self.attention = nn.TransformerEncoder(
            encoder_layer, num_layers=n_attn_layers, enable_nested_tensor=False
        )

        backbone_dim = lstm_hidden * 2

        # ── 5. Multi-task output heads ───────────────────────────────

        # Head 1: relative pose [18]
        self.pose_head = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Linear(backbone_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, output_dim),
        )

        # Head 2: pelvic displacement [3]
        self.disp_head = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Linear(backbone_dim, head_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, 3),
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
        # x: [batch, seq_len, input_dim]
        h = self.input_proj(x)  # [batch, seq_len, tcn_ch[0]]
        h_tcn = h.transpose(1, 2)  # [batch, tcn_ch[0], seq_len]

        for block in self.tcn_blocks:
            h_tcn = block(h_tcn)  # [batch, tcn_ch[-1], seq_len]

        h_tcn = h_tcn.transpose(1, 2)  # [batch, seq_len, tcn_out_dim]

        h_lstm, _ = self.lstm(h_tcn)
        h_lstm = self.lstm_norm(h_lstm)

        h_pos = self.pos_encoding(h_lstm)
        features = self.attention(h_pos)

        pred_pose = self.pose_head(features)  # [batch, seq_len, 18]
        pred_pose = apply_leg_scale(self, x, pred_pose)
        pred_disp = self.disp_head(features)  # [batch, seq_len, 3]
        return pred_pose, pred_disp

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def print_model_summary(model: nn.Module):
    """Print a detailed table of the model architecture, layers and parameters."""
    print()
    print("═" * 80)
    print(
        "  MULTI-TASK NEURAL NETWORK ARCHITECTURE (GaitMultiTaskNetTTLLite — TTL Lite)"
    )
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

    # 7. Physical constraints
    bone = bone_length_loss(pred_pose, anthropometric)
    smooth = smoothness_loss(pred_pose) + smoothness_loss(pred_disp)

    total = (
        mse_pose
        + disp_weight * mse_disp
        + speed_weight * mse_speed
        + traj_weight * mse_traj
        + bias_weight * mse_bias
        + height_weight * mse_height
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
                f"best_ttl_lite_{checkpoint_tag}.pt"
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


# ═══════════════════════════════════════════════════════════════════════
#  COMPARISON WITH THE ANALYTICAL PIPELINE
# ═══════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════
#  VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Train the network on the training subjects of data_split.json "
        "(the paper's settings are in train_all.sh)"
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
        "--patience",
        type=int,
        default=PATIENCE,
        help=f"Training patience (default: {PATIENCE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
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

    # ── 3. Split by subject (data_split.json) ───────────────────────
    split_path = Path(args.data_split)
    with open(split_path, "r") as f:
        split_info = json.load(f)
    train_subjects = [
        str(s)
        for s in split_info.get("train_subjects", [])
        if str(s) in subjects_data
    ]
    val_subjects = [
        str(s)
        for s in split_info.get("val_subjects", [])
        if str(s) in subjects_data
    ]
    test_subjects = [
        str(s)
        for s in split_info.get("test_subjects", [])
        if str(s) in subjects_data
    ]
    print(f"\n  Data split loaded from {split_path}:")
    print(f"    Train ({len(train_subjects)} subjects):      {train_subjects}")
    print(f"    Validation ({len(val_subjects)} subjects): {val_subjects}")
    print(f"    Test ({len(test_subjects)} subjects):       {test_subjects}")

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
    model = GaitMultiTaskNetTTLLite(
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        **ARCH,
    ).to(DEVICE)

    print_model_summary(model)

    # ── 6. Train ─────────────────────────────────────────────────────
    history = train_multitask_model(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
    )

    stats_to_save = {
        "mean": norm_stats["mean"].tolist(),
        "std": norm_stats["std"].tolist(),
    }
    with open(CHECKPOINT_DIR / "norm_stats.json", "w") as f:
        json.dump(stats_to_save, f)

    # Save norm_stats and the actual configuration inside the .pt checkpoint
    ckpt_path = CHECKPOINT_PATH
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
            "tcn_channels": TCN_CHANNELS,
            "tcn_kernel_sizes": TCN_KERNEL_SIZES,
            "tcn_dilations": TCN_DILATIONS,
            "lstm_hidden": LSTM_HIDDEN,
            "lstm_layers": LSTM_LAYERS,
            "n_heads": N_ATTENTION_HEADS,
            "n_attn_layers": N_ATTENTION_LAYERS,
            "head_hidden_dim": HEAD_HIDDEN_DIM,
            "dropout": DROPOUT,
        }
        torch.save(ckpt, ckpt_path)

    # Save the history
    history_to_save = {k: [float(v) for v in vals] for k, vals in history.items()}
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history_to_save, f, indent=2)

    # ── Final summary ────────────────────────────────────────────────
    print()
    print("═" * W)
    print("  TRAINING COMPLETE")
    print("═" * W)
    print(f"  Model saved to:            {CHECKPOINT_DIR.resolve()}")
    print("═" * W)


if __name__ == "__main__":
    main()
