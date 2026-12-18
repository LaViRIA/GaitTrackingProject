# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Neural network: static reconstruction relative to the pivot (Static Pivot)
========================================================================
Architecture:
  - Feed-forward neural network (MLP) with Linear + BatchNorm + ReLU + Dropout layers.
  - Input: instantaneous vector (24 IMU values: accelerometers and gyroscopes of 4 sensors) + 4 anthropometric/direction features + 1 support-foot indicator (29 inputs total).
  - Output: 18-dimensional 3D pose tensor (6 joints x 3 coordinates) referenced to the current pivot foot.
  - Loss function: pose MSE + static_bone_length_loss (strict bone-length consistency).

Purpose:
  - Estimate the joint pose decoupled from spatial progression, using the stance (pivot) foot as the
    anchor of the local reference frame, which later allows a cumulative global reconstruction.

Output directory: nn-results/static_pivot/
Checkpoints: nn-results/static_pivot/checkpoints/best_static_model.pt

Usage:
    python -m models.nn_static_pivot              # Training (settings of the paper: train_all.sh)
    (test-set evaluation: evaluate_full_neural_vs_analytical.py)

Author: GaitTracking Project
"""

import time
import json
import glob
import random
import argparse
from pathlib import Path

import numpy as np

import torch
from models.targets3d import segment_lengths, config_tags
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Import the existing data-loading utilities
from process_all import read_mcd_file, read_aruco_file, adjust_aruco_data

# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════

DATASET_PATH = Path("DataSet")  # default: DataSet/ in the repository root (override with --dataset)
DATA_SPLIT_PATH = (
    Path(__file__).resolve().parent / "data_split.json"
    if (Path(__file__).resolve().parent / "data_split.json").exists()
    else Path("data_split.json")
)
RESULTS_DIR = Path("nn-results/static_pivot")
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
CHECKPOINT_NAME = "best_static_model.pt"
CHECKPOINT_PATH = CHECKPOINT_DIR / CHECKPOINT_NAME
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Data ──────────────────────────────────────────────────────────────
CUTOFF_FREQ = 7  # Hz, low-pass filter of the MCD
FILTER_ORDER = 6  # Butterworth filter order

# ── Training ─────────────────────────────────────────────────────────
BATCH_SIZE = 1024  # Larger batch size to make better use of the GPU (previously 256)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 150
PATIENCE = 30
GRAD_CLIP = 1.0

# ── Joints and input/output ──────────────────────────────────────────
JOINT_NAMES = ["hip_r", "hip_l", "knee_r", "knee_l", "ankle_r", "ankle_l"]
N_JOINTS = 6
N_COORDS = 3
OUTPUT_DIM = N_JOINTS * N_COORDS  # 18

IMU_NAMES = ["RF", "LF", "RT", "LT"]
SENSOR_CHANNELS = len(IMU_NAMES) * 6  # 24
ANTHROPOMETRIC_DIM = 4  # femur, tibia, hip_width, direction
PIVOT_FLAG_DIM = 1  # 1 if the right foot is the pivot, 0 if it is the left one
INPUT_DIM = SENSOR_CHANNELS + ANTHROPOMETRIC_DIM + PIVOT_FLAG_DIM  # 29

# ── Model architecture (MLP) ─────────────────────────────────────────
HIDDEN_LAYERS = [64, 64, 32]
DROPOUT_RATES = [0.15, 0.15, 0.1]


# ═══════════════════════════════════════════════════════════════════════
#  DATA PREPARATION (NO SEQUENCE, HIP-RELATIVE)
# ═══════════════════════════════════════════════════════════════════════


def discover_captures(dataset_path: Path) -> list[tuple[str, str, str]]:
    subjects = sorted(glob.glob("*", root_dir=str(dataset_path)))
    subjects = sorted([s for s in subjects if s.isdigit() and s != "0"], key=int)
    captures = []
    for s in subjects:
        for i in range(4):
            mcd_file = dataset_path / s / f"mcd-{i}.csv"
            aruco_file = dataset_path / s / f"arUcos-{i}.csv"
            if mcd_file.exists() and aruco_file.exists():
                captures.append((str(mcd_file), str(aruco_file), s))
    return captures


def prepare_static_capture(mcd_path: str, aruco_path: str) -> dict | None:
    """
    Process an MCD/ArUco pair to produce static (frame-by-frame) data:
    the 3D joint centres relative to the pivot (stance) ankle at each instant.
    """
    try:
        mcd_data = read_mcd_file(
            mcd_path, cutoff_freq=CUTOFF_FREQ, filter_order=FILTER_ORDER
        )
        aruco_data = read_aruco_file(aruco_path)
        direction = mcd_data["measures"]["direction"]

        # Shift ArUco to the origin
        aruco_data = adjust_aruco_data(aruco_data, direction)

        aruco_processed = {
            "hip": aruco_data["hip_position"],
            "knee_r": aruco_data["R_knee_position"],
            "knee_l": aruco_data["L_knee_position"],
            "ankle_r": aruco_data["R_ankle_position"],
            "ankle_l": aruco_data["L_ankle_position"],
        }

        mcd_time = mcd_data["time"]
        N = len(mcd_time)
        sensor_data = np.zeros((N, SENSOR_CHANNELS), dtype=np.float64)
        for idx, imu in enumerate(IMU_NAMES):
            sensor_data[:, idx * 6 : idx * 6 + 3] = mcd_data[f"acceleration_{imu}"]
            sensor_data[:, idx * 6 + 3 : idx * 6 + 6] = mcd_data[f"gyro_{imu}"]

        # Valid time range of the markers on the MCD timestamps
        aruco_raw_keys = ["hip", "knee_r", "knee_l", "ankle_r", "ankle_l"]
        t_min_all = -np.inf
        t_max_all = np.inf
        for key in aruco_raw_keys:
            aruco_t = aruco_processed[key]["time"].astype(float)
            t_min_all = max(t_min_all, aruco_t.min())
            t_max_all = min(t_max_all, aruco_t.max())

        valid_time_mask = (mcd_time >= t_min_all) & (mcd_time <= t_max_all)
        n_valid = int(np.sum(valid_time_mask))
        if n_valid < 10:
            return None
        valid_mcd_time = mcd_time[valid_time_mask]

        # Anthropometric hip width (tape), an input of the network
        hip_width = float(mcd_data["measures"].get("hip_width", 0.25))
        gt_relative = np.zeros((N, N_JOINTS * N_COORDS))

        # mcd_time is in ms -> s, for the ankle speeds of the pivot score
        dt = np.gradient(valid_mcd_time) / 1000.0
        dt[dt == 0] = 1e-6  # Avoid division by zero
        # Pivot score = height (Z, ~[0, 0.2] m) + weight_v * speed (~[0, 2] m/s)
        weight_v = 0.1

        # 3D targets: joints relative to the full 3D position of the pivot ankle centre,
        # pivot chosen by the same height + speed score on the 3D ankle joint centres.
        from revision.gt3d import build_gt3d

        g3 = build_gt3d(mcd_path, aruco_path)
        if not np.array_equal(g3["valid_time_mask"], valid_time_mask):
            raise ValueError("3D reference does not cover the same frames")
        j3 = g3["gt"]
        a_r, a_l = j3[:, 4], j3[:, 5]
        v_r = np.linalg.norm(np.gradient(a_r, axis=0) / dt[:, np.newaxis], axis=1)
        v_l = np.linalg.norm(np.gradient(a_l, axis=0) / dt[:, np.newaxis], axis=1)
        right = (a_r[:, 2] + weight_v * v_r) < (a_l[:, 2] + weight_v * v_l)
        pivot3 = np.where(right[:, None], a_r, a_l)
        pivot_is_right = right.astype(np.float32)
        gt_relative[valid_time_mask] = (j3 - pivot3[:, None, :]).reshape(n_valid, -1)
        femur_length, tibia_length = segment_lengths(j3)

        first_valid = int(np.argmax(valid_time_mask))
        last_valid = N - int(np.argmax(valid_time_mask[::-1])) - 1

        return {
            "sensor_data": sensor_data[first_valid : last_valid + 1],
            "gt_relative": gt_relative[first_valid : last_valid + 1],
            "pivot_flag": pivot_is_right,
            "femur_length": femur_length,
            "tibia_length": tibia_length,
            "hip_width": hip_width,
            "direction": direction,
            "first_valid": first_valid,
        }
    except Exception as e:
        print(f"  [ERROR] {Path(mcd_path).name}: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════
#  STATIC DATASET
# ═══════════════════════════════════════════════════════════════════════


class GaitStaticDataset(Dataset):
    BONE_NORM = 0.45

    def __init__(
        self, captures: list[dict], normalize: bool = True, stats: dict | None = None
    ):
        self.inputs = []
        self.targets = []

        all_sensors = []

        for cap in captures:
            sensor = cap["sensor_data"].astype(np.float32)
            gt_pose = cap["gt_relative"].astype(np.float32)

            anthro = np.array(
                [
                    cap["femur_length"] / self.BONE_NORM,
                    cap["tibia_length"] / self.BONE_NORM,
                    cap["hip_width"] / self.BONE_NORM,
                    1.0 if cap["direction"] == "R" else 0.0,
                ],
                dtype=np.float32,
            )

            # Repeat the anthropometry for each frame
            anthro_broadcast = np.tile(anthro, (len(sensor), 1))

            # Pivot flag (1 if right, 0 if left)
            pivot_flag = cap["pivot_flag"].reshape(-1, 1)

            # Concatenate the extra features
            extra_features = np.concatenate([anthro_broadcast, pivot_flag], axis=1)

            self.inputs.append((sensor, extra_features))
            self.targets.append(gt_pose)
            all_sensors.append(sensor)

        if len(self.inputs) > 0:
            self.sensor_data = np.concatenate([inp[0] for inp in self.inputs], axis=0)
            self.anthro_data = np.concatenate([inp[1] for inp in self.inputs], axis=0)
            self.target_data = np.concatenate(self.targets, axis=0)
        else:
            self.sensor_data = np.array([])
            self.anthro_data = np.array([])
            self.target_data = np.array([])

        if stats is not None:
            self.mean = stats["mean"]
            self.std = stats["std"]
        elif len(all_sensors) > 0:
            all_sensor_arr = np.concatenate(all_sensors, axis=0)
            self.mean = all_sensor_arr.mean(axis=0).astype(np.float32)
            self.std = all_sensor_arr.std(axis=0).astype(np.float32)
            self.std[self.std < 1e-8] = 1.0
        else:
            self.mean = np.zeros(SENSOR_CHANNELS, dtype=np.float32)
            self.std = np.ones(SENSOR_CHANNELS, dtype=np.float32)

        self.normalize = normalize

        # --- OPTIMIZATION: pre-compute tensors ---
        if len(self.sensor_data) > 0:
            if self.normalize:
                self.sensor_data = (self.sensor_data - self.mean) / self.std

            x_np = np.concatenate([self.sensor_data, self.anthro_data], axis=1)
            self.x = torch.from_numpy(x_np).float()
            self.y = torch.from_numpy(self.target_data).float()
            self.anthro = torch.from_numpy(self.anthro_data).float()
        else:
            self.x = torch.tensor([])
            self.y = torch.tensor([])
            self.anthro = torch.tensor([])

    def get_stats(self) -> dict:
        return {"mean": self.mean, "std": self.std}

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.anthro[idx]


# ═══════════════════════════════════════════════════════════════════════
#  FEED-FORWARD MODEL
# ═══════════════════════════════════════════════════════════════════════


class GaitStaticNet(nn.Module):
    """
    MLP that takes the data of one instant (sensors + anthropometry) and
    directly predicts the relative pose at that instant.
    """

    def __init__(
        self,
        input_dim=INPUT_DIM,
        output_dim=OUTPUT_DIM,
        hidden_layers=None,
        dropout_rates=None,
    ):
        super().__init__()
        if hidden_layers is None:
            hidden_layers = HIDDEN_LAYERS
        if dropout_rates is None:
            dropout_rates = DROPOUT_RATES

        layers = []
        current_dim = input_dim

        for h_dim, drop_rate in zip(hidden_layers, dropout_rates):
            layers.append(nn.Linear(current_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(drop_rate))
            current_dim = h_dim

        layers.append(nn.Linear(current_dim, output_dim))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════════
#  LOSS
# ═══════════════════════════════════════════════════════════════════════


def static_bone_length_loss(
    predictions: torch.Tensor, anthropometric: torch.Tensor
) -> torch.Tensor:
    pred_joints = predictions.view(-1, N_JOINTS, N_COORDS)

    hip_r = pred_joints[:, 0, :]
    hip_l = pred_joints[:, 1, :]
    knee_r = pred_joints[:, 2, :]
    knee_l = pred_joints[:, 3, :]
    ankle_r = pred_joints[:, 4, :]
    ankle_l = pred_joints[:, 5, :]

    femur_r_len = torch.norm(knee_r - hip_r, dim=-1)
    femur_l_len = torch.norm(knee_l - hip_l, dim=-1)
    tibia_r_len = torch.norm(ankle_r - knee_r, dim=-1)
    tibia_l_len = torch.norm(ankle_l - knee_l, dim=-1)

    femur_target = anthropometric[:, 0] * GaitStaticDataset.BONE_NORM
    tibia_target = anthropometric[:, 1] * GaitStaticDataset.BONE_NORM

    loss = (
        F.mse_loss(femur_r_len, femur_target)
        + F.mse_loss(femur_l_len, femur_target)
        + F.mse_loss(tibia_r_len, tibia_target)
        + F.mse_loss(tibia_l_len, tibia_target)
    ) / 4.0
    return loss


def static_loss(pred_pose, target_pose, anthropometric, bone_weight=0.1):
    mse = F.mse_loss(pred_pose, target_pose)
    bone = static_bone_length_loss(pred_pose, anthropometric)
    total = mse + bone_weight * bone
    return total, mse.item(), bone.item()


# ═══════════════════════════════════════════════════════════════════════
#  TRAINING
# ═══════════════════════════════════════════════════════════════════════


def print_model_summary(model: nn.Module):
    """Print a summary of the MLP model architecture."""
    print()
    print("═" * 80)
    print("  STATIC NEURAL NETWORK ARCHITECTURE (GaitStaticNet)")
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


def train_epoch(model, loader, optimizer, epoch, total_epochs):
    model.train()
    total_loss, total_mse, total_bone = 0.0, 0.0, 0.0
    n_batches = len(loader)

    for i, (x, y, anthro) in enumerate(loader):
        x, y, anthro = x.to(DEVICE), y.to(DEVICE), anthro.to(DEVICE)

        optimizer.zero_grad()
        pred = model(x)
        loss, mse, bone = static_loss(pred, y, anthro)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += loss.item()
        total_mse += mse
        total_bone += bone

        if total_epochs > 0:
            bar_len = 15
            progress = (i + 1) / n_batches
            filled = int(bar_len * progress)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(
                f"\r  Epoch {epoch:3d}/{total_epochs} │{bar}│ Batch {i+1}/{n_batches} │ Train Loss: {total_loss/(i+1):.4f}",
                end="",
                flush=True,
            )

    return total_loss / n_batches


@torch.no_grad()
def validate(model, loader):
    model.eval()
    total_loss, total_mse, total_bone = 0.0, 0.0, 0.0
    n_batches = len(loader)

    if n_batches == 0:
        return float("inf")

    for x, y, anthro in loader:
        x, y, anthro = x.to(DEVICE), y.to(DEVICE), anthro.to(DEVICE)
        pred = model(x)
        loss, mse, bone = static_loss(pred, y, anthro)

        total_loss += loss.item()
        total_mse += mse
        total_bone += bone

    return total_loss / n_batches


# ═══════════════════════════════════════════════════════════════════════
#  EVALUATION AND ANALYTICAL COMPARISON
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Static gait reconstruction with an MLP"
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE, help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=LEARNING_RATE, help="Initial learning rate"
    )
    parser.add_argument(
        "--patience", type=int, default=PATIENCE, help="Early-stopping patience"
    )
    parser.add_argument(
        "--dataset", type=str, default=str(DATASET_PATH), help="Path to the dataset"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--data-split",
        type=str,
        default=str(DATA_SPLIT_PATH),
        help="Path to the JSON file with the subject split (default: data_split.json)",
    )
    args = parser.parse_args()

    # Set the seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("═" * 80)
    print("  STATIC RECONSTRUCTION (NO SEQUENCE)")
    print("═" * 80)
    print(f"  Dataset:       {args.dataset}")
    print(f"  Data split:    {args.data_split}")
    print(f"  Device:        {DEVICE}")
    print(f"  Epochs:        {args.epochs}")
    print(f"  Batch size:    {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print("═" * 80)

    dataset_path = Path(args.dataset)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n  Discovering captures...")
    captures_info = discover_captures(dataset_path)

    if len(captures_info) == 0:
        print("  [ERROR] No files found")
        return

    print("\n  Loading static captures...")
    subjects_data = {}
    file_paths_by_subject = {}

    total_captures = len(captures_info)
    success_count = 0
    failed_count = 0
    bar_len = 30

    for idx, (mcd_path, aruco_path, subj) in enumerate(captures_info, start=1):
        cap = prepare_static_capture(mcd_path, aruco_path)
        if cap is not None:
            if subj not in subjects_data:
                subjects_data[subj] = []
                file_paths_by_subject[subj] = []
            subjects_data[subj].append(cap)
            file_paths_by_subject[subj].append((mcd_path, aruco_path))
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

    print(f"\n  Captures loaded successfully: {success_count}")

    split_path = Path(args.data_split)
    with open(split_path, "r") as f:
        split_info = json.load(f)
    train_subjs = [str(s) for s in split_info.get("train_subjects", []) if str(s) in subjects_data]
    val_subjs = [str(s) for s in split_info.get("val_subjects", []) if str(s) in subjects_data]
    test_subjs = [str(s) for s in split_info.get("test_subjects", []) if str(s) in subjects_data]
    print(f"\n  Dataset split by subject (from {split_path}):")

    # Save the split used
    split_record = {
        "source": str(split_path),
        "train_subjects": [int(s) if s.isdigit() else s for s in train_subjs],
        "val_subjects": [int(s) if s.isdigit() else s for s in val_subjs],
        "test_subjects": [int(s) if s.isdigit() else s for s in test_subjs],
    }
    with open(RESULTS_DIR / "data_split_used.json", "w") as f:
        json.dump(split_record, f, indent=2)

    train_caps = [c for s in train_subjs for c in subjects_data[s]]
    val_caps = [c for s in val_subjs for c in subjects_data[s]]

    test_caps = []
    test_file_paths = []
    for s in test_subjs:
        for c, fpath in zip(subjects_data[s], file_paths_by_subject[s]):
            test_caps.append(c)
            test_file_paths.append(fpath)

    print(
        f"    Train ({len(train_subjs)} subjects): {train_subjs} -> {len(train_caps)} captures"
    )
    print(
        f"    Val   ({len(val_subjs)} subjects): {val_subjs} -> {len(val_caps)} captures"
    )
    print(f"    Test  ({len(test_subjs)} subjects): {test_subjs}")

    print("\n  Preparing tensors (Dataset)...")
    train_dataset = GaitStaticDataset(train_caps)
    norm_stats = train_dataset.get_stats()
    val_dataset = GaitStaticDataset(val_caps, stats=norm_stats)

    # Configure the DataLoader with multi-threading and pin_memory
    num_workers = 4 if torch.cuda.is_available() else 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    model = GaitStaticNet().to(DEVICE)

    # Actual training configuration, saved inside the .pt checkpoint
    train_config = {
        **config_tags(applies_aug=False),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "cutoff_freq": CUTOFF_FREQ,
        "filter_order": FILTER_ORDER,
        "train_subjects": train_subjs,
        "val_subjects": val_subjs,
        "test_subjects": test_subjs,
        "hidden_layers": HIDDEN_LAYERS,
        "dropout_rates": DROPOUT_RATES,
    }
    print_model_summary(model)

    ckpt_path = CHECKPOINT_DIR / CHECKPOINT_NAME

    # Enable the fused kernel if available (PyTorch 2.0+)
    fused_opt = torch.cuda.is_available()
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=WEIGHT_DECAY,
            fused=fused_opt,
        )
    except TypeError:
        # Fallback if PyTorch is old and does not support 'fused'
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    history = {"train_loss": [], "val_loss": [], "lr": []}

    print("\n  Starting training...")
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        tr_loss = train_epoch(model, train_loader, optimizer, epoch, args.epochs)
        val_loss = validate(model, val_loader)
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        elapsed = time.time() - t_epoch

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "norm_stats": norm_stats,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "config": train_config,
                },
                ckpt_path,
            )
            print(
                f"\r  Epoch {epoch:3d}/{args.epochs} │ Train: {tr_loss:.4f} │ Val: {val_loss:.4f} * │ LR: {current_lr:.1e} │ {elapsed:.1f}s"
            )
        else:
            patience_counter += 1
            print(
                f"\r  Epoch {epoch:3d}/{args.epochs} │ Train: {tr_loss:.4f} │ Val: {val_loss:.4f}   │ LR: {current_lr:.1e} │ {elapsed:.1f}s",
                end="",
            )
            if epoch % 10 == 0:
                print("", flush=True)
            # Warm restart (LR warm-up) at half the patience
            if patience_counter == args.patience // 2:
                for param_group in optimizer.param_groups:
                    param_group["lr"] = args.lr
                scheduler._reset()  # Reset the ReduceLROnPlateau counter

            if patience_counter >= args.patience:
                print(
                    f"\n  Early stopping at epoch {epoch} (best epoch: {best_epoch})"
                )
                break

    total_time = time.time() - t_start
    print(f"\n  Training completed in {total_time / 60:.1f} min")
    print(f"  Best validation loss: {best_val_loss:.6f} at epoch {best_epoch}")

    # Save the history
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=4)


if __name__ == "__main__":
    main()
