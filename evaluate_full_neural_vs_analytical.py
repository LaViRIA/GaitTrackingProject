# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Evaluation and comparison: full neural pipeline vs analytical method
(INCLUDING GLOBAL DISPLACEMENT IN 3D SPACE)
========================================================================

This script reconstructs the lower-limb kinematics by combining:
  1. Pivot-foot classifier network (GaitStaticPivotNet) -> predicts the stance foot
  2. Static reconstruction network (GaitStaticNet)      -> predicts relative 3D poses
  3. Step accumulation / global displacement in space
and compares the results against:
  - The traditional analytical method (Madgwick + pivot heuristic + kinematic chain)
  - The optical ground truth (ArUco with global displacement)

It also scores TCN Lite, TTL Lite and the Transformer on the same test trials. Called once
per seed slot by revision/eval_seeds3d.py (Table III); its log is parsed by
reproducibility/aggregate_seeds.py.
"""

import json
import random
import argparse
from pathlib import Path

import numpy as np

import torch

# Import the existing models and utilities
from models.nn_pivot_classifier import GaitStaticPivotNet
from models.nn_static_pivot import (
    GaitStaticNet,
    GaitStaticDataset,
    discover_captures,
    prepare_static_capture,
    JOINT_NAMES,
    N_JOINTS,
    N_COORDS,
)
from process_all import process_files, analytical_cfg
from models.nn_transformer_multitask import (
    GaitMultiTaskNet,
    predict_full_sequence_multitask as predict_trans,
)
from models.nn_tcn_lite import (
    GaitMultiTaskNetTCN,
    predict_full_sequence_multitask as predict_tcn,
)
from models.nn_ttl_lite import (
    GaitMultiTaskNetTTLLite,
    predict_full_sequence_multitask as predict_ttl,
)
from multiprocessing import Pool
from functools import partial

BONE_NORM = GaitStaticDataset.BONE_NORM

# ═══════════════════════════════════════════════════════════════════════
#  CONFIGURATION AND PATHS
# ═══════════════════════════════════════════════════════════════════════

DATASET_PATH = Path("DataSet")  # default: DataSet/ in the repository root (override with --dataset)
PIVOT_CKPT_PATH = Path(
    "nn-results/pivot_classifier/checkpoints/best_pivot_classifier.pt"
)
POSE_CKPT_PATH = Path("nn-results/static_pivot/checkpoints/best_static_model.pt")
TCN_CKPT_PATH = Path("nn-results/tcn_lite/checkpoints/best_tcn_lite.pt")
TTL_CKPT_PATH = Path("nn-results/ttl_lite/checkpoints/best_ttl_lite.pt")
TRANS_CKPT_PATH = Path(
    "nn-results/transformer_multitask/checkpoints/best_multitask_model_trans.pt"
)
TCN_STATS_PATH = Path("nn-results/tcn_lite/checkpoints/norm_stats.json")
TTL_STATS_PATH = Path("nn-results/ttl_lite/checkpoints/norm_stats.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Window with which the current checkpoints were trained (verified with their norm_stats
# and val_loss); used only if the checkpoint does not store its own configuration.
DEFAULT_TRAIN_WINDOW_SIZE = 25


# ═══════════════════════════════════════════════════════════════════════
#  GLOBAL DISPLACEMENT ACCUMULATION
# ═══════════════════════════════════════════════════════════════════════


def accumulate_global_trajectory(
    rel_poses: np.ndarray, pivot_flags: np.ndarray, init_pivot_pos: np.ndarray
) -> np.ndarray:
    """
    Accumulate the relative poses through 3D space following the pivot-foot changes.
    rel_poses: [N, 18] (6 joints x 3 coords relative to the pivot)
    pivot_flags: [N] (1.0 = right, 0.0 = left)
    init_pivot_pos: [3] Initial global position of the initial pivot foot.
    """
    N = len(rel_poses)
    global_poses = np.zeros((N, N_JOINTS * N_COORDS), dtype=np.float64)

    # Joint order: 0:hip_r, 1:hip_l, 2:knee_r, 3:knee_l, 4:ankle_r, 5:ankle_l
    curr_pivot_world = init_pivot_pos.copy()

    for i in range(N):
        curr_pivot_is_right = pivot_flags[i] >= 0.5
        active_pivot_idx = 4 if curr_pivot_is_right else 5  # 4=ankle_r, 5=ankle_l

        if i > 0:
            prev_pivot_is_right = pivot_flags[i - 1] >= 0.5
            if curr_pivot_is_right != prev_pivot_is_right:
                # The pivot changed at frame i.
                # The new global pivot position is where it landed at frame i-1
                new_pivot_joint_idx = 4 if curr_pivot_is_right else 5
                curr_pivot_world = global_poses[
                    i - 1, new_pivot_joint_idx * 3 : (new_pivot_joint_idx + 1) * 3
                ].copy()

        active_pivot_rel = rel_poses[
            i, active_pivot_idx * 3 : (active_pivot_idx + 1) * 3
        ]

        for j in range(N_JOINTS):
            j_rel = rel_poses[i, j * 3 : (j + 1) * 3]
            j_global = j_rel - active_pivot_rel + curr_pivot_world
            global_poses[i, j * 3 : (j + 1) * 3] = j_global

    return global_poses


def get_ground_truth_global_trajectory(
    mcd_path: str, aruco_path: str, cap: dict
) -> np.ndarray | None:
    """Global 3D trajectory of the six joints from the optical reference: the joint centres
    of revision/gt3d.py, built from the ArUco marker poses ([n, 18], on the IMU timestamps)."""
    from revision.gt3d import build_gt3d

    g3 = build_gt3d(mcd_path, aruco_path)["gt"]
    return g3.reshape(len(g3), -1)


# ═══════════════════════════════════════════════════════════════════════
#  METRICS AND ERROR COMPUTATION
# ═══════════════════════════════════════════════════════════════════════


def compute_mpjpe(
    predictions: np.ndarray, targets: np.ndarray, percentile: float = 95.0
) -> dict[str, float]:
    """Mean Per Joint Position Error in metres (evaluated over the given percentile, e.g. 95%)."""
    pred = predictions.reshape(-1, N_JOINTS, N_COORDS)
    tgt = targets.reshape(-1, N_JOINTS, N_COORDS)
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


def compute_mae(
    predictions: np.ndarray, targets: np.ndarray, percentile: float = 95.0
) -> dict[str, float]:
    """
    Mean Absolute Error per joint, evaluated per Cartesian component (X, Y, Z)
    in metres over the given percentile (e.g. 95%).
    """
    pred = predictions.reshape(-1, N_JOINTS, N_COORDS)
    tgt = targets.reshape(-1, N_JOINTS, N_COORDS)
    abs_diff = np.abs(pred - tgt)
    result = {}
    for j, name in enumerate(JOINT_NAMES):
        err = abs_diff[:, j, :].flatten()
        if percentile is not None and percentile < 100.0:
            threshold = np.percentile(err, percentile)
            err = err[err <= threshold]
        result[name] = float(np.mean(err))
    result["mean"] = float(np.mean([result[name] for name in JOINT_NAMES]))
    return result


def compute_rmse(
    predictions: np.ndarray, targets: np.ndarray, percentile: float = 95.0
) -> dict[str, float]:
    """
    Root Mean Squared Error per joint, evaluated per Cartesian component (X, Y, Z)
    in metres over the given percentile (e.g. 95%).
    """
    pred = predictions.reshape(-1, N_JOINTS, N_COORDS)
    tgt = targets.reshape(-1, N_JOINTS, N_COORDS)
    sq_diff = (pred - tgt) ** 2
    result = {}
    for j, name in enumerate(JOINT_NAMES):
        err = sq_diff[:, j, :].flatten()
        if percentile is not None and percentile < 100.0:
            threshold = np.percentile(err, percentile)
            err = err[err <= threshold]
        result[name] = float(np.sqrt(np.mean(err)))
    result["mean"] = float(np.mean([result[name] for name in JOINT_NAMES]))
    return result


# ═══════════════════════════════════════════════════════════════════════
#  NEURAL MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════


def with_arch(ckpt: dict, kwargs: dict) -> dict:
    """Constructor kwargs inferred from the weights, overridden by the architecture-search
    overrides stored in the checkpoint (config["arch"], env GAIT_ARCH at training time)."""
    return {**kwargs, **((ckpt.get("config") or {}).get("arch") or {})}


def resolve_window_size(cli_value, ckpt: dict, label: str) -> int:
    """Inference window: CLI > checkpoint config > DEFAULT_TRAIN_WINDOW_SIZE."""
    config = ckpt.get("config") or {}
    if cli_value is not None:
        ws = cli_value
        if "window_size" in config and config["window_size"] != cli_value:
            print(
                f"  WARNING: {label}: window {cli_value} differs from the training one "
                f"({config['window_size']})"
            )
    else:
        ws = config.get("window_size", DEFAULT_TRAIN_WINDOW_SIZE)
    print(f"  {label}: inference window = {ws}")
    return ws


def check_gt_mode(ckpt: dict, label: str) -> None:
    """The checkpoint must have been trained on the 3D reference of the paper."""
    trained = (ckpt.get("config") or {}).get("gt_mode")
    if trained != "3d":
        raise SystemExit(f"{label}: checkpoint not trained on the 3D reference of the paper (gt_mode={trained!r})")


def load_pivot_model(ckpt_path: Path):
    """Load the PivotNet model and its normalization statistics."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"PivotNet checkpoint not found at: {ckpt_path}"
        )
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    check_gt_mode(checkpoint, str(ckpt_path))

    state_dict = checkpoint["model_state_dict"]
    w0_shape = state_dict["net.0.weight"].shape
    w4_shape = state_dict["net.4.weight"].shape
    w8_shape = state_dict["net.8.weight"].shape

    hidden_layers = [w0_shape[0], w4_shape[0], w8_shape[0]]
    print(f"  Loading PivotNet with hidden layers: {hidden_layers}")

    model = GaitStaticPivotNet(hidden_layers=hidden_layers).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    norm_stats = checkpoint["norm_stats"]
    return model, norm_stats


def load_pose_model(ckpt_path: Path):
    """Load the GaitStaticNet model (pose reconstruction)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"GaitStaticNet checkpoint not found at: {ckpt_path}"
        )
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    check_gt_mode(checkpoint, str(ckpt_path))

    state_dict = checkpoint["model_state_dict"]
    w0_shape = state_dict["net.0.weight"].shape
    w4_shape = state_dict["net.4.weight"].shape
    w8_shape = state_dict["net.8.weight"].shape

    hidden_layers = [w0_shape[0], w4_shape[0], w8_shape[0]]
    print(f"  Loading PoseNet with hidden layers: {hidden_layers}")

    model = GaitStaticNet(hidden_layers=hidden_layers).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()

    norm_stats = checkpoint["norm_stats"]
    return model, norm_stats


# ═══════════════════════════════════════════════════════════════════════
#  MAIN PROGRAM
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruction evaluation with global displacement"
    )
    parser.add_argument(
        "--dataset", type=str, default=str(DATASET_PATH), help="Path to the dataset"
    )
    parser.add_argument(
        "--data-split",
        type=str,
        default="data_split.json",
        help="Path to the JSON file with the subject split (default: data_split.json)",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=95.0,
        help="Cut-off percentile for clean metric computation (default: 95.0)",
    )
    parser.add_argument(
        "--window-size-tcn",
        type=int,
        default=None,
        help="Window size for TCN Lite (default: the one stored in the checkpoint, or 25)",
    )
    parser.add_argument(
        "--window-size-ttl",
        type=int,
        default=None,
        help="Window size for TTL Lite (default: the one stored in the checkpoint, or 25)",
    )
    parser.add_argument(
        "--window-size-trans",
        type=int,
        default=None,
        help="Window size for the Transformer (default: the one stored in the checkpoint, or 25)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("═" * 80)
    print("  RECONSTRUCTION AND COMPARISON WITH 3D GLOBAL DISPLACEMENT")
    print("  (PivotNet + PoseNet + step accumulation vs analytical vs real ArUco)")
    print("═" * 80)

    # 1. Load the trained models
    print("\n  Loading the trained neural networks...")
    pivot_model, norm_stats_pivot = load_pivot_model(PIVOT_CKPT_PATH)
    pose_model, norm_stats_pose = load_pose_model(POSE_CKPT_PATH)

    # TCN Lite — load the checkpoint and normalization statistics
    tcn_ckpt_path = TCN_CKPT_PATH

    ckpt_tcn = torch.load(tcn_ckpt_path, map_location=DEVICE, weights_only=False)
    check_gt_mode(ckpt_tcn, "TCN")
    state_tcn = (
        ckpt_tcn["model_state_dict"] if "model_state_dict" in ckpt_tcn else ckpt_tcn
    )

    if "norm_stats" in ckpt_tcn and ckpt_tcn["norm_stats"] is not None:
        norm_stats_tcn = ckpt_tcn["norm_stats"]
    elif (tcn_ckpt_path.parent / "norm_stats.json").exists():
        with open(tcn_ckpt_path.parent / "norm_stats.json", "r") as f:
            norm_stats_tcn = json.load(f)
    elif TCN_STATS_PATH.exists():
        with open(TCN_STATS_PATH, "r") as f:
            norm_stats_tcn = json.load(f)
    else:
        raise FileNotFoundError(
            f"No normalization statistics found for TCN"
        )

    for k in ["mean", "std"]:
        if isinstance(norm_stats_tcn.get(k), list):
            norm_stats_tcn[k] = np.array(norm_stats_tcn[k], dtype=np.float32)
        elif isinstance(norm_stats_tcn.get(k), torch.Tensor):
            norm_stats_tcn[k] = norm_stats_tcn[k].cpu().numpy().astype(np.float32)

    in_dim_tcn = (
        state_tcn["input_proj.0.weight"].shape[1]
        if "input_proj.0.weight" in state_tcn
        else 28
    )
    num_tcn = sum(
        1
        for k in state_tcn
        if k.startswith("tcn_blocks.") and k.endswith(".conv.weight")
    )
    tcn_ch = [state_tcn[f"tcn_blocks.{i}.conv.weight"].shape[0] for i in range(num_tcn)]
    tcn_k = [state_tcn[f"tcn_blocks.{i}.conv.weight"].shape[2] for i in range(num_tcn)]
    tcn_d = (ckpt_tcn.get("config") or {}).get(
        "tcn_dilations", [2**i for i in range(num_tcn)]
    )
    head_h_tcn = (
        state_tcn["pose_head.1.weight"].shape[0]
        if "pose_head.1.weight" in state_tcn
        else 48
    )
    print(
        f"  Loading TCN Lite from {tcn_ckpt_path.name} with channels={tcn_ch}, kernels={tcn_k}"
    )
    tcn_model = GaitMultiTaskNetTCN(**with_arch(ckpt_tcn, dict(
        input_dim=in_dim_tcn,
        tcn_channels=tcn_ch,
        tcn_kernel_sizes=tcn_k,
        tcn_dilations=tcn_d,
        head_hidden_dim=head_h_tcn,
    ))).to(DEVICE)
    tcn_model.load_state_dict(state_tcn)
    tcn_model.eval()

    # TTL Lite — infer the architecture from the checkpoint
    ckpt_ttl = torch.load(TTL_CKPT_PATH, map_location=DEVICE, weights_only=False)
    check_gt_mode(ckpt_ttl, "TTL")
    state_ttl = (
        ckpt_ttl["model_state_dict"] if "model_state_dict" in ckpt_ttl else ckpt_ttl
    )
    in_dim_ttl = (
        state_ttl["input_proj.0.weight"].shape[1]
        if "input_proj.0.weight" in state_ttl
        else 28
    )
    num_ttl = sum(
        1
        for k in state_ttl
        if k.startswith("tcn_blocks.") and k.endswith(".conv.weight")
    )
    ttl_ch = [state_ttl[f"tcn_blocks.{i}.conv.weight"].shape[0] for i in range(num_ttl)]
    ttl_k = [state_ttl[f"tcn_blocks.{i}.conv.weight"].shape[2] for i in range(num_ttl)]
    ttl_d = (ckpt_ttl.get("config") or {}).get(
        "tcn_dilations", [2**i for i in range(num_ttl)]
    )
    lstm_h_ttl = state_ttl["lstm.weight_hh_l0"].shape[1]
    lstm_l_ttl = sum(
        1 for k in state_ttl if k.startswith("lstm.weight_ih_l") and "reverse" not in k
    )
    attn_l_ttl = sum(
        1
        for k in state_ttl
        if k.startswith("attention.layers.") and k.endswith(".norm1.weight")
    )
    head_h_ttl = state_ttl["pose_head.1.weight"].shape[0]
    print(
        f"  Loading TTL Lite with TCN={ttl_ch}, LSTM_H={lstm_h_ttl}, "
        f"LSTM_L={lstm_l_ttl}, Attn_L={attn_l_ttl}"
    )
    ttl_model = GaitMultiTaskNetTTLLite(**with_arch(ckpt_ttl, dict(
        input_dim=in_dim_ttl,
        tcn_channels=ttl_ch,
        tcn_kernel_sizes=ttl_k,
        tcn_dilations=ttl_d,
        lstm_hidden=lstm_h_ttl,
        lstm_layers=lstm_l_ttl,
        n_heads=(ckpt_ttl.get("config") or {}).get("n_heads", 2),
        n_attn_layers=attn_l_ttl,
        head_hidden_dim=head_h_ttl,
    ))).to(DEVICE)
    ttl_model.load_state_dict(state_ttl)
    ttl_model.eval()

    if "norm_stats" in ckpt_ttl:
        norm_stats_ttl = ckpt_ttl["norm_stats"]
    elif TTL_STATS_PATH.exists():
        with open(TTL_STATS_PATH, "r") as f:
            norm_stats_ttl = json.load(f)
    else:
        norm_stats_ttl = norm_stats_tcn

    # Multi-task Transformer — infer the full architecture from the checkpoint
    ckpt_trans = torch.load(TRANS_CKPT_PATH, map_location=DEVICE, weights_only=False)
    check_gt_mode(ckpt_trans, "Transformer")
    state_trans = (
        ckpt_trans["model_state_dict"]
        if "model_state_dict" in ckpt_trans
        else ckpt_trans
    )
    in_dim_trans = (
        state_trans["input_proj.0.weight"].shape[1]
        if "input_proj.0.weight" in state_trans
        else 28
    )
    # Infer the architecture hyperparameters from the checkpoint weights
    cnn_ch_trans = []
    for i in range(10):
        key = f"cnn_blocks.{i}.conv.weight"
        if key in state_trans:
            cnn_ch_trans.append(state_trans[key].shape[0])
        else:
            break
    lstm_hidden_trans = state_trans["lstm.weight_hh_l0"].shape[1] if "lstm.weight_hh_l0" in state_trans else None
    lstm_layers_trans = sum(
        1
        for k in state_trans
        if k.startswith("lstm.weight_ih_l") and "reverse" not in k
    )
    n_attn_layers_trans = sum(
        1
        for k in state_trans
        if k.startswith("attention.layers.") and k.endswith(".norm1.weight")
    )
    print(
        f"  Loading Transformer with CNN={cnn_ch_trans}, LSTM_H={lstm_hidden_trans}, "
        f"LSTM_L={lstm_layers_trans}, Attn_L={n_attn_layers_trans}"
    )
    trans_kw = dict(
        input_dim=in_dim_trans,
        cnn_channels=cnn_ch_trans,
        lstm_hidden=lstm_hidden_trans,
        lstm_layers=lstm_layers_trans,
        n_heads=(ckpt_trans.get("config") or {}).get("n_heads", 12),
        n_attn_layers=n_attn_layers_trans,
    )
    if lstm_hidden_trans is None:  # lstm_layers = 0: hidden size from the arch overrides
        trans_kw.pop("lstm_hidden")
    trans_model = GaitMultiTaskNet(**with_arch(ckpt_trans, trans_kw)).to(DEVICE)
    trans_model.load_state_dict(state_trans)
    trans_model.eval()

    if "norm_stats" in ckpt_trans:
        norm_stats_trans = ckpt_trans["norm_stats"]
    else:
        norm_stats_trans = norm_stats_tcn

    args.window_size_tcn = resolve_window_size(args.window_size_tcn, ckpt_tcn, "TCN Lite")
    args.window_size_ttl = resolve_window_size(args.window_size_ttl, ckpt_ttl, "TTL Lite")
    args.window_size_trans = resolve_window_size(
        args.window_size_trans, ckpt_trans, "Transformer"
    )

    # 2. Discover the dataset and split it by subject
    print("\n  Discovering captures and preparing the test set...")
    dataset_path = Path(args.dataset)
    captures_info = discover_captures(dataset_path)

    subjects_data = {}
    file_paths_by_subject = {}

    for mcd_path, aruco_path, subj in captures_info:
        cap = prepare_static_capture(mcd_path, aruco_path)
        if cap is not None:
            if subj not in subjects_data:
                subjects_data[subj] = []
                file_paths_by_subject[subj] = []
            subjects_data[subj].append(cap)
            file_paths_by_subject[subj].append((mcd_path, aruco_path))

    # Load the split from file
    split_path = Path(args.data_split)
    with open(split_path, "r") as f:
        split = json.load(f)
    test_subjs = [
        str(s) for s in split.get("test_subjects", []) if str(s) in subjects_data
    ]
    print(f"    Test subjects (from {split_path}): {test_subjs}")

    print(f"    Test subjects ({len(test_subjs)}): {test_subjs}")

    # Pre-compute the analytical method in parallel for all the test files
    all_test_files = []
    for subj in test_subjs:
        all_test_files.extend(file_paths_by_subject[subj])

    print(
        f"\n  Running the analytical method in parallel ({len(all_test_files)} captures)..."
    )
    process_func = partial(
        process_files,
        **analytical_cfg(),
    )
    with Pool() as pool:
        ana_results_list = pool.map(process_func, all_test_files)

    ana_results_dict = {f: res for f, res in zip(all_test_files, ana_results_list)}

    # 3. Global reconstruction inference with displacement
    all_nn_global_preds = []
    all_oracle_global_preds = []
    all_tcn_global_preds = []
    all_ttl_global_preds = []
    all_trans_global_preds = []
    all_ana_global_preds = []
    all_gt_global_targets = []  # GT for P+P, Oracle (use all captures)
    all_gt_tcn_targets = []  # GT aligned with the TCN mask
    all_gt_ttl_targets = []  # GT aligned with the TTL mask
    all_gt_trans_targets = []  # GT aligned with the Transformer mask
    all_gt_ana_targets = []  # GT aligned with the analytical method
    all_pivot_acc_nn = []

    # Lists for metrics in relative space (pelvis=[0,0,0])
    all_tcn_rel_preds = []
    all_ttl_rel_preds = []
    all_trans_rel_preds = []
    all_nn_rel_preds = []
    all_oracle_rel_preds = []
    all_ana_rel_preds = []
    all_gt_rel_targets = []  # Relative GT for P+P/Oracle
    all_gt_tcn_rel_targets = []
    all_gt_ttl_rel_targets = []
    all_gt_trans_rel_targets = []
    all_gt_ana_rel_targets = []

    print("\n  Running inference with displacement accumulation...")

    for subj in test_subjs:
        for cap, (mcd_path, aruco_path) in zip(
            subjects_data[subj], file_paths_by_subject[subj]
        ):
            sensor_raw = cap["sensor_data"].astype(np.float32)
            gt_rel_pose = cap["gt_relative"]
            gt_pivot = cap["pivot_flag"]
            cap_len = len(gt_rel_pose)

            # --- Step 1: global ground truth with real displacement ---
            gt_global = get_ground_truth_global_trajectory(mcd_path, aruco_path, cap)
            if gt_global is None or len(gt_global) != cap_len:
                continue

            # --- Step 2: PivotNet normalization and inference ---
            sensor_norm_pivot = (
                sensor_raw - norm_stats_pivot["mean"]
            ) / norm_stats_pivot["std"]
            sensor_norm_pose = (sensor_raw - norm_stats_pose["mean"]) / norm_stats_pose[
                "std"
            ]

            anthro = np.array(
                [
                    cap["femur_length"] / BONE_NORM,
                    cap["tibia_length"] / BONE_NORM,
                    cap["hip_width"] / BONE_NORM,
                    1.0 if cap["direction"] == "R" else 0.0,
                ],
                dtype=np.float32,
            )
            anthro_broadcast = np.tile(anthro, (cap_len, 1))

            x_pivot = np.concatenate([sensor_norm_pivot, anthro_broadcast], axis=1)
            x_pivot_tensor = torch.from_numpy(x_pivot).to(DEVICE)
            with torch.no_grad():
                pivot_logits = pivot_model(x_pivot_tensor)
                pivot_probs = torch.sigmoid(pivot_logits).cpu().numpy().flatten()

            pred_pivot_flag = (pivot_probs >= 0.5).astype(np.float32).reshape(-1, 1)

            acc_pivot = np.mean(
                (pred_pivot_flag.flatten() == gt_pivot.flatten()).astype(np.float32)
            )
            all_pivot_acc_nn.append(acc_pivot)

            # --- Step 3: relative pose inference (PoseNet) ---
            x_pose_nn = np.concatenate(
                [sensor_norm_pose, anthro_broadcast, pred_pivot_flag], axis=1
            )
            x_pose_nn_tensor = torch.from_numpy(x_pose_nn).to(DEVICE)
            with torch.no_grad():
                pred_rel_pose_nn = pose_model(x_pose_nn_tensor).cpu().numpy()

            # NOTE: Static and Oracle use accumulate_global_trajectory (step-by-step
            # pivot accumulation), which is prone to cumulative drift.
            # In contrast, TCN/TTL/Trans directly predict the global hip
            # displacement, avoiding drift. This explains why the Oracle
            # can be worse than TCN even though it uses the perfect GT pivot.

            # Oracle with the GT pivot
            gt_pivot_broadcast = gt_pivot.reshape(-1, 1).astype(np.float32)
            x_pose_oracle = np.concatenate(
                [sensor_norm_pose, anthro_broadcast, gt_pivot_broadcast], axis=1
            )
            x_pose_oracle_tensor = torch.from_numpy(x_pose_oracle).to(DEVICE)
            with torch.no_grad():
                pred_rel_pose_oracle = pose_model(x_pose_oracle_tensor).cpu().numpy()

            # --- Step 4: global displacement accumulation for the neural network ---
            # Determine the initial pivot-foot position from the GT
            init_pivot_is_right = pred_pivot_flag[0, 0] == 1.0
            init_pivot_idx = 4 if init_pivot_is_right else 5
            init_pivot_pos = gt_global[0, init_pivot_idx * 3 : (init_pivot_idx + 1) * 3]

            pred_global_nn = accumulate_global_trajectory(
                pred_rel_pose_nn, pred_pivot_flag.flatten(), init_pivot_pos
            )

            init_oracle_is_right = gt_pivot[0] == 1.0
            init_oracle_idx = 4 if init_oracle_is_right else 5
            init_oracle_pos = gt_global[
                0, init_oracle_idx * 3 : (init_oracle_idx + 1) * 3
            ]
            pred_global_oracle = accumulate_global_trajectory(
                pred_rel_pose_oracle, gt_pivot.flatten(), init_oracle_pos
            )

            # --- Step 5: global reconstruction of the analytical method ---
            first_valid = cap.get("first_valid", 0)
            ana_res = ana_results_dict.get((mcd_path, aruco_path))
            ana_global = None
            ana_rel_pose = None
            if ana_res is not None:
                _, _, rec, _, _, _, _ = ana_res
                if len(rec["hip_r"]) >= (first_valid + cap_len):
                    hip_center = (rec["hip_r"] + rec["hip_l"]) / 2.0
                    ana_hip = hip_center[first_valid : first_valid + cap_len]
                    gt_hip_all = (gt_global[:, 0:3] + gt_global[:, 3:6]) / 2.0
                    ana_offset = (
                        (gt_hip_all[0] - ana_hip[0])
                        if len(ana_hip) > 0
                        else np.zeros(3)
                    )
                    ana_global = np.zeros((cap_len, N_JOINTS * N_COORDS))
                    ana_rel_pose = np.zeros((cap_len, N_JOINTS * N_COORDS))
                    for j_idx, j_name in enumerate(JOINT_NAMES):
                        ana_global[:, j_idx * 3 : (j_idx + 1) * 3] = (
                            rec[j_name][first_valid : first_valid + cap_len]
                            + ana_offset
                        )
                        ana_rel_pose[:, j_idx * 3 : (j_idx + 1) * 3] = (
                            rec[j_name] - hip_center
                        )[first_valid : first_valid + cap_len]

            # --- Step 6: sequential reconstruction (TCN, TTL and Transformer) ---
            anthro_4d = np.array(
                [
                    cap["femur_length"] / BONE_NORM,
                    cap["tibia_length"] / BONE_NORM,
                    cap["hip_width"] / BONE_NORM,
                    1.0 if cap["direction"] == "R" else 0.0,
                ],
                dtype=np.float32,
            )
            anthro_3d = np.array(
                [
                    cap["femur_length"] / BONE_NORM,
                    cap["tibia_length"] / BONE_NORM,
                    1.0 if cap["direction"] == "R" else 0.0,
                ],
                dtype=np.float32,
            )

            anthro_tcn = anthro_4d if in_dim_tcn == 28 else anthro_3d
            anthro_ttl = anthro_4d if in_dim_ttl == 28 else anthro_3d
            anthro_trans = anthro_4d if in_dim_trans == 28 else anthro_3d

            # Initial pelvic centre in camera space (mean of both hips)
            gt_pelvis_0 = np.expand_dims(
                (gt_global[0, 0:3] + gt_global[0, 3:6]) / 2.0, axis=0
            )

            pred_pose_tcn, _, pred_hip_global_tcn, valid_tcn = predict_tcn(
                tcn_model,
                sensor_raw,
                anthro_tcn,
                norm_stats_tcn,
                window_size=args.window_size_tcn,
                initial_hip=gt_pelvis_0,
            )
            pred_pose_ttl, _, pred_hip_global_ttl, valid_ttl = predict_ttl(
                ttl_model,
                sensor_raw,
                anthro_ttl,
                norm_stats_ttl,
                window_size=args.window_size_ttl,
                initial_hip=gt_pelvis_0,
            )

            pred_pose_trans, _, pred_hip_global_trans, valid_trans = predict_trans(
                trans_model,
                sensor_raw,
                anthro_trans,
                norm_stats_trans,
                window_size=args.window_size_trans,
                initial_hip=gt_pelvis_0,
            )

            tcn_global = np.zeros_like(pred_pose_tcn)
            ttl_global = np.zeros_like(pred_pose_ttl)
            trans_global = np.zeros_like(pred_pose_trans)
            for j in range(N_JOINTS):
                tcn_global[:, j * 3 : (j + 1) * 3] = (
                    pred_pose_tcn[:, j * 3 : (j + 1) * 3] + pred_hip_global_tcn
                )
                ttl_global[:, j * 3 : (j + 1) * 3] = (
                    pred_pose_ttl[:, j * 3 : (j + 1) * 3] + pred_hip_global_ttl
                )
                trans_global[:, j * 3 : (j + 1) * 3] = (
                    pred_pose_trans[:, j * 3 : (j + 1) * 3] + pred_hip_global_trans
                )

            # --- Accumulation with independent masks per model ---
            # P+P and Oracle use all frames (no sliding window)
            all_nn_global_preds.append(pred_global_nn)
            all_oracle_global_preds.append(pred_global_oracle)
            all_gt_global_targets.append(gt_global)

            # TCN: its own mask
            if np.any(valid_tcn):
                all_tcn_global_preds.append(tcn_global[valid_tcn])
                all_gt_tcn_targets.append(gt_global[valid_tcn])

            # TTL: its own mask
            if np.any(valid_ttl):
                all_ttl_global_preds.append(ttl_global[valid_ttl])
                all_gt_ttl_targets.append(gt_global[valid_ttl])

            # Transformer: its own mask
            if np.any(valid_trans):
                all_trans_global_preds.append(trans_global[valid_trans])
                all_gt_trans_targets.append(gt_global[valid_trans])

            # Analytical: accumulates GT only when the analytical output is available
            if ana_global is not None:
                all_ana_global_preds.append(ana_global)
                all_gt_ana_targets.append(gt_global)

            # --- Relative pose accumulation (pelvis at [0,0,0]) ---
            # Ground truth relative to the pelvic centre (hips)
            gt_pelvis = (gt_global[:, 0:3] + gt_global[:, 3:6]) / 2.0
            gt_rel_pelvis = np.zeros_like(gt_global)
            for j in range(N_JOINTS):
                gt_rel_pelvis[:, j * 3 : (j + 1) * 3] = (
                    gt_global[:, j * 3 : (j + 1) * 3] - gt_pelvis
                )

            # Static network and Oracle: transform from pivot-relative to pelvis-relative
            nn_hip_center = (pred_rel_pose_nn[:, 0:3] + pred_rel_pose_nn[:, 3:6]) / 2.0
            pred_rel_pelvis_nn = np.zeros_like(pred_rel_pose_nn)
            for j in range(N_JOINTS):
                pred_rel_pelvis_nn[:, j * 3 : (j + 1) * 3] = (
                    pred_rel_pose_nn[:, j * 3 : (j + 1) * 3] - nn_hip_center
                )

            oracle_hip_center = (
                pred_rel_pose_oracle[:, 0:3] + pred_rel_pose_oracle[:, 3:6]
            ) / 2.0
            pred_rel_pelvis_oracle = np.zeros_like(pred_rel_pose_oracle)
            for j in range(N_JOINTS):
                pred_rel_pelvis_oracle[:, j * 3 : (j + 1) * 3] = (
                    pred_rel_pose_oracle[:, j * 3 : (j + 1) * 3] - oracle_hip_center
                )

            all_nn_rel_preds.append(pred_rel_pelvis_nn)
            all_oracle_rel_preds.append(pred_rel_pelvis_oracle)
            all_gt_rel_targets.append(gt_rel_pelvis)

            # Sequential models (TCN, TTL, Transformer) are already pelvis-centred
            if np.any(valid_tcn):
                all_tcn_rel_preds.append(pred_pose_tcn[valid_tcn])
                all_gt_tcn_rel_targets.append(gt_rel_pelvis[valid_tcn])
            if np.any(valid_ttl):
                all_ttl_rel_preds.append(pred_pose_ttl[valid_ttl])
                all_gt_ttl_rel_targets.append(gt_rel_pelvis[valid_ttl])
            if np.any(valid_trans):
                all_trans_rel_preds.append(pred_pose_trans[valid_trans])
                all_gt_trans_rel_targets.append(gt_rel_pelvis[valid_trans])

            # The analytical method is already pelvis-centred (rec[j_name] - hip_center)
            if ana_global is not None and ana_rel_pose is not None:
                all_ana_rel_preds.append(ana_rel_pose)
                all_gt_ana_rel_targets.append(gt_rel_pelvis)

    if len(all_nn_global_preds) == 0:
        print("  [ERROR] The global inference did not complete.")
        return

    # 4. Consolidate and compute the metrics
    nn_global_all = np.concatenate(all_nn_global_preds, axis=0)
    oracle_global_all = np.concatenate(all_oracle_global_preds, axis=0)
    gt_global_all = np.concatenate(all_gt_global_targets, axis=0)

    # Each sequential model uses its own aligned GT
    tcn_global_all = (
        np.concatenate(all_tcn_global_preds, axis=0)
        if all_tcn_global_preds
        else np.array([])
    )
    gt_tcn_all = (
        np.concatenate(all_gt_tcn_targets, axis=0)
        if all_gt_tcn_targets
        else np.array([])
    )
    ttl_global_all = (
        np.concatenate(all_ttl_global_preds, axis=0)
        if all_ttl_global_preds
        else np.array([])
    )
    gt_ttl_all = (
        np.concatenate(all_gt_ttl_targets, axis=0)
        if all_gt_ttl_targets
        else np.array([])
    )
    trans_global_all = (
        np.concatenate(all_trans_global_preds, axis=0)
        if all_trans_global_preds
        else np.array([])
    )
    gt_trans_all = (
        np.concatenate(all_gt_trans_targets, axis=0)
        if all_gt_trans_targets
        else np.array([])
    )

    pct = args.percentile
    pct_str = f" ({pct:.0f}th percentile)" if pct < 100.0 else ""

    print(
        f"\n  Frames evaluated: P+P/Oracle={len(nn_global_all)}, TCN={len(tcn_global_all)}, TTL={len(ttl_global_all)}, Trans={len(trans_global_all)}, Ana={len(np.concatenate(all_ana_global_preds, axis=0)) if len(all_ana_global_preds) > 0 else 0}"
    )

    mpjpe_nn_global = compute_mpjpe(nn_global_all, gt_global_all, percentile=pct)
    mae_nn_global = compute_mae(nn_global_all, gt_global_all, percentile=pct)
    rmse_nn_global = compute_rmse(nn_global_all, gt_global_all, percentile=pct)

    mpjpe_oracle_global = compute_mpjpe(
        oracle_global_all, gt_global_all, percentile=pct
    )
    mae_oracle_global = compute_mae(oracle_global_all, gt_global_all, percentile=pct)
    rmse_oracle_global = compute_rmse(oracle_global_all, gt_global_all, percentile=pct)

    mpjpe_tcn_global = (
        compute_mpjpe(tcn_global_all, gt_tcn_all, percentile=pct)
        if len(tcn_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    mae_tcn_global = (
        compute_mae(tcn_global_all, gt_tcn_all, percentile=pct)
        if len(tcn_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    rmse_tcn_global = (
        compute_rmse(tcn_global_all, gt_tcn_all, percentile=pct)
        if len(tcn_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )

    mpjpe_ttl_global = (
        compute_mpjpe(ttl_global_all, gt_ttl_all, percentile=pct)
        if len(ttl_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    mae_ttl_global = (
        compute_mae(ttl_global_all, gt_ttl_all, percentile=pct)
        if len(ttl_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    rmse_ttl_global = (
        compute_rmse(ttl_global_all, gt_ttl_all, percentile=pct)
        if len(ttl_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )

    mpjpe_trans_global = (
        compute_mpjpe(trans_global_all, gt_trans_all, percentile=pct)
        if len(trans_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    mae_trans_global = (
        compute_mae(trans_global_all, gt_trans_all, percentile=pct)
        if len(trans_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    rmse_trans_global = (
        compute_rmse(trans_global_all, gt_trans_all, percentile=pct)
        if len(trans_global_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )

    has_ana = len(all_ana_global_preds) > 0
    if has_ana:
        ana_global_all = np.concatenate(all_ana_global_preds, axis=0)
        gt_ana_all = np.concatenate(all_gt_ana_targets, axis=0)
        mpjpe_ana_global = compute_mpjpe(ana_global_all, gt_ana_all, percentile=pct)
        mae_ana_global = compute_mae(ana_global_all, gt_ana_all, percentile=pct)
        rmse_ana_global = compute_rmse(ana_global_all, gt_ana_all, percentile=pct)

    # --- Metrics in relative space (pelvis at [0, 0, 0]) ---
    nn_rel_all = np.concatenate(all_nn_rel_preds, axis=0)
    oracle_rel_all = np.concatenate(all_oracle_rel_preds, axis=0)
    gt_rel_all = np.concatenate(all_gt_rel_targets, axis=0)

    tcn_rel_all = (
        np.concatenate(all_tcn_rel_preds, axis=0) if all_tcn_rel_preds else np.array([])
    )
    gt_tcn_rel_all = (
        np.concatenate(all_gt_tcn_rel_targets, axis=0)
        if all_gt_tcn_rel_targets
        else np.array([])
    )
    ttl_rel_all = (
        np.concatenate(all_ttl_rel_preds, axis=0) if all_ttl_rel_preds else np.array([])
    )
    gt_ttl_rel_all = (
        np.concatenate(all_gt_ttl_rel_targets, axis=0)
        if all_gt_ttl_rel_targets
        else np.array([])
    )
    trans_rel_all = (
        np.concatenate(all_trans_rel_preds, axis=0)
        if all_trans_rel_preds
        else np.array([])
    )
    gt_trans_rel_all = (
        np.concatenate(all_gt_trans_rel_targets, axis=0)
        if all_gt_trans_rel_targets
        else np.array([])
    )

    mpjpe_nn_rel = compute_mpjpe(nn_rel_all, gt_rel_all, percentile=pct)
    mpjpe_oracle_rel = compute_mpjpe(oracle_rel_all, gt_rel_all, percentile=pct)
    mpjpe_tcn_rel = (
        compute_mpjpe(tcn_rel_all, gt_tcn_rel_all, percentile=pct)
        if len(tcn_rel_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    mpjpe_ttl_rel = (
        compute_mpjpe(ttl_rel_all, gt_ttl_rel_all, percentile=pct)
        if len(ttl_rel_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )
    mpjpe_trans_rel = (
        compute_mpjpe(trans_rel_all, gt_trans_rel_all, percentile=pct)
        if len(trans_rel_all) > 0
        else {n: 0.0 for n in JOINT_NAMES + ["mean"]}
    )

    has_ana_rel = len(all_ana_rel_preds) > 0
    if has_ana_rel:
        ana_rel_all = np.concatenate(all_ana_rel_preds, axis=0)
        gt_ana_rel_all = np.concatenate(all_gt_ana_rel_targets, axis=0)
        mpjpe_ana_rel = compute_mpjpe(ana_rel_all, gt_ana_rel_all, percentile=pct)

    # --- Relative metrics table ---
    print(f"\n  METRICS IN RELATIVE SPACE (pelvis at [0, 0, 0]){pct_str}")
    print("  " + "─" * 110)
    print(
        f"     {'Joint':<14}  {'Static(P+P)':>15} {'Oracle(GT Piv)':>15}  {'TCN Lite':>15}  {'TTL Lite':>15}  {'Transformer':>15}  {'Analytical':>12}  {'Winner':>10}"
    )
    print(
        f"     {'─' * 14}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 12}  {'─' * 10}"
    )
    for name in JOINT_NAMES:
        nn_e = mpjpe_nn_rel[name]
        orc_e = mpjpe_oracle_rel[name]
        tcn_e = mpjpe_tcn_rel[name]
        ttl_e = mpjpe_ttl_rel[name]
        trans_e = mpjpe_trans_rel[name]
        ana_e = mpjpe_ana_rel[name] if has_ana_rel else float("nan")
        errors = [
            ("Static", nn_e),
            ("TCN", tcn_e),
            ("TTL", ttl_e),
            ("Trans", trans_e),
        ]
        if has_ana_rel:
            errors.append(("Analytical", ana_e))
        win = sorted(errors, key=lambda x: x[1])[0][0]
        print(
            f"     {name:<14}  {nn_e:>13.4f} m  {orc_e:>13.4f} m {tcn_e:>13.4f} m  {ttl_e:>13.4f} m  {trans_e:>13.4f} m  {ana_e:>10.4f} m  {win:>10}"
        )
    print(
        f"     {'─' * 14}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 12}  {'─' * 10}"
    )
    ana_mean_rel = mpjpe_ana_rel["mean"] if has_ana_rel else float("nan")
    mean_errors_rel = [
        ("Static", mpjpe_nn_rel["mean"]),
        ("TCN", mpjpe_tcn_rel["mean"]),
        ("TTL", mpjpe_ttl_rel["mean"]),
        ("Trans", mpjpe_trans_rel["mean"]),
    ]
    if has_ana_rel:
        mean_errors_rel.append(("Analytical", mpjpe_ana_rel["mean"]))
    win_gen_rel = sorted(mean_errors_rel, key=lambda x: x[1])[0][0]
    print(
        f"     {'GENERAL':<14}  {mpjpe_nn_rel['mean']:>13.4f} m  {mpjpe_oracle_rel['mean']:>13.4f} m  {mpjpe_tcn_rel['mean']:>13.4f} m  {mpjpe_ttl_rel['mean']:>13.4f} m  {mpjpe_trans_rel['mean']:>13.4f} m  {ana_mean_rel:>10.4f} m  {win_gen_rel:>10}"
    )

    if has_ana_rel:
        print("\n  RELATIVE IMPROVEMENTS VS ANALYTICAL — RELATIVE SPACE:")
        for model_name, mpjpe_dict in [
            ("Static (P+P)", mpjpe_nn_rel),
            ("TCN Lite", mpjpe_tcn_rel),
            ("TTL Lite", mpjpe_ttl_rel),
            ("Transformer", mpjpe_trans_rel),
        ]:
            imp = (
                (mpjpe_ana_rel["mean"] - mpjpe_dict["mean"]) / mpjpe_ana_rel["mean"]
            ) * 100
            print(f"     [{model_name}] Relative MPJPE reduction: {imp:+.2f}%")

    # 5. Print the results
    print()
    print("═" * 85)
    print(f"  RESULTS WITH 3D GLOBAL DISPLACEMENT (Test Set{pct_str})")
    print("═" * 85)
    print(
        f"  • PivotNet classification accuracy: {np.mean(all_pivot_acc_nn)*100:.2f}%"
    )
    print("  " + "─" * 80)

    def print_metric_table(
        metric_name, dict_nn, dict_tcn, dict_ttl, dict_trans, dict_orc, dict_ana
    ):
        print(f"\n  {metric_name}, global frame")
        print("  " + "─" * 110)
        print(
            f"     {'Joint':<14}  {'Static(P+P)':>15} {'Oracle(GT Piv)':>15}  {'TCN Lite':>15}  {'TTL Lite':>15}  {'Transformer':>15}  {'Analytical':>12}  {'Winner':>10}"
        )
        print(
            f"     {'─' * 14}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 12}  {'─' * 10}"
        )

        for name in JOINT_NAMES:
            nn_e = dict_nn[name]
            orc_e = dict_orc[name]
            tcn_e = dict_tcn[name]
            ttl_e = dict_ttl[name]
            trans_e = dict_trans[name]
            ana_e = dict_ana[name] if has_ana else float("nan")

            errors = [
                ("Static", nn_e),
                ("TCN", tcn_e),
                ("TTL", ttl_e),
                ("Trans", trans_e),
            ]
            if has_ana:
                errors.append(("Analytical", ana_e))
            win = sorted(errors, key=lambda x: x[1])[0][0]

            print(
                f"     {name:<14}  {nn_e:>13.4f} m  {orc_e:>13.4f} m {tcn_e:>13.4f} m  {ttl_e:>13.4f} m  {trans_e:>13.4f} m  {ana_e:>10.4f} m  {win:>10}"
            )

        print(
            f"     {'─' * 14}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 15}  {'─' * 12}  {'─' * 10}"
        )

        mean_errors = [
            ("Static", dict_nn["mean"]),
            ("TCN", dict_tcn["mean"]),
            ("TTL", dict_ttl["mean"]),
            ("Trans", dict_trans["mean"]),
        ]
        if has_ana:
            mean_errors.append(("Analytical", dict_ana["mean"]))
        win_gen = sorted(mean_errors, key=lambda x: x[1])[0][0]

        ana_mean = dict_ana["mean"] if has_ana else float("nan")

        print(
            f"     {'GENERAL':<14}  {dict_nn['mean']:>13.4f} m  {dict_orc['mean']:>13.4f} m  {dict_tcn['mean']:>13.4f} m  {dict_ttl['mean']:>13.4f} m  {dict_trans['mean']:>13.4f} m  {ana_mean:>10.4f} m  {win_gen:>10}"
        )

    print_metric_table(
        f"1) MPJPE{pct_str}",
        mpjpe_nn_global,
        mpjpe_tcn_global,
        mpjpe_ttl_global,
        mpjpe_trans_global,
        mpjpe_oracle_global,
        mpjpe_ana_global if has_ana else None,
    )
    print_metric_table(
        f"2) MAE{pct_str}",
        mae_nn_global,
        mae_tcn_global,
        mae_ttl_global,
        mae_trans_global,
        mae_oracle_global,
        mae_ana_global if has_ana else None,
    )
    print_metric_table(
        f"3) RMSE{pct_str}",
        rmse_nn_global,
        rmse_tcn_global,
        rmse_ttl_global,
        rmse_trans_global,
        rmse_oracle_global,
        rmse_ana_global if has_ana else None,
    )

    if has_ana:
        print(
            "\n  RELATIVE IMPROVEMENTS VS THE ANALYTICAL METHOD (positive values mean improvement):"
        )

        def print_improvement(model_name, mpjpe_dict, mae_dict):
            imp_mpjpe = (
                (mpjpe_ana_global["mean"] - mpjpe_dict["mean"])
                / mpjpe_ana_global["mean"]
            ) * 100
            imp_mae = (
                (mae_ana_global["mean"] - mae_dict["mean"]) / mae_ana_global["mean"]
            ) * 100
            print(f"     [{model_name}]")
            print(f"       • MPJPE error reduction: {imp_mpjpe:+.2f}%")
            print(f"       • MAE error reduction:   {imp_mae:+.2f}%\n")

        print_improvement("Static network (P+P)", mpjpe_nn_global, mae_nn_global)
        print_improvement("TCN Lite", mpjpe_tcn_global, mae_tcn_global)
        print_improvement("TTL Lite", mpjpe_ttl_global, mae_ttl_global)
        print_improvement("Transformer", mpjpe_trans_global, mae_trans_global)

    print("═" * 85)
    print()


if __name__ == "__main__":
    main()
