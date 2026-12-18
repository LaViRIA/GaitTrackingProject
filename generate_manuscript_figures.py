# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
generate_manuscript_figures.py
==============================
Generates Figs. 2-4 of the paper (IEEE style) and prints the values of Secs. IV-C, IV-D
and IV-E and of the figure captions that come from them (captured in figs.log by
reproducibility/figures.sh).
Caches evaluated trial data in 'paper_output/figures/eval_cache.pkl' for
instant regeneration of plots.

Figures produced in paper_output/figures/ (filenames vs. figure numbers of the paper;
Fig. 1 of the paper is the photograph of the device and is not produced here):
  - Fig. 2: fig3_statistical_error_distribution_en.png / .pdf
      (a) Per-trial MPJPE boxplots across joints (Analytical vs TCN Lite, 20 test trials).
      (b) Empirical Cumulative Distribution Function (ECDF) of global 3D position error.
  - Fig. 3: fig4_trajectory_and_drift_analysis_en.png / .pdf
      (a) Side (X-Z) and (b) top (X-Y) pelvic trajectory views for the best case, the test trial
        with TCN Lite's lowest pelvis endpoint error (S18_mcd-3).
      (c) Pelvis position error vs. walked distance.
  - Fig. 4: fig5_biomechanical_agreement_en.png / .pdf
      (a) Right knee flexion waveform over the first 2 s of the same trial.
      (b) Bland-Altman agreement plot along the forward (X) axis (TCN Lite vs Ground Truth).
"""

import os
import json
import pickle
import argparse
from pathlib import Path
from multiprocessing import Pool
from functools import partial

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
import torch

# Ensure writable, user-scoped matplotlib config directory
_mpl_dir = f"/tmp/matplotlib_paper_{os.getuid()}"
os.environ["MPLCONFIGDIR"] = _mpl_dir
Path(_mpl_dir).mkdir(parents=True, exist_ok=True)

# Publication styling: Clean, modern, font sizes matching the IEEE two-column template
plt.style.use(
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 12,
        "figure.dpi": 300,
        "lines.linewidth": 1.8,
        "grid.alpha": 0.35,
        "grid.linestyle": ":",
    }
)

# Color palette: distinct, accessible, professional
COLOR_GT = "#2CA02C"  # Ground truth green
COLOR_ANA = "#E66101"  # Analytical warm amber / orange
COLOR_TCN = "#5E3C99"  # TCN Lite deep purple / violet
COLOR_TTL = "#B279A2"  # TTL Lite mauve
COLOR_TRANS = "#F1A340"  # Transformer sand
COLOR_STATIC = "#4393C3"  # Static PoseNet blue

DATASET_PATH = Path("DataSet")  # default: DataSet/ in the repository root (override with --dataset)
OUTPUT_DIR = Path("paper_output/figures")
CACHE_FILE = OUTPUT_DIR / "eval_cache.pkl"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Import project utilities
import evaluate_full_neural_vs_analytical as eval_module
from models.nn_static_pivot import (
    discover_captures,
    prepare_static_capture,
    JOINT_NAMES,
    N_JOINTS,
    N_COORDS,
)
from models.nn_tcn_lite import (
    GaitMultiTaskNetTCN,
    predict_full_sequence_multitask as predict_tcn,
)
from process_all import (
    process_files,
    analytical_cfg,
    compute_displacement_velocity,
)
from scipy.signal import butter, filtfilt, find_peaks


def run_pipeline_evaluation(use_cache: bool = True):
    """Runs inference across the 5 test subjects (20 captures) or loads from cache."""
    if use_cache and CACHE_FILE.exists():
        print(f"  Loading evaluation cache from: {CACHE_FILE}")
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)
        return data["trials_data"], data["all_ana"], data["all_tcn"], data["all_static"]

    split_path = Path("data_split.json")
    with open(split_path, "r") as f:
        split = json.load(f)
    test_subjs = [str(s) for s in split["test_subjects"]]
    print(f"Loading test set for subjects: {test_subjs}")

    captures_info = discover_captures(DATASET_PATH)
    subjects_data = {}
    file_paths_by_subject = {}

    for mcd_path, aruco_path, subj in captures_info:
        subj_str = str(subj)
        if subj_str not in test_subjs:
            continue
        cap = prepare_static_capture(mcd_path, aruco_path)
        if cap is not None:
            if subj_str not in subjects_data:
                subjects_data[subj_str] = []
                file_paths_by_subject[subj_str] = []
            subjects_data[subj_str].append(cap)
            file_paths_by_subject[subj_str].append((mcd_path, aruco_path))

    # Pre-compute analytical pipeline in parallel
    all_test_files = []
    for subj in test_subjs:
        all_test_files.extend(file_paths_by_subject[subj])

    print(f"Executing Analytical Pipeline on {len(all_test_files)} test files...")
    process_func = partial(
        process_files,
        **analytical_cfg(),
    )
    with Pool() as pool:
        ana_results_list = pool.map(process_func, all_test_files)
    ana_results_dict = {f: res for f, res in zip(all_test_files, ana_results_list)}

    # Load neural models
    print("Loading TCN Lite model...")
    tcn_ckpt_path = Path("nn-results/tcn_lite/checkpoints/best_tcn_lite.pt")
    ckpt_tcn = torch.load(tcn_ckpt_path, map_location=DEVICE, weights_only=False)
    state_tcn = (
        ckpt_tcn["model_state_dict"] if "model_state_dict" in ckpt_tcn else ckpt_tcn
    )

    # norm_stats from the checkpoint itself; the shared .json may come from another training run
    if ckpt_tcn.get("norm_stats") is not None:
        norm_stats_tcn = dict(ckpt_tcn["norm_stats"])
    else:
        with open(tcn_ckpt_path.parent / "norm_stats.json", "r") as f:
            norm_stats_tcn = json.load(f)
    for k in ["mean", "std"]:
        norm_stats_tcn[k] = np.asarray(norm_stats_tcn[k], dtype=np.float32)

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
    window_size_tcn = eval_module.resolve_window_size(None, ckpt_tcn, "TCN Lite")
    head_h_tcn = (
        state_tcn["pose_head.1.weight"].shape[0]
        if "pose_head.1.weight" in state_tcn
        else 48
    )

    tcn_model = GaitMultiTaskNetTCN(
        input_dim=in_dim_tcn,
        tcn_channels=tcn_ch,
        tcn_kernel_sizes=tcn_k,
        tcn_dilations=tcn_d,
        head_hidden_dim=head_h_tcn,
    ).to(DEVICE)
    tcn_model.load_state_dict(state_tcn)
    tcn_model.eval()

    # Load Static models
    pivot_model, norm_stats_pivot = eval_module.load_pivot_model(
        eval_module.PIVOT_CKPT_PATH
    )
    pose_model, norm_stats_pose = eval_module.load_pose_model(
        eval_module.POSE_CKPT_PATH
    )

    trials_data = []
    all_ana_errors_concat = []
    all_tcn_errors_concat = []
    all_static_errors_concat = []

    BONE_NORM = 0.45

    for subj in test_subjs:
        for cap, (mcd_path, aruco_path) in zip(
            subjects_data[subj], file_paths_by_subject[subj]
        ):
            cap_len = len(cap["gt_relative"])
            gt_global = eval_module.get_ground_truth_global_trajectory(
                mcd_path, aruco_path, cap
            )
            if gt_global is None or len(gt_global) != cap_len:
                continue

            # Analytical trajectory
            first_valid = cap.get("first_valid", 0)
            ana_res = ana_results_dict.get((mcd_path, aruco_path))
            if ana_res is None:
                continue
            _, _, rec, _, _, _, _ = ana_res
            if len(rec["hip_r"]) < (first_valid + cap_len):
                continue

            hip_center = (rec["hip_r"] + rec["hip_l"]) / 2.0
            ana_hip = hip_center[first_valid : first_valid + cap_len]
            gt_hip_all = (gt_global[:, 0:3] + gt_global[:, 3:6]) / 2.0
            ana_offset = (
                (gt_hip_all[0] - ana_hip[0]) if len(ana_hip) > 0 else np.zeros(3)
            )
            ana_global = np.zeros((cap_len, N_JOINTS * N_COORDS))
            for j_idx, j_name in enumerate(JOINT_NAMES):
                ana_global[:, j_idx * 3 : (j_idx + 1) * 3] = (
                    rec[j_name][first_valid : first_valid + cap_len] + ana_offset
                )

            # TCN Lite trajectory
            anthro_4d = np.array(
                [
                    cap["femur_length"] / BONE_NORM,
                    cap["tibia_length"] / BONE_NORM,
                    cap["hip_width"] / BONE_NORM,
                    1.0 if cap["direction"] == "R" else 0.0,
                ],
                dtype=np.float32,
            )
            gt_pelvis_0 = np.expand_dims(
                (gt_global[0, 0:3] + gt_global[0, 3:6]) / 2.0, axis=0
            )

            sensor_raw = cap["sensor_data"].astype(np.float32)
            pred_pose_tcn, _, pred_hip_global_tcn, valid_tcn = predict_tcn(
                tcn_model,
                sensor_raw,
                anthro_4d,
                norm_stats_tcn,
                window_size=window_size_tcn,
                initial_hip=gt_pelvis_0,
            )
            tcn_global = np.zeros_like(pred_pose_tcn)
            for j in range(N_JOINTS):
                tcn_global[:, j * 3 : (j + 1) * 3] = (
                    pred_pose_tcn[:, j * 3 : (j + 1) * 3] + pred_hip_global_tcn
                )

            # Static Network trajectory
            sensor_norm_pivot = (
                sensor_raw - norm_stats_pivot["mean"]
            ) / norm_stats_pivot["std"]
            sensor_norm_pose = (sensor_raw - norm_stats_pose["mean"]) / norm_stats_pose[
                "std"
            ]
            anthro_broadcast = np.tile(anthro_4d, (cap_len, 1))

            x_pivot = np.concatenate([sensor_norm_pivot, anthro_broadcast], axis=1)
            x_pivot_tensor = torch.from_numpy(x_pivot).to(DEVICE)
            with torch.no_grad():
                pivot_probs = (
                    torch.sigmoid(pivot_model(x_pivot_tensor)).cpu().numpy().flatten()
                )
            pred_pivot_flag = (pivot_probs >= 0.5).astype(np.float32).reshape(-1, 1)

            x_pose_nn = np.concatenate(
                [sensor_norm_pose, anthro_broadcast, pred_pivot_flag], axis=1
            )
            x_pose_nn_tensor = torch.from_numpy(x_pose_nn).to(DEVICE)
            with torch.no_grad():
                pred_rel_pose_nn = pose_model(x_pose_nn_tensor).cpu().numpy()

            init_pivot_is_right = pred_pivot_flag[0, 0] == 1.0
            init_pivot_idx = 4 if init_pivot_is_right else 5
            init_pivot_pos = gt_global[0, init_pivot_idx * 3 : (init_pivot_idx + 1) * 3]
            static_global = eval_module.accumulate_global_trajectory(
                pred_rel_pose_nn, pred_pivot_flag.flatten(), init_pivot_pos
            )

            # Common valid mask
            valid_mask = valid_tcn & (np.arange(cap_len) < len(tcn_global))
            if np.sum(valid_mask) < 20:
                continue

            time_s = np.arange(np.sum(valid_mask)) * 0.01  # 100 Hz

            gt_v = gt_global[valid_mask].reshape(-1, 6, 3)
            ana_v = ana_global[valid_mask].reshape(-1, 6, 3)
            tcn_v = tcn_global[valid_mask].reshape(-1, 6, 3)
            static_v = static_global[valid_mask].reshape(-1, 6, 3)

            # Frame-by-frame Euclidean error across joints [N_frames]
            err_ana_joints = np.linalg.norm(ana_v - gt_v, axis=2)  # [N, 6]
            err_tcn_joints = np.linalg.norm(tcn_v - gt_v, axis=2)  # [N, 6]
            err_static_joints = np.linalg.norm(static_v - gt_v, axis=2)

            err_ana_frame = np.mean(err_ana_joints, axis=1)
            err_tcn_frame = np.mean(err_tcn_joints, axis=1)
            err_static_frame = np.mean(err_static_joints, axis=1)

            all_ana_errors_concat.extend(err_ana_frame)
            all_tcn_errors_concat.extend(err_tcn_frame)
            all_static_errors_concat.extend(err_static_frame)

            # Pelvic trajectory (center of hips)
            gt_hip_pos = (gt_v[:, 0, :] + gt_v[:, 1, :]) / 2.0
            ana_hip_pos = (ana_v[:, 0, :] + ana_v[:, 1, :]) / 2.0
            tcn_hip_pos = (tcn_v[:, 0, :] + tcn_v[:, 1, :]) / 2.0
            static_hip_pos = (static_v[:, 0, :] + static_v[:, 1, :]) / 2.0

            trial_info = {
                "id": f"S{subj}_{Path(mcd_path).stem}",
                "subject": subj,
                "trial": Path(mcd_path).stem,
                "time_s": time_s,
                "err_ana_frame": err_ana_frame,
                "err_tcn_frame": err_tcn_frame,
                "err_static_frame": err_static_frame,
                "err_ana_joints": err_ana_joints,
                "err_tcn_joints": err_tcn_joints,
                "mean_ana": float(np.mean(err_ana_frame)),
                "mean_tcn": float(np.mean(err_tcn_frame)),
                "mean_static": float(np.mean(err_static_frame)),
                "p95_ana": float(np.percentile(err_ana_frame, 95)),
                "p95_tcn": float(np.percentile(err_tcn_frame, 95)),
                "gt_hip": gt_hip_pos,
                "ana_hip": ana_hip_pos,
                "tcn_hip": tcn_hip_pos,
                "static_hip": static_hip_pos,
                "gt_v": gt_v,
                "ana_v": ana_v,
                "tcn_v": tcn_v,
            }
            trials_data.append(trial_info)

    all_ana_arr = np.array(all_ana_errors_concat)
    all_tcn_arr = np.array(all_tcn_errors_concat)
    all_static_arr = np.array(all_static_errors_concat)

    # Save to cache
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(
            {
                "trials_data": trials_data,
                "all_ana": all_ana_arr,
                "all_tcn": all_tcn_arr,
                "all_static": all_static_arr,
            },
            f,
        )
    print(f"  Cached evaluation data to: {CACHE_FILE}")

    return trials_data, all_ana_arr, all_tcn_arr, all_static_arr


def best_case_trial(trials_data):
    """The best case of Secs. IV-D and IV-E (Figs. 3 and 4): the test trial with the lowest
    TCN Lite pelvis endpoint error (on the frames common to all methods)."""
    return min(trials_data, key=lambda tr: float(np.linalg.norm(tr["tcn_hip"][-1] - tr["gt_hip"][-1])))


def plot_fig3_statistical_distribution(
    trials_data, all_ana, all_tcn, all_static
):
    """
    Fig. 2 of the paper: Cross-subject statistical distribution across holdout trials:
      (a) Boxplots of MPJPE by joint (Analytical vs TCN Lite).
      (b) Empirical Cumulative Distribution Function (ECDF) of global error.
    """
    # Drawn at its printed size (full page width 7.2 in), panels in a row
    fig, (ax_box, ax_ecdf) = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    p95_tcn = float(np.percentile(all_tcn, 95))
    p95_ana = float(np.percentile(all_ana, 95))

    joint_names = [
        "Right Hip",
        "Left Hip",
        "Right Knee",
        "Left Knee",
        "Right Ankle",
        "Left Ankle",
        "Overall",
    ]
    ylabel_box = "MPJPE (m)"
    title_box = "(a) Per-trial error by joint (20 test trials)"
    lbl_ana_box = "Analytical pipeline"
    lbl_tcn_box = "TCN Lite (proposed)"
    lbl_mean_box = "Mean"

    title_ecdf = "(b) ECDF of the frame error"
    xlabel_ecdf = "Global 3D position error (m)"
    ylabel_ecdf = "$P(X \\leq x)$"
    lbl_tcn_ecdf = "TCN Lite (proposed)"
    lbl_ana_ecdf = "Analytical pipeline"
    lbl_static_ecdf = "Static (PivotNet + PoseNet)"
    p95_tcn_text = f"P95 TCN\n{p95_tcn*100:.1f} cm"
    p95_ana_text = f"P95 Analytical\n{p95_ana*100:.1f} cm"

    ana_per_joint = [[] for _ in range(7)]
    tcn_per_joint = [[] for _ in range(7)]

    for tr in trials_data:
        for j in range(6):
            ana_per_joint[j].append(np.mean(tr["err_ana_joints"][:, j]))
            tcn_per_joint[j].append(np.mean(tr["err_tcn_joints"][:, j]))
        ana_per_joint[6].append(tr["mean_ana"])
        tcn_per_joint[6].append(tr["mean_tcn"])

    pos_ana = np.arange(7) * 2.0 - 0.35
    pos_tcn = np.arange(7) * 2.0 + 0.35

    ax_box.boxplot(
        ana_per_joint,
        positions=pos_ana,
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(
            marker="o", markerfacecolor="black", markeredgecolor="black", markersize=4
        ),
        boxprops=dict(facecolor=COLOR_ANA, color="#8c3b00", alpha=0.8),
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="#8c3b00", linewidth=1.2),
        capprops=dict(color="#8c3b00", linewidth=1.2),
        flierprops=dict(marker="x", markeredgecolor=COLOR_ANA, markersize=5),
    )

    ax_box.boxplot(
        tcn_per_joint,
        positions=pos_tcn,
        widths=0.55,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(
            marker="o", markerfacecolor="black", markeredgecolor="black", markersize=4
        ),
        boxprops=dict(facecolor=COLOR_TCN, color="#371e61", alpha=0.8),
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="#371e61", linewidth=1.2),
        capprops=dict(color="#371e61", linewidth=1.2),
        flierprops=dict(
            marker="x",
            markeredgecolor=COLOR_TCN,
            markersize=5,
        ),
    )

    ax_box.set_xticks(np.arange(7) * 2.0)
    ax_box.set_xticklabels([n.replace(" ", "\n") for n in joint_names], fontsize=8)
    ax_box.set_ylabel(ylabel_box, fontsize=9)
    ax_box.set_title(title_box, pad=6, fontsize=9.5, loc="left")
    ax_box.set_ylim(0, 0.37)
    ax_box.tick_params(axis="y", labelsize=8.5)

    from matplotlib.patches import Patch

    box_handles = [
        Patch(facecolor=COLOR_ANA, edgecolor="#8c3b00", alpha=0.8, label=lbl_ana_box),
        Patch(facecolor=COLOR_TCN, edgecolor="#371e61", alpha=0.8, label=lbl_tcn_box),
        Line2D(
            [],
            [],
            marker="o",
            color="black",
            linestyle="None",
            markersize=4,
            label=lbl_mean_box,
        ),
    ]
    ax_box.legend(
        handles=box_handles,
        loc="upper center",
        framealpha=0.9,
        fontsize=7.5,
        ncol=3,
        handlelength=1.2,
        columnspacing=1.0,
    )

    # ---------------- (b) ECDF ----------------
    def compute_ecdf(arr):
        sorted_arr = np.sort(arr)
        p = np.arange(1, len(sorted_arr) + 1) / len(sorted_arr)
        return sorted_arr, p

    ana_x, ana_y = compute_ecdf(all_ana)
    tcn_x, tcn_y = compute_ecdf(all_tcn)
    static_x, static_y = compute_ecdf(all_static)

    # Values quoted in Sec. IV-C and in the caption of Fig. 2 (printed to figs.log)
    q = np.arange(1, 1000) / 1000.0
    lower = np.quantile(all_tcn, q) < np.quantile(all_ana, q)
    cross = q[np.argmin(lower)] if not lower.all() else 1.0
    print(f"  Fig. 2(b): {len(all_tcn)} frames per method; median error TCN Lite {100 * np.median(all_tcn):.1f} cm, "
          f"analytical {100 * np.median(all_ana):.1f} cm; untrimmed P95 TCN Lite {100 * p95_tcn:.1f} cm, "
          f"analytical {100 * p95_ana:.1f} cm")
    print(f"  Fig. 2(b): TCN Lite error is below the analytical one up to the {100 * cross:.1f}th percentile")

    ax_ecdf.plot(tcn_x, tcn_y, label=lbl_tcn_ecdf, color=COLOR_TCN, linewidth=2.4)
    ax_ecdf.plot(
        ana_x, ana_y, label=lbl_ana_ecdf, color=COLOR_ANA, linewidth=2.0, linestyle="--"
    )
    ax_ecdf.plot(
        static_x,
        static_y,
        label=lbl_static_ecdf,
        color=COLOR_STATIC,
        linewidth=1.6,
        linestyle=":",
    )

    ax_ecdf.axhline(0.95, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_ecdf.axvline(p95_tcn, color=COLOR_TCN, linestyle=":", linewidth=1.2, alpha=0.7)
    ax_ecdf.axvline(p95_ana, color=COLOR_ANA, linestyle=":", linewidth=1.2, alpha=0.7)

    ax_ecdf.annotate(
        p95_ana_text,
        xy=(p95_ana, 0.95),
        xytext=(0.012, 0.90),
        ha="left",
        va="center",
        color=COLOR_ANA,
        fontsize=7.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_ANA, lw=0.9, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax_ecdf.annotate(
        p95_tcn_text,
        xy=(p95_tcn, 0.95),
        xytext=(0.305, 0.87),
        ha="left",
        va="center",
        color=COLOR_TCN,
        fontsize=7.2,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLOR_TCN, lw=0.9, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax_ecdf.set_xlim(0, 0.45)
    ax_ecdf.set_ylim(-0.01, 1.02)
    ax_ecdf.set_xlabel(xlabel_ecdf, fontsize=9)
    ax_ecdf.set_ylabel(ylabel_ecdf, fontsize=9)
    ax_ecdf.set_title(title_ecdf, pad=6, fontsize=9.5, loc="left")
    ax_ecdf.tick_params(axis="both", which="major", labelsize=8.5)
    ax_ecdf.legend(loc="lower right", framealpha=0.9, fontsize=8)

    fig.tight_layout(w_pad=1.0)
    suffix = "_en"
    out_png = OUTPUT_DIR / f"fig3_statistical_error_distribution{suffix}.png"
    out_pdf = OUTPUT_DIR / f"fig3_statistical_error_distribution{suffix}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Fig. 2: {out_png}")


def plot_fig4_trajectory_and_drift(trials_data):
    """
    Fig. 3 of the paper: Spatial pelvic trajectory reconstruction and drift progression over distance.
    """
    best_trial = best_case_trial(trials_data)

    title_side = "(a) Pelvis, side view"
    title_top = "(b) Pelvis, top view"
    lbl_gt = "Optical reference (ArUco)"
    lbl_tcn = "TCN Lite"
    lbl_ana = "Analytical pipeline"
    lbl_static = "Static (PivotNet + PoseNet)"
    lbl_start = "Start"
    lbl_end = "End"

    title_drift = "(c) Pelvis drift"
    xlabel_drift = "Walked distance (m)"
    ylabel_drift = "Pelvis position error (m)"
    end_prefix = "End"

    # Drawn at its printed size (full page width 7.2 in), panels in a row
    fig, (ax_traj, ax_top, ax_drift) = plt.subplots(1, 3, figsize=(7.2, 2.9))

    gt_hip = best_trial["gt_hip"]
    ana_hip = best_trial["ana_hip"]
    tcn_hip = best_trial["tcn_hip"]
    static_hip = best_trial["static_hip"]

    # ---------------- (a) side view (X-Z, sagittal) and (b) top view (X-Y) ----------------
    for ax, c2, ylabel, title in (
        (ax_traj, 2, "Vertical $Z$ (m)", title_side),
        (ax_top, 1, "Lateral $Y$ (m)", title_top),
    ):
        ax.plot(gt_hip[:, 0], gt_hip[:, c2], label=lbl_gt, color=COLOR_GT, linewidth=2.0, alpha=0.9)
        ax.plot(tcn_hip[:, 0], tcn_hip[:, c2], label=lbl_tcn, color=COLOR_TCN, linewidth=1.6, linestyle="-")
        ax.plot(ana_hip[:, 0], ana_hip[:, c2], label=lbl_ana, color=COLOR_ANA, linewidth=1.5, linestyle="--")
        ax.plot(static_hip[:, 0], static_hip[:, c2], label=lbl_static, color=COLOR_STATIC, linewidth=1.4, linestyle=":")
        ax.scatter([gt_hip[0, 0]], [gt_hip[0, c2]], color="black", s=30, marker="o", zorder=5, label=lbl_start)
        ax.scatter([gt_hip[-1, 0]], [gt_hip[-1, c2]], color="red", s=30, marker="s", zorder=5, label=lbl_end)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, pad=4, fontsize=9.5, loc="left")
        ax.tick_params(labelsize=8.5)
    for ax in (ax_traj, ax_top):
        ax.set_xlabel("Longitudinal $X$ (m)", fontsize=9)
    handles, labels = ax_traj.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=7.2, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=0.8)

    # ---------------- (c) Drift (ATE) vs Walked Distance ----------------
    # Match revision/analysis_main.py: 2 Hz low-pass filtered horizontal (X-Y) path length
    b_lp, a_lp = butter(4, 2.0 / 50.0, btype="low")
    gt_xy_smooth = filtfilt(b_lp, a_lp, gt_hip[:, :2], axis=0)
    step_dists = np.linalg.norm(np.diff(gt_xy_smooth, axis=0), axis=1)
    cum_dist = np.concatenate([[0], np.cumsum(step_dists)])

    drift_ana = np.linalg.norm(ana_hip - gt_hip, axis=1)
    drift_tcn = np.linalg.norm(tcn_hip - gt_hip, axis=1)
    drift_static = np.linalg.norm(static_hip - gt_hip, axis=1)

    # Values quoted in Sec. IV-D and in the caption of Fig. 3 for this trial (printed to figs.log)
    ends = sorted(float(np.linalg.norm(tr["tcn_hip"][-1] - tr["gt_hip"][-1])) for tr in trials_data)
    print(f"  Sec. IV-D, pelvis of {best_trial['id']} (best case: lowest TCN Lite endpoint error of the "
          f"{len(trials_data)} test trials):")
    print(f"    Fig. 3(c) end error on the frames common to all methods: TCN Lite {100 * drift_tcn[-1]:.1f} cm, "
          f"analytical {100 * drift_ana[-1]:.1f} cm; TCN Lite cohort median {100 * np.median(ends):.1f} cm")
    for name, est in (("TCN Lite", tcn_hip), ("Analytical", ana_hip)):
        r = [np.corrcoef(gt_hip[:, c], est[:, c])[0, 1] for c in range(3)]
        print(f"    {name:<11} Pearson r vs GT: X {r[0]:.4f}, Y {r[1]:.2f}, Z {r[2]:.2f}; "
              f"max |lateral offset| {100 * np.abs(est[:, 1] - gt_hip[:, 1]).max():.1f} cm; "
              f"mean vertical offset {100 * (est[:, 2] - gt_hip[:, 2]).mean():+.1f} cm")

    ax_drift.plot(cum_dist, drift_tcn, label=lbl_tcn, color=COLOR_TCN, linewidth=1.7)
    ax_drift.plot(
        cum_dist,
        drift_ana,
        label=lbl_ana,
        color=COLOR_ANA,
        linewidth=1.5,
        linestyle="--",
    )
    ax_drift.plot(
        cum_dist,
        drift_static,
        label=lbl_static,
        color=COLOR_STATIC,
        linewidth=1.4,
        linestyle=":",
    )

    final_dist = cum_dist[-1]
    ax_drift.annotate(
        f"{end_prefix}: {drift_tcn[-1]*100:.1f} cm",
        xy=(final_dist, drift_tcn[-1]),
        xytext=(final_dist - 0.12, 0.005),
        ha="right",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=COLOR_TCN, lw=1.0),
        fontweight="bold",
        color=COLOR_TCN,
        fontsize=8,
    )
    ax_drift.annotate(
        f"{end_prefix}: {drift_ana[-1]*100:.1f} cm",
        xy=(final_dist, drift_ana[-1]),
        xytext=(final_dist + 0.04, drift_ana[-1] + 0.068),
        ha="right",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color=COLOR_ANA, lw=1.0),
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
        fontweight="bold",
        color=COLOR_ANA,
        fontsize=8,
    )

    ax_drift.set_xlabel(xlabel_drift, fontsize=9)
    ax_drift.set_ylabel(ylabel_drift, fontsize=9)
    ax_drift.set_title(title_drift, pad=4, fontsize=9.5, loc="left")
    ax_drift.tick_params(labelsize=8.5)
    ax_drift.set_xlim(0, final_dist * 1.05)
    ax_drift.set_ylim(-0.01, max(np.max(drift_ana), np.max(drift_tcn)) * 1.35)

    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6)
    suffix = "_en"
    out_png = OUTPUT_DIR / f"fig4_trajectory_and_drift_analysis{suffix}.png"
    out_pdf = OUTPUT_DIR / f"fig4_trajectory_and_drift_analysis{suffix}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Fig. 3: {out_png}")


def plot_fig5_biomechanical_and_bland_altman(trials_data):
    """
    Fig. 4 of the paper: Biomechanical ROM and Bland-Altman agreement.
    """
    # Drawn at its printed size (full page width 7.2 in), panels in a row
    fig, (ax_rom, ax_ba) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    tr = best_case_trial(trials_data)
    gt_v = tr["gt_v"]
    tcn_v = tr["tcn_v"]
    ana_v = tr["ana_v"]
    t = tr["time_s"]

    title_rom = "(a) Right knee flexion ($r_{{\\text{{TCN}}}} = {r:.3f}$)"
    xlabel_rom = "Time (s)"
    ylabel_rom = "Knee flexion (°)"
    lbl_gt = "Optical reference (ArUco)"
    lbl_tcn = "TCN Lite (proposed)"
    lbl_ana = "Analytical pipeline"

    title_ba = "(b) Bland–Altman, forward axis $X$"
    xlabel_ba = "Mean position $(M_{\\text{TCN}} + M_{\\text{GT}})/2$ (m)"
    ylabel_ba = "Difference $(M_{\\text{TCN}} - M_{\\text{GT}})$ (m)"
    bias_lbl = "Bias"

    def compute_knee_angle(v_joints, side="r"):
        hip_idx = 0 if side == "r" else 1
        knee_idx = 2 if side == "r" else 3
        ank_idx = 4 if side == "r" else 5

        u = v_joints[:, hip_idx, :] - v_joints[:, knee_idx, :]
        v = v_joints[:, ank_idx, :] - v_joints[:, knee_idx, :]

        u_norm = np.linalg.norm(u, axis=1, keepdims=True) + 1e-6
        v_norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6

        dot = np.sum((u / u_norm) * (v / v_norm), axis=1)
        dot = np.clip(dot, -1.0, 1.0)
        angle_rad = np.arccos(dot)
        angle_deg = 180.0 - np.degrees(angle_rad)
        return angle_deg

    knee_gt = compute_knee_angle(gt_v, "r")
    knee_tcn = compute_knee_angle(tcn_v, "r")
    knee_ana = compute_knee_angle(ana_v, "r")

    n_pts = min(len(t), 200)
    t_crop = t[:n_pts]

    ax_rom.plot(t_crop, knee_gt[:n_pts], label=lbl_gt, color=COLOR_GT, linewidth=2.0)
    ax_rom.plot(t_crop, knee_tcn[:n_pts], label=lbl_tcn, color=COLOR_TCN, linewidth=1.6)
    ax_rom.plot(
        t_crop,
        knee_ana[:n_pts],
        label=lbl_ana,
        color=COLOR_ANA,
        linewidth=1.5,
        linestyle="--",
    )

    r_tcn = np.corrcoef(knee_gt[:n_pts], knee_tcn[:n_pts])[0, 1]
    print(f"  Fig. 4(a), right knee of {tr['id']} (best case): "
          f"r (TCN Lite vs GT, first {n_pts} samples) = {r_tcn:.3f}")

    ax_rom.set_title(title_rom.format(r=r_tcn), pad=4, fontsize=9.5, loc="left")
    ax_rom.set_xlabel(xlabel_rom, fontsize=9)
    ax_rom.set_ylabel(ylabel_rom, fontsize=9)
    ax_rom.tick_params(labelsize=8.5)
    ax_rom.legend(loc="upper left", framealpha=0.9, fontsize=7.5)

    # --- (b) Bland-Altman for TCN Lite vs Ground Truth ---
    all_gt_coords = []
    all_tcn_coords = []
    for tr_i in trials_data:
        all_gt_coords.append(tr_i["gt_v"].reshape(-1, 3))
        all_tcn_coords.append(tr_i["tcn_v"].reshape(-1, 3))

    gt_coords_cat = np.concatenate(all_gt_coords, axis=0)
    tcn_coords_cat = np.concatenate(all_tcn_coords, axis=0)

    diff_x = tcn_coords_cat[:, 0] - gt_coords_cat[:, 0]
    mean_x = (tcn_coords_cat[:, 0] + gt_coords_cat[:, 0]) / 2.0

    bias = np.mean(diff_x)
    std_diff = np.std(diff_x)
    loa_upper = bias + 1.96 * std_diff
    loa_lower = bias - 1.96 * std_diff

    print(f"  Fig. 4(b): Bland-Altman statistics over {len(diff_x)} pairs (joints x frames), "
          f"{min(len(diff_x), 3000)} points drawn")

    rng = np.random.default_rng(42)
    idx_sub = rng.choice(len(diff_x), size=min(len(diff_x), 3000), replace=False)
    ax_ba.scatter(
        mean_x[idx_sub],
        diff_x[idx_sub],
        alpha=0.2,
        s=4,
        color=COLOR_TCN,
        edgecolors="none",
    )

    def fmt_signed_cm(val_m):
        val_cm = val_m * 100.0
        sign = "+" if val_cm >= 0 else "\u2212"
        return f"{sign}{abs(val_cm):.2f} cm"

    ax_ba.axhline(
        bias,
        color="black",
        linestyle="-",
        linewidth=1.5,
        label=f"{bias_lbl}: {fmt_signed_cm(bias)}",
    )
    ax_ba.axhline(
        loa_upper,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=f"+1.96σ: {fmt_signed_cm(loa_upper)}",
    )
    ax_ba.axhline(
        loa_lower,
        color="red",
        linestyle="--",
        linewidth=1.2,
        label=f"−1.96σ: {fmt_signed_cm(loa_lower)}",
    )

    ax_ba.set_title(title_ba, pad=4, fontsize=9.5, loc="left")
    ax_ba.set_xlabel(xlabel_ba, fontsize=9)
    ax_ba.set_ylabel(ylabel_ba, fontsize=9)
    ax_ba.tick_params(labelsize=8.5)
    ax_ba.set_ylim(-0.50, 0.50)
    ax_ba.legend(loc="upper right", framealpha=0.9, fontsize=7.5, ncol=1, handlelength=1.8)

    fig.tight_layout(w_pad=1.0)
    suffix = "_en"
    out_png = OUTPUT_DIR / f"fig5_biomechanical_agreement{suffix}.png"
    out_pdf = OUTPUT_DIR / f"fig5_biomechanical_agreement{suffix}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Fig. 4: {out_png}")


def compute_biomechanical_metrics(trials_data):
    """
    Computes and prints the biomechanical metrics reported in Sec. IV-E
    (Gait Parameters and Knee Kinematics) directly from the evaluated
    test-set trials. All values are reproducible from the same global-frame
    joint positions used to generate Fig. 4, so the numbers printed here
    match the manuscript.

    Metrics computed:
      - Right-knee flexion peak (swing-phase) for GT / TCN Lite / Analytical.
      - Pearson correlation r of the knee-angle waveform (TCN Lite vs GT).
      - Stride length (m) from heel-strike detection, GT and TCN Lite.
      - Cadence (steps/min) from knee-angle autocorrelation (matching Table V).
      - Pelvic translational velocity (m/s), GT / TCN Lite / Analytical.
      - Bland-Altman bias and 95% Limits of Agreement on the forward axis (X).
    """

    def knee_angle_series(v_joints, side="r"):
        hip_idx = 0 if side == "r" else 1
        knee_idx = 2 if side == "r" else 3
        ank_idx = 4 if side == "r" else 5
        u = v_joints[:, hip_idx, :] - v_joints[:, knee_idx, :]
        v = v_joints[:, ank_idx, :] - v_joints[:, knee_idx, :]
        u_norm = np.linalg.norm(u, axis=1, keepdims=True) + 1e-6
        v_norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
        dot = np.sum((u / u_norm) * (v / v_norm), axis=1)
        dot = np.clip(dot, -1.0, 1.0)
        return 180.0 - np.degrees(np.arccos(dot))

    def stride_period_autocorr(x, fs=100.0):
        """Dominant stride period (s) from knee-angle autocorrelation (matches analysis_main.py)."""
        x = x - np.mean(x)
        ac = np.correlate(x, x, "full")[len(x) - 1 :]
        ac /= ac[0] + 1e-12
        lo, hi = int(0.7 * fs), int(2.0 * fs)
        if len(ac) <= hi:
            hi = len(ac) - 1
        if hi <= lo:
            return np.nan
        pk, _ = find_peaks(ac[lo:hi])
        if len(pk) == 0:
            return np.nan
        best = pk[np.argmax(ac[lo:hi][pk])] + lo
        return best / fs

    def extract_strides(v_joints, time_s):
        """
        Detect complete bilateral strides from consecutive heel strikes
        of the same foot (local minima in Z). Keep physiological stride periods
        (0.8s to 2.2s) and valid distances (0.5m to 2.2m).
        """
        strides = []
        for ank_idx in (4, 5):  # 4=ankle_r, 5=ankle_l
            z = v_joints[:, ank_idx, 2]
            peaks, _ = find_peaks(-z, distance=70, prominence=0.008)
            if len(peaks) >= 2:
                for i in range(len(peaks) - 1):
                    dt = time_s[peaks[i + 1]] - time_s[peaks[i]]
                    if 0.8 <= dt <= 2.2:
                        d_xy = np.linalg.norm(
                            v_joints[peaks[i + 1], ank_idx, :2]
                            - v_joints[peaks[i], ank_idx, :2]
                        )
                        if 0.5 <= d_xy <= 2.2:
                            strides.append(d_xy)
        return strides

    knee_peak = {"gt": [], "tcn": [], "ana": []}
    knee_r = []
    stride_gt = []
    stride_tcn = []
    cadence = {"gt": [], "tcn": [], "ana": []}
    vel_inst = {"gt": [], "tcn": [], "ana": []}
    vel_fwd = {"gt": [], "tcn": [], "ana": []}

    for tr in trials_data:
        gt_v, tcn_v, ana_v = tr["gt_v"], tr["tcn_v"], tr["ana_v"]
        t_s = tr["time_s"]
        t_ms = t_s * 1000.0

        # --- Right-knee flexion peak and waveform correlation ---
        kg = knee_angle_series(gt_v, "r")
        kt = knee_angle_series(tcn_v, "r")
        ka = knee_angle_series(ana_v, "r")
        knee_peak["gt"].append(float(np.max(kg)))
        knee_peak["tcn"].append(float(np.max(kt)))
        knee_peak["ana"].append(float(np.max(ka)))
        if np.std(kg) > 1e-6 and np.std(kt) > 1e-6:
            knee_r.append(float(np.corrcoef(kg, kt)[0, 1]))

        # --- Stride length (heel strikes) & Cadence (knee-angle autocorrelation, Table V) ---
        s_gt = extract_strides(gt_v, t_s)
        s_tcn = extract_strides(tcn_v, t_s)
        stride_gt.extend(s_gt)
        stride_tcn.extend(s_tcn)
        for key, v_j in (("gt", gt_v), ("tcn", tcn_v), ("ana", ana_v)):
            per = np.nanmean([stride_period_autocorr(knee_angle_series(v_j, s)) for s in ("r", "l")])
            if np.isfinite(per) and per > 0:
                cadence[key].append(120.0 / per)

        # --- Pelvic translational velocity (m/s) ---
        dur = t_s[-1] - t_s[0]
        for key, hip in (
            ("gt", tr["gt_hip"]),
            ("tcn", tr["tcn_hip"]),
            ("ana", tr["ana_hip"]),
        ):
            v = compute_displacement_velocity(hip, t_ms, trim_ms=1000)
            vel_inst[key].append(float(v["mean_velocity"]))
            if dur > 0:
                vel_fwd[key].append(float(abs(hip[-1, 0] - hip[0, 0]) / dur))

    # --- Bland-Altman on the forward axis (X), all joints, all trials ---
    all_gt_x = []
    all_tcn_x = []
    for tr in trials_data:
        all_gt_x.append(tr["gt_v"].reshape(-1, 3)[:, 0])
        all_tcn_x.append(tr["tcn_v"].reshape(-1, 3)[:, 0])
    gt_x = np.concatenate(all_gt_x)
    tcn_x = np.concatenate(all_tcn_x)
    diff_x = tcn_x - gt_x
    bias = float(np.mean(diff_x))
    std_diff = float(np.std(diff_x))
    loa_upper = bias + 1.96 * std_diff
    loa_lower = bias - 1.96 * std_diff

    def ms(arr):
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0:
            return "N/A"
        return f"{np.mean(arr):.3f} ± {np.std(arr):.3f}"

    rel_stride_err = (
        abs(np.mean(stride_tcn) - np.mean(stride_gt)) / np.mean(stride_gt) * 100.0
        if len(stride_gt) > 0 and len(stride_tcn) > 0
        else 0.0
    )

    print("\n" + "=" * 70)
    print("  BIOMECHANICAL METRICS (Sec. IV-E) — held-out test set")
    print(f"     {len(trials_data)} trials | 5 subjects | global 3D frame")
    print("=" * 70)
    print("  Right-knee swing-phase flexion peak:")
    print(f"    GT (ArUco):        {ms(knee_peak['gt'])} °")
    print(f"    TCN Lite:          {ms(knee_peak['tcn'])} °")
    print(f"    Analytical:        {ms(knee_peak['ana'])} °")
    print(
        f"    Waveform corr r (TCN vs GT): {np.mean(knee_r):.3f} ± {np.std(knee_r):.3f}"
    )
    print(
        f"  Stride length (m) [consecutive same-foot strikes, rel error = {rel_stride_err:.2f}%]:"
    )
    print(f"    GT (ArUco):        {ms(stride_gt)} (N={len(stride_gt)})")
    print(f"    TCN Lite:          {ms(stride_tcn)} (N={len(stride_tcn)})")
    print("  Cadence (steps/min) [from knee-angle autocorrelation, Table V]:")
    print(f"    GT (ArUco):        {ms(cadence['gt'])}")
    print(f"    TCN Lite:          {ms(cadence['tcn'])}")
    print(f"    Analytical:        {ms(cadence['ana'])}")
    print("  Pelvic translational velocity (m/s):")
    print(
        f"    Instantaneous (1s trim): GT={ms(vel_inst['gt'])}, TCN={ms(vel_inst['tcn'])}, Ana={ms(vel_inst['ana'])}"
    )
    print(
        f"    Forward net speed (ΔX/Δt): GT={ms(vel_fwd['gt'])}, TCN={ms(vel_fwd['tcn'])}, Ana={ms(vel_fwd['ana'])}"
    )
    print("  Bland-Altman, forward axis X (all joints):")
    print(f"    Bias:              {bias*100:+.2f} cm")
    print(f"    95% LoA:           [{loa_lower*100:+.2f}, {loa_upper*100:+.2f}] cm")
    print("=" * 70)


def main():
    global DATASET_PATH
    parser = argparse.ArgumentParser(
        description="Publication Figure Generator (IEEE style)"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force recomputation of full pipeline instead of using cache",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DATASET_PATH),
        help="Dataset folder containing one sub-folder per subject (default: DataSet/)",
    )
    args = parser.parse_args()
    DATASET_PATH = Path(args.dataset)

    print("=" * 80)
    print("  ERROR FIGURE GENERATOR FOR THE MANUSCRIPT (paper_output)")
    print("  IEEE Sensors Journal format")
    print("=" * 80)

    trials_data, all_ana, all_tcn, all_static = run_pipeline_evaluation(
        use_cache=not args.no_cache
    )

    print("\nGenerating the publication figures...")
    plot_fig3_statistical_distribution(trials_data, all_ana, all_tcn, all_static)
    plot_fig4_trajectory_and_drift(trials_data)
    plot_fig5_biomechanical_and_bland_altman(trials_data)

    # Print the Sec. IV-E biomechanical metrics
    compute_biomechanical_metrics(trials_data)

    print("\n" + "=" * 80)
    print(f"  All figures generated successfully in: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
