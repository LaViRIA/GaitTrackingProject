"""
Shared helpers for the revision analyses.

Builds, for each of the 20 held-out test trials, the ground truth and the
predictions of the analytical pipeline and of the sequence networks on the
same timeline used by evaluate_full_neural_vs_analytical.py, with optional
input perturbations:

  * sensor mounting rotation (simulated placement error),
  * causal (forward-only) Butterworth filtering instead of filtfilt,
  * segment lengths from the participant anthropometry instead of the
    optical markers.

Run every script from the package root:  .venv/bin/python -m revision.<script>
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, lfilter
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_revision")

import torch  # noqa: E402

import process_all as pa  # noqa: E402
import models.nn_static_pivot as nsp  # noqa: E402
import evaluate_full_neural_vs_analytical as ev  # noqa: E402
from models.targets3d import GT_MODE, segment_lengths  # noqa: E402
from models.nn_tcn_lite import (  # noqa: E402
    GaitMultiTaskNetTCN,
    predict_full_sequence_multitask as predict_tcn,
)
from models.nn_ttl_lite import (  # noqa: E402
    GaitMultiTaskNetTTLLite,
    predict_full_sequence_multitask as predict_ttl,
)
from models.nn_transformer_multitask import (  # noqa: E402
    GaitMultiTaskNet,
    predict_full_sequence_multitask as predict_trans,
)

JOINTS = ["hip_r", "hip_l", "knee_r", "knee_l", "ankle_r", "ankle_l"]
BONE_NORM = 0.45
# Reference (GAIT_GT_MODE, default 3d). Outputs and caches of the two modes are kept apart:
# runs/revision3d (full-3D reference) and runs/revision (sagittal-plane, first submission).
# GAIT_MAIN_TAG (default "leg"): the 3D main runs of TCN Lite, TTL Lite and the Transformer
# are the leg-length-normalised retraining (runs/3d/<net>_aug15_leg_s<seed>, outputs in
# runs/revision3d_leg); GAIT_MAIN_TAG="" selects the earlier 3D runs (runs/revision3d).
MAIN_TAG = os.environ.get("GAIT_MAIN_TAG", "leg") if GT_MODE == "3d" else ""
OUT = ROOT / "runs" / (("revision3d" + (f"_{MAIN_TAG}" if MAIN_TAG else "")) if GT_MODE == "3d" else "revision")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # same device as the predict functions

# Selected analytical configuration (Table 2 of the manuscript)
ANA_CFG = pa.analytical_cfg()  # selected configuration of the current mode (process_all)
# Full-3D geometry of the analytical pipeline (3D switch). With the sagittal reference the
# pipeline is unchanged (tape hip width, sagittal-plane optical lengths).
#   hip_sep_mode: "tape" (hip offset = tape hip width, first submission) or "k_scaled"
#     (hip-joint-centre separation = K_HIP * tape hip width; K_HIP = median s/hip_width of
#     the 80 training trials of the 3D reference, revision/gt3d.py)
#   length_mode: "sagittal" (X-Z marker distances, camera-side leg) or "3d" (3D distances
#     of the reference joint centres, mean of both legs: the same lengths as the networks)
from models.targets3d import K_HIP  # noqa: E402

ANA_CFG.update(
    hip_sep_mode="k_scaled" if GT_MODE == "3d" else "tape",
    k_hip=K_HIP,
    length_mode="3d" if GT_MODE == "3d" else "sagittal",
)

CKPTS = {
    "released": {
        "tcn": "nn-results/tcn_lite/checkpoints/best_tcn_lite.pt",
        "trans": "nn-results/transformer_multitask/checkpoints/best_multitask_model_trans.pt",
    },
    "seed2": {
        "tcn": "nn-results/representative_seed2/tcn_lite/checkpoints/best_tcn_lite.pt",
        "trans": "nn-results/representative_seed2/transformer_multitask/checkpoints/best_multitask_model_trans.pt",
    },
}

# Full-3D reference: the networks are the 3D-trained runs of revision/train_monster.sh
# (runs/3d/<net>_aug<deg>_s<seed>/, rsync'd from the training machine). "seed2" is the
# representative seed, as in the first submission; "released" is the seed with the lowest
# validation loss (selection on validation data only). GAIT_EVAL_AUG selects the
# augmentation setting of the runs (0 or 15).
RUNS3D = ROOT / "runs" / "3d"
EVAL_AUG = os.environ.get("GAIT_EVAL_AUG", "15")
NET_CKPT = {"tcn": "nn-results/tcn_lite/checkpoints/best_tcn_lite.pt",
            "trans": "nn-results/transformer_multitask/checkpoints/best_multitask_model_trans.pt",
            "ttl": "nn-results/ttl_lite/checkpoints/best_ttl_lite.pt"}
NET_LOG = {"tcn": "tcn.log", "ttl": "ttl.log", "trans": "trans.log", "static": "static.log", "pivot": "pivot.log"}
# Seeds of the main runs, and the replacements used (in order) for runs that diverged.
MAIN_SEEDS = (42, 1, 2, 3, 4)
SPARE_SEEDS = (5, 6, 7)
# Divergence rule (validation data only, fixed before looking at the test set): a run whose
# best validation loss exceeds DIVERGED_FACTOR x the median of the main seeds of the same
# network and augmentation is reported as diverged and replaced by the next spare seed.
DIVERGED_FACTOR = 3.0


def run_dir(net, seed, aug=None, tag=None):
    """Main run, or a tagged variant (e.g. a loss ablation). For the pose networks the
    MAIN_TAG prefix is added (tag "no_bias" -> "leg_no_bias")."""
    a = aug if aug is not None else (EVAL_AUG if net in ("tcn", "ttl", "trans") else "0")
    if net in ("tcn", "ttl", "trans") and MAIN_TAG:
        tag = MAIN_TAG + (f"_{tag}" if tag else "")
    return RUNS3D / f"{net}_aug{a}{'_' + tag if tag else ''}_s{seed}"


def best_val(d, net):
    import re

    log = d / "nn-results" / "train_logs" / NET_LOG[net]
    if not (d / "DONE").exists() or not log.exists():
        return None
    m = re.findall(r"Best val(?:idation)? loss: ([0-9.]+)", log.read_text(errors="ignore"))
    return float(m[-1]) if m else None


def main_runs(net, aug=None, tag=None):
    """The 5 runs of a network after the divergence rule.
    Returns (list of (seed, dir)), list of diverged (seed, val), list of missing seeds)."""
    vals = {s: best_val(run_dir(net, s, aug, tag), net) for s in MAIN_SEEDS}
    done = [v for v in vals.values() if v is not None]
    med = float(np.median(done)) if done else None
    keep, diverged, missing = [], [], [s for s, v in vals.items() if v is None]
    spares = iter(SPARE_SEEDS)
    for s in MAIN_SEEDS:
        v = vals[s]
        if v is None:
            continue
        if v > DIVERGED_FACTOR * med:
            diverged.append((s, v))
            for sp in spares:
                vs = best_val(run_dir(net, sp, aug, tag), net)
                if vs is not None and vs <= DIVERGED_FACTOR * med:
                    keep.append((sp, run_dir(net, sp, aug, tag)))
                    break
            else:
                missing.append(f"spare for {s}")
        else:
            keep.append((s, run_dir(net, s, aug, tag)))
    return keep, diverged, missing


if GT_MODE == "3d":
    # the existing analyses load TCN Lite and the Transformer only (TTL via C.CKPTS injection)
    CKPTS = {"seed2": {n: str(run_dir(n, 2) / NET_CKPT[n]) for n in ("tcn", "trans")}, "released": {}}
    for _n in ("tcn", "trans"):
        _cand = [(best_val(d, _n), str(d)) for _s, d in main_runs(_n)[0]]
        if _cand:
            CKPTS["released"][_n] = str(Path(min(_cand)[1]) / NET_CKPT[_n])

# ─────────────────────────────────────────────────────────────────────
#  Input perturbations (installed by patching read_mcd_file everywhere)
# ─────────────────────────────────────────────────────────────────────
@dataclass
class Perturbation:
    # sensor -> rotation vector in degrees, applied in the sensor frame
    rotation_deg: dict = field(default_factory=dict)
    causal: bool = False
    anthro_lengths: bool = False  # segment lengths from the mcd header
    geom3d: bool = False  # hip separation and segment lengths from the 3D reference (revision/gt3d.py)

    def is_identity(self):
        return not self.rotation_deg and not self.causal and not self.anthro_lengths and not self.geom3d


_ORIG_READ_MCD = pa.read_mcd_file
_PERT = Perturbation()


def _filter(x, cutoff, fs, order, causal):
    b, a = butter(order, cutoff / (0.5 * fs), btype="lowpass")
    if causal:
        # start the filter in steady state at the first sample (no start-up transient)
        from scipy.signal import lfilter_zi

        zi = lfilter_zi(b, a) * x[0]
        y, _ = lfilter(b, a, x, zi=zi)
        return y
    return filtfilt(b, a, x)


def read_mcd_file_perturbed(path, cutoff_freq=7, filter_order=6):
    data = _ORIG_READ_MCD(path, cutoff_freq=None, filter_order=filter_order)
    fs = 1000 / np.mean(np.diff(data["time"]))
    for s in ["RF", "RT", "LF", "LT"]:
        rv = _PERT.rotation_deg.get(s)
        if rv is not None and np.any(np.asarray(rv) != 0):
            rot = R.from_rotvec(np.deg2rad(rv))
            # a sensor rotated by `rot` w.r.t. the segment measures rot^-1 * v
            data[f"acceleration_{s}"] = rot.inv().apply(data[f"acceleration_{s}"])
            data[f"gyro_{s}"] = rot.inv().apply(data[f"gyro_{s}"])
        if cutoff_freq is not None:
            for k in (f"acceleration_{s}", f"gyro_{s}"):
                data[k] = np.column_stack(
                    [_filter(data[k][:, n], cutoff_freq, fs, filter_order, _PERT.causal) for n in range(3)]
                )
    return data


def set_perturbation(p: Perturbation):
    global _PERT
    _PERT = p
    fn = _ORIG_READ_MCD if (not p.rotation_deg and not p.causal) else read_mcd_file_perturbed
    for mod in (pa, nsp, ev):
        mod.read_mcd_file = fn


# ─────────────────────────────────────────────────────────────────────
#  Analytical pipeline (copy of process_files/mcd_reconstruction with hooks)
# ─────────────────────────────────────────────────────────────────────
def mcd_reconstruction_variant(mcd_data, cfg, pivot_override=None):
    """Same as process_all.mcd_reconstruction, plus an optional per-sample
    support-foot override (True = right foot) and returning the support-foot
    sequence and the orientation quaternions."""
    m = mcd_data["measures"]
    points = {
        "hip_r": np.array([0, m["hip_width"] / 2, 0]),
        "knee_r": np.array([0, 0, -m["femur_length"]]),
        "ankle_r": np.array([0, 0, -m["tibia_length"]]),
        "hip_l": np.array([0, -m["hip_width"] / 2, 0]),
        "knee_l": np.array([0, 0, -m["femur_length"]]),
        "ankle_l": np.array([0, 0, -m["tibia_length"]]),
    }
    quats = pa.get_orientation(
        mcd_data,
        pca_percentile=cfg["pca_percentile"],
        madgwick_gain=cfg["madgwick_gain"],
        slerp_clip_min=cfg["slerp_clip_min"],
        slerp_clip_max=cfg["slerp_clip_max"],
        calibration_samples=cfg["calibration_samples"],
        fusion_filter=cfg["fusion_filter"],
    )
    pose = pa.get_all_poses(quats, points)
    direction = m["direction"]
    n = len(mcd_data["time"])
    rec = {k: np.empty((n, 3)) for k in JOINTS}
    right_pivot = np.zeros(n, dtype=bool)
    last_al = np.zeros(3)
    last_ar = np.zeros(3)
    for i in range(n):
        if pivot_override is not None:
            z_compare = 1 if pivot_override[i] else -1
        else:
            if i == 0:
                z_compare = 1 if direction == "R" else 0
            else:
                diff_z = pose["ankle_l"][i][2] - pose["ankle_r"][i][2]
                if abs(diff_z) > cfg["pivot_height_threshold"]:
                    z_compare = diff_z
                else:
                    z_compare = np.linalg.norm(mcd_data["gyro_LT"][i]) - np.linalg.norm(
                        mcd_data["gyro_RT"][i]
                    )
            v_rt = mcd_data["gyro_RT"][i, 1]
            v_lt = mcd_data["gyro_LT"][i, 1]
            thr = cfg["swing_velocity_threshold"]
            if z_compare <= 0:
                if v_lt > thr and v_lt > v_rt:
                    z_compare = 1
            else:
                if v_rt > thr and v_rt > v_lt:
                    z_compare = -1
        # pure translations: T_acu = inv(T(ankle_local)) @ T(last_global)
        if z_compare > 0:
            shift = last_ar - pose["ankle_r"][i]
            right_pivot[i] = True
        else:
            shift = last_al - pose["ankle_l"][i]
        for k in JOINTS:
            rec[k][i] = pose[k][i] + shift
        last_al = rec["ankle_l"][i].copy()
        last_ar = rec["ankle_r"][i].copy()
    return rec, right_pivot, quats, pose


def optical_lengths(aruco_path, direction):
    ad = pa.read_aruco_file(aruco_path)
    ad = pa.adjust_aruco_data(ad, direction)
    proc = {
        "hip_r": ad["hip_position"],
        "hip_l": ad["hip_position"],
        "knee_r": ad["R_knee_position"],
        "knee_l": ad["L_knee_position"],
        "ankle_r": ad["R_ankle_position"],
        "ankle_l": ad["L_ankle_position"],
    }
    for k in proc:
        proc[k]["data"][:, 1] = 0
    return pa.measures_calculation(proc, direction)


_REF_LEN = {}


def ref_lengths(mcd_path, aruco_path):
    """Femur and tibia lengths (mean of both legs) of the 3D reference and of the
    sagittal-plane reference of the first submission (= its flattened version)."""
    key = (str(mcd_path), str(aruco_path))
    if key not in _REF_LEN:
        from revision.gt3d import build_gt3d

        _REF_LEN[key] = {"3d": segment_lengths(build_gt3d(mcd_path, aruco_path)["gt"]),
                         "sagittal": segment_lengths(build_gt3d(mcd_path, aruco_path, flat=True)["gt"])}
    return _REF_LEN[key]


def run_analytical(files, cfg=None, pivot_override_fn=None, return_internals=False):
    """Returns the analytical reconstruction rotated to the optical frame
    (same output as process_files' `rec`)."""
    cfg = {**ANA_CFG, **(cfg or {})}
    mcd_path, aruco_path = files
    mcd = pa.read_mcd_file(mcd_path, cutoff_freq=cfg["cutoff_freq"], filter_order=cfg["filter_order"])
    direction = mcd["measures"]["direction"]
    anthro = (mcd["measures"]["femur_length"], mcd["measures"]["tibia_length"])
    if cfg["length_mode"] == "3d":
        fl, tl = ref_lengths(mcd_path, aruco_path)["3d"]
    else:
        fl, tl = optical_lengths(aruco_path, direction)
    if _PERT.anthro_lengths:
        fl, tl = anthro
    mcd["measures"]["femur_length"] = fl
    mcd["measures"]["tibia_length"] = tl
    if "hip_width" not in mcd["measures"] or mcd["measures"]["hip_width"] <= 0.05:
        mcd["measures"]["hip_width"] = 0.25
    if cfg["hip_sep_mode"] == "k_scaled":
        mcd["measures"]["hip_width"] = cfg["k_hip"] * mcd["measures"]["hip_width"]
    elif cfg["hip_sep_mode"] != "tape":
        raise ValueError(cfg["hip_sep_mode"])
    if _PERT.geom3d:
        from revision.gt3d import build_gt3d, JOINTS as J3

        r3 = build_gt3d(mcd_path, aruco_path)
        g3, o3, nr = r3["gt"], r3["observed"], r3["near"]
        seg = {}
        for name, a, b in (("femur", f"hip_{nr}", f"knee_{nr}"), ("tibia", f"knee_{nr}", f"ankle_{nr}")):
            ia, ib = J3.index(a), J3.index(b)
            m = o3[:, ia] & o3[:, ib]
            seg[name] = float(np.linalg.norm(g3[m, ia] - g3[m, ib], axis=1).mean())
        mcd["measures"]["femur_length"] = seg["femur"]
        mcd["measures"]["tibia_length"] = seg["tibia"]
        mcd["measures"]["hip_width"] = r3["hip_sep"]
    override = pivot_override_fn(mcd, aruco_path) if pivot_override_fn else None
    rec, right_pivot, quats, pose = mcd_reconstruction_variant(mcd, cfg, override)
    z_target = 0 if direction == "L" else np.pi
    rot = R.from_euler("Z", z_target)
    for k in JOINTS:
        rec[k] = rot.apply(rec[k])
    if return_internals:
        return rec, dict(mcd=mcd, right_pivot=right_pivot, quats=quats, pose=pose, rot_fix=rot, cfg=cfg)
    return rec


# ─────────────────────────────────────────────────────────────────────
#  Network loading
# ─────────────────────────────────────────────────────────────────────
def _norm_stats(ckpt, ckpt_path):
    ns = ckpt.get("norm_stats")
    if ns is None:
        with open(Path(ckpt_path).parent / "norm_stats.json") as f:
            ns = json.load(f)
    ns = dict(ns)
    for k in ("mean", "std"):
        v = ns[k]
        if isinstance(v, torch.Tensor):
            v = v.cpu().numpy()
        ns[k] = np.asarray(v, dtype=np.float32)
    return ns


def load_tcn(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    st = ckpt.get("model_state_dict", ckpt)
    nb = sum(1 for k in st if k.startswith("tcn_blocks.") and k.endswith(".conv.weight"))
    cfg = ckpt.get("config") or {}
    model = GaitMultiTaskNetTCN(**{
        "input_dim": st["input_proj.0.weight"].shape[1] if "input_proj.0.weight" in st else 28,
        "tcn_channels": [st[f"tcn_blocks.{i}.conv.weight"].shape[0] for i in range(nb)],
        "tcn_kernel_sizes": [st[f"tcn_blocks.{i}.conv.weight"].shape[2] for i in range(nb)],
        "tcn_dilations": cfg.get("tcn_dilations", [2**i for i in range(nb)]),
        "head_hidden_dim": st["pose_head.1.weight"].shape[0] if "pose_head.1.weight" in st else 48,
        **(cfg.get("arch") or {}),  # architecture-search overrides (GAIT_ARCH) take precedence
    }).to(DEVICE)
    model.load_state_dict(st)
    model.eval()
    model.gt_mode = (ckpt.get("config") or {}).get("gt_mode", "sagittal")  # reference it was trained on
    return model, _norm_stats(ckpt, path), ev.resolve_window_size(None, ckpt, "TCN")


def load_trans(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    st = ckpt.get("model_state_dict", ckpt)
    cnn = []
    for i in range(10):
        k = f"cnn_blocks.{i}.conv.weight"
        if k not in st:
            break
        cnn.append(st[k].shape[0])
    cfg = ckpt.get("config") or {}
    arch = cfg.get("arch") or {}
    inferred = {"input_dim": st["input_proj.0.weight"].shape[1] if "input_proj.0.weight" in st else 28,
                "cnn_channels": cnn, "n_heads": cfg.get("n_heads", 12),
                "n_attn_layers": sum(1 for k in st if k.startswith("attention.layers.") and k.endswith(".norm1.weight"))}
    if "lstm.weight_hh_l0" in st:
        inferred.update(lstm_hidden=st["lstm.weight_hh_l0"].shape[1],
                        lstm_layers=sum(1 for k in st if k.startswith("lstm.weight_ih_l") and "reverse" not in k))
    model = GaitMultiTaskNet(**{**inferred, **arch}).to(DEVICE)
    model.load_state_dict(st)
    model.eval()
    model.gt_mode = (ckpt.get("config") or {}).get("gt_mode", "sagittal")
    ns = ckpt.get("norm_stats")
    ns = _norm_stats(ckpt, path) if ns is not None or (Path(path).parent / "norm_stats.json").exists() else None
    return model, ns, ev.resolve_window_size(None, ckpt, "Transformer")


def load_ttl(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    st = ckpt.get("model_state_dict", ckpt)
    cfg = ckpt.get("config") or {}
    nb = sum(1 for k in st if k.startswith("tcn_blocks.") and k.endswith(".conv.weight"))
    inferred = {
        "input_dim": st["input_proj.0.weight"].shape[1] if "input_proj.0.weight" in st else 28,
        "tcn_channels": [st[f"tcn_blocks.{i}.conv.weight"].shape[0] for i in range(nb)],
        "tcn_kernel_sizes": [st[f"tcn_blocks.{i}.conv.weight"].shape[2] for i in range(nb)],
        "tcn_dilations": cfg.get("tcn_dilations", [2**i for i in range(nb)]),
        "lstm_hidden": st["lstm.weight_hh_l0"].shape[1],
        "lstm_layers": sum(1 for k in st if k.startswith("lstm.weight_ih_l") and "reverse" not in k),
        "n_heads": cfg.get("n_heads", 2),
        "n_attn_layers": sum(1 for k in st if k.startswith("attention.layers.") and k.endswith(".norm1.weight")),
        "head_hidden_dim": st["pose_head.1.weight"].shape[0],
    }
    model = GaitMultiTaskNetTTLLite(**{**inferred, **(cfg.get("arch") or {})}).to(DEVICE)
    model.load_state_dict(st)
    model.eval()
    model.gt_mode = cfg.get("gt_mode", "sagittal")
    return model, _norm_stats(ckpt, path), ev.resolve_window_size(None, ckpt, "TTL")


LOADERS = {"tcn": load_tcn, "trans": load_trans, "ttl": load_ttl}
PREDICT = {"tcn": predict_tcn, "trans": predict_trans, "ttl": predict_ttl}


# ─────────────────────────────────────────────────────────────────────
#  Test-set construction
# ─────────────────────────────────────────────────────────────────────
def test_files(split="data_split.json", subset="test_subjects"):
    with open(ROOT / split) as f:
        subj = [str(s) for s in json.load(f)[subset]]
    out = []
    for mcd_path, aruco_path, s in nsp.discover_captures(ROOT / "DataSet"):
        if str(s) in subj:
            out.append((str(s), mcd_path, aruco_path))
    order = {s: i for i, s in enumerate(subj)}
    out.sort(key=lambda t: (order[t[0]], t[1]))
    return out


def _ana_worker(files, cfg, pivot_override_fn):
    try:
        return run_analytical(files, cfg, pivot_override_fn)
    except Exception as e:  # pragma: no cover
        print("analytical failed", files, e)
        return None


def build_trials(
    pert: Perturbation | None = None,
    ana_cfgs: dict | None = None,
    nets: tuple = ("seed2", "released"),
    pivot_override_fn=None,
    extra_ana_fns: dict | None = None,
    split_subset="test_subjects",
    cache: str | None = None,
):
    """Returns a list of trial dicts with gt (N,6,3), preds{name:(N,6,3)},
    valid{name: bool[N]} and metadata.

    ana_cfgs: {name: cfg-overrides} for analytical variants (default: {"analytical": {}})
    extra_ana_fns: {name: fn(files)->rec} for custom analytical-style methods
    """
    if cache and (OUT / cache).exists():
        with open(OUT / cache, "rb") as f:
            return pickle.load(f)
    pert = pert or Perturbation()
    set_perturbation(pert)
    ana_cfgs = ana_cfgs if ana_cfgs is not None else {"analytical": {}}
    files = test_files(subset=split_subset)

    # analytical variants in parallel
    ana = {}
    with Pool(min(16, os.cpu_count())) as pool:
        for name, cfg in ana_cfgs.items():
            if isinstance(pivot_override_fn, dict):
                fo = pivot_override_fn.get(name)
            else:
                fo = pivot_override_fn if name.endswith("oracle_pivot") else None
            ana[name] = pool.map(partial(_ana_worker, cfg=cfg, pivot_override_fn=fo), [(m, a) for _, m, a in files])
        for name, fn in (extra_ana_fns or {}).items():
            ana[name] = pool.map(fn, [(m, a) for _, m, a in files])

    models = {}
    for tag in nets:
        for kind in ("tcn", "trans", "ttl"):
            if kind in CKPTS[tag]:
                models[f"{kind}_{tag}"] = (kind,) + LOADERS[kind](CKPTS[tag][kind])

    trials = []
    for idx, (subj, mcd_path, aruco_path) in enumerate(files):
        cap = nsp.prepare_static_capture(mcd_path, aruco_path)
        if cap is None:
            continue
        n = len(cap["gt_relative"])
        observed = None
        if GT_MODE == "3d":
            from revision.gt3d import build_gt3d

            r3 = build_gt3d(mcd_path, aruco_path)
            gt, observed = r3["gt"].reshape(len(r3["gt"]), -1), r3["observed"]
        else:
            gt = ev.get_ground_truth_global_trajectory(mcd_path, aruco_path, cap)
        if gt is None or len(gt) != n:
            continue
        lens = ref_lengths(mcd_path, aruco_path)
        gt_pel0 = (gt[0, 0:3] + gt[0, 3:6]) / 2.0
        fv = cap.get("first_valid", 0)
        t = {
            "id": f"S{subj}_{Path(mcd_path).stem}",
            "subject": subj,
            "trial": Path(mcd_path).stem,
            "direction": cap["direction"],
            "mcd_path": mcd_path,
            "aruco_path": aruco_path,
            "first_valid": fv,
            "gt": gt.reshape(n, 6, 3),
            "preds": {},
            "valid": {},
            "femur_length": lens[GT_MODE][0],
            "tibia_length": lens[GT_MODE][1],
            "lengths": lens,
            "hip_width": cap["hip_width"],
            "gt_mode": GT_MODE,
        }
        if observed is not None:
            t["observed"] = observed
        for name, recs in ana.items():
            rec = recs[idx]
            if rec is None or len(rec["hip_r"]) < fv + n:
                continue
            hc = (rec["hip_r"] + rec["hip_l"]) / 2.0
            off = gt_pel0 - hc[fv]
            t["preds"][name] = np.stack([rec[j][fv : fv + n] + off for j in JOINTS], axis=1)
            t["valid"][name] = np.ones(n, dtype=bool)

        if pert.anthro_lengths:
            with open(mcd_path) as f:
                meas = pa.csv_comment(f.readline())
        sensor = cap["sensor_data"].astype(np.float32)
        for name, (kind, model, ns, ws) in models.items():
            # segment lengths as in training: from the reference the network was trained on
            fl, tl = lens[model.gt_mode]
            if pert.anthro_lengths:
                fl, tl = meas["femur_length"], meas["tibia_length"]
            anthro = np.array(
                [fl / BONE_NORM, tl / BONE_NORM, cap["hip_width"] / BONE_NORM, 1.0 if cap["direction"] == "R" else 0.0],
                dtype=np.float32,
            )
            fn = PREDICT[kind]
            kw = dict(window_size=ws, initial_hip=gt_pel0[None, :])
            if kind == "trans" and ns is None:
                ns = models[name.replace("trans", "tcn", 1)][2]
            with torch.no_grad():
                pose, _, hip_g, valid = fn(model, sensor, anthro, ns, **kw)
            g = pose.reshape(-1, 6, 3) + hip_g[:, None, :]
            t["preds"][name] = g[:n]
            t["preds"][name + "_rel"] = pose.reshape(-1, 6, 3)[:n]
            t["valid"][name] = np.asarray(valid[:n], dtype=bool)
        trials.append(t)

    set_perturbation(Perturbation())
    if cache:
        with open(OUT / cache, "wb") as f:
            pickle.dump(trials, f)
    return trials


# ─────────────────────────────────────────────────────────────────────
#  Metrics (same definitions as the manuscript)
# ─────────────────────────────────────────────────────────────────────
def pooled(trials, method, rel=False):
    P, G = [], []
    for t in trials:
        if method not in t["preds"]:
            continue
        v = t["valid"][method]
        p = t["preds"][method][v]
        g = t["gt"][v]
        if rel:
            p = p - (p[:, 0:1] + p[:, 1:2]) / 2.0
            g = g - (g[:, 0:1] + g[:, 1:2]) / 2.0
        P.append(p)
        G.append(g)
    return np.concatenate(P), np.concatenate(G)


def metrics(trials, method, pct=95.0):
    p, g = pooled(trials, method)
    pr, gr = pooled(trials, method, rel=True)
    f = lambda a: a.reshape(len(a), -1)  # noqa: E731
    return {
        "MPJPE": ev.compute_mpjpe(f(p), f(g), pct)["mean"],
        "MAE": ev.compute_mae(f(p), f(g), pct)["mean"],
        "RMSE": ev.compute_rmse(f(p), f(g), pct)["mean"],
        "RelMPJPE": ev.compute_mpjpe(f(pr), f(gr), pct)["mean"],
        "MPJPE_untrimmed": ev.compute_mpjpe(f(p), f(g), 100.0)["mean"],
        "frames": len(p),
    }


def frame_errors(t, method):
    v = t["valid"][method]
    return np.linalg.norm(t["preds"][method][v] - t["gt"][v], axis=2)  # [N,6]


def fmt_table(rows, cols, floatfmt="{:.4f}"):
    """rows: list of dicts. Returns a GitHub-markdown table."""
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
