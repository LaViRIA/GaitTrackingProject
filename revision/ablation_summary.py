"""EARLIER DRAFT: not used for the results of the paper (see "Scripts of earlier drafts" in README.md).


Summary of the TCN Lite loss-term ablation (revision/ablation_tcn.sh).

Usage: .venv/bin/python -m revision.ablation_summary runs/ablation   (sagittal mode)
       .venv/bin/python -m revision.ablation_summary --3d              (3D mode, default GT)
In 3D mode the variants are the tagged runs runs/3d/tcn_aug15_<variant>_s<seed>
(revision/queue_monster3d.sh) and "full" is the main tcn_aug15 runs; every checkpoint is
scored with revision.common.build_trials against the 3D reference (no eval.log needed).
Reads <dir>/<variant>_s<seed>/eval.log (paper metrics, via pool_runs.parse_log) and,
if present, <dir>/<variant>_s<seed>/nn-results/tcn_lite/checkpoints/best_tcn_lite.pt
to compute drift metrics (pelvis ATE and endpoint error) on the test trials.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats

import revision.common as C
from revision.common import OUT, ROOT, build_trials, load_tcn, BONE_NORM, GT_MODE, metrics
from models.nn_tcn_lite import predict_full_sequence_multitask as predict_tcn

sys.path.insert(0, str(ROOT / "reproducibility"))
from pool_runs import parse_log  # noqa: E402

ORDER = ["full", "no_bias", "no_traj", "no_bias_traj", "no_height", "no_bone", "no_smooth", "no_speed", "mse_only"]
LABEL = {
    "full": "full loss (Eq. 12)",
    "no_bias": "− L_bias",
    "no_traj": "− L_traj",
    "no_bias_traj": "− L_bias − L_traj",
    "no_height": "− L_height",
    "no_bone": "− L_bone",
    "no_smooth": "− L_smooth",
    "no_speed": "− L_speed",
    "mse_only": "L_pose + L_disp only",
}


def drift_metrics(trials, ckpt):
    model, ns, ws = load_tcn(ckpt)
    ates, ends = [], []
    for t in trials:
        fl, tl = t["lengths"][model.gt_mode] if "lengths" in t else (t["femur_length"], t["tibia_length"])
        anthro = np.array([fl / BONE_NORM, tl / BONE_NORM, t["hip_width"] / BONE_NORM,
                           1.0 if t["direction"] == "R" else 0.0], dtype=np.float32)
        g0 = t["gt"][0, :2].mean(0)
        with torch.no_grad():
            pose, _, hip, valid = predict_tcn(model, t["sensor"], anthro, ns, window_size=ws, initial_hip=g0[None])
        v = np.asarray(valid[: len(t["gt"])], bool)
        e = np.linalg.norm(hip[: len(t["gt"])][v] - t["gt"][v][:, :2].mean(1), axis=1)
        ates.append(e.mean())
        ends.append(e[-1])
    return float(np.mean(ates)), float(np.mean(ends))


def collect_3d():
    """Score every ablation checkpoint (and the full-loss main runs) on the test trials."""
    runs = {}
    for v in ORDER:
        for s in (42, 1, 2, 3, 4):
            d = C.run_dir("tcn", s, tag=None if v == "full" else v)
            ck = d / C.NET_CKPT["tcn"]
            if (d / "DONE").exists() and ck.exists():
                runs[f"{v}__s{s}"] = (v, s, ck)
    for k, (_, _, ck) in runs.items():
        C.CKPTS[k] = {"tcn": str(ck)}
    trials = build_trials(ana_cfgs={}, nets=tuple(runs), cache="ablation3d.pkl")
    res = defaultdict(dict)
    for k, (v, s, ck) in runs.items():
        m = metrics(trials, f"tcn_{k}")
        ates, ends = [], []
        for t in trials:
            vv = t["valid"][f"tcn_{k}"]
            hip = t["preds"][f"tcn_{k}"][:, :2].mean(1)
            e = np.linalg.norm(hip[vv] - t["gt"][vv][:, :2].mean(1), axis=1)
            ates.append(e.mean())
            ends.append(e[-1])
        res[v][s] = {"mpjpe": m["MPJPE"], "rel": m["RelMPJPE"], "mae": m["MAE"], "rmse": m["RMSE"],
                     "ate": float(np.mean(ates)), "end": float(np.mean(ends)), "ckpt": str(ck)}
    return res


def main():
    if GT_MODE == "3d" and (len(sys.argv) < 2 or sys.argv[1] == "--3d"):
        res = collect_3d()
        suffix = "3d"
    else:
        res = collect_sagittal(Path(sys.argv[1]))
        suffix = ""
    report(res, suffix)


def collect_sagittal(d):
    res = defaultdict(dict)
    for log in sorted(d.glob("*_s*/eval.log")):
        m = re.match(r"(.+)_s(\d+)$", log.parent.name)
        try:
            p = parse_log(log)
        except ValueError:
            continue
        res[m.group(1)][int(m.group(2))] = {"mpjpe": p["mpjpe"]["TCN Lite"], "rel": p["rel_mpjpe"]["TCN Lite"],
                                            "mae": p["mae"]["TCN Lite"], "rmse": p["rmse"]["TCN Lite"],
                                            "ckpt": str(log.parent / "nn-results/tcn_lite/checkpoints/best_tcn_lite.pt")}
    # drift metrics
    trials = build_trials(cache="baseline.pkl")
    import models.nn_static_pivot as nsp
    for t in trials:
        cap = nsp.prepare_static_capture(t["mcd_path"], t["aruco_path"])
        t["sensor"] = cap["sensor_data"].astype(np.float32)
    for v in res:
        for s, r in res[v].items():
            if Path(r["ckpt"]).exists():
                r["ate"], r["end"] = drift_metrics(trials, r["ckpt"])
    return res


def report(res, suffix):
    rows = []
    full = res.get("full", {})
    if suffix == "3d":
        plat = "leg-length-normalised pose targets; RTX 5070" if C.MAIN_TAG == "leg" else "RTX 4060"
        intro = ("Each variant retrains TCN Lite (3D reference, ±15° rotation augmentation) with the listed terms of Eq. (12) "
                 f"set to zero (seeds 42, 1, 2; the full loss is the five main runs, seeds 42, 1, 2, 3, 4; {plat}), and "
                 "evaluates it on the 20 test trials against the 3D reference. Mean ± SD over seeds. Δ = paired difference "
                 "with the full loss for the same seed.\n")
    else:
        intro = None
    md = ["# TCN Lite loss-term ablation\n",
          intro or "Each variant retrains TCN Lite with the listed terms of Eq. (12) set to zero (seeds 42, 1, 2 for all variants, plus seeds 3 and 4 for the full loss and the two variants without L_traj; RTX 5070, same code path as the paper), and evaluates it on the 20 test trials. Mean ± SD over seeds. Δ = paired difference with the full loss for the same seed.\n",
          "| Variant | n | MPJPE (cm) | Δ MPJPE (cm) | Rel. MPJPE (cm) | Pelvis ATE (cm) | Pelvis endpoint (cm) | runs |",
          "|---|---|---|---|---|---|---|---|"]
    for v in ORDER:
        if v not in res:
            continue
        R = res[v]
        seeds = sorted(R)
        mp = np.array([R[s]["mpjpe"] for s in seeds]) * 100
        rel = np.array([R[s]["rel"] for s in seeds]) * 100
        ate = np.array([R[s].get("ate", np.nan) for s in seeds]) * 100
        end = np.array([R[s].get("end", np.nan) for s in seeds]) * 100
        common = [s for s in seeds if s in full]
        dlt = np.array([(R[s]["mpjpe"] - full[s]["mpjpe"]) * 100 for s in common])
        dtxt = "—" if v == "full" else f"{dlt.mean():+.1f} ± {dlt.std(ddof=1) if len(dlt) > 1 else 0:.1f}"
        md.append(f"| {LABEL[v]} | {len(seeds)} | {mp.mean():.1f} ± {mp.std(ddof=1) if len(mp)>1 else 0:.1f} | {dtxt} | "
                  f"{rel.mean():.2f} ± {rel.std(ddof=1) if len(rel)>1 else 0:.2f} | {np.nanmean(ate):.1f} | {np.nanmean(end):.1f} | "
                  + ", ".join(f"s{s}: {R[s]['mpjpe']*100:.1f}" for s in seeds) + " |")
    if suffix != "3d":
        md.append("\nFor reference, the 15 runs of Table 3 give TCN Lite MPJPE 9.4 ± 0.5 cm and Rel. MPJPE 4.1 ± 0.2 cm; with three seeds per variant, differences below about 1 cm are within seed variability.")
    md.append("\n### Paired effects of the trajectory term\n")
    md.append("| Variant | seeds | Δ Rel. MPJPE per seed (cm) | Δ MPJPE per seed (cm) | MPJPE variance ratio vs full | Levene p |")
    md.append("|---|---|---|---|---|---|")
    for v in ["no_traj", "no_bias_traj", "mse_only", "no_speed", "no_height"]:
        if v not in res:
            continue
        common = sorted(s for s in res[v] if s in full)
        drel = [(res[v][s]["rel"] - full[s]["rel"]) * 100 for s in common]
        dmp = [(res[v][s]["mpjpe"] - full[s]["mpjpe"]) * 100 for s in common]
        a = np.array([res[v][s]["mpjpe"] for s in res[v]])
        b = np.array([full[s]["mpjpe"] for s in full])
        md.append(f"| {LABEL[v]} | {', '.join(map(str, common))} | {', '.join(f'{x:+.2f}' for x in drel)} | "
                  f"{', '.join(f'{x:+.1f}' for x in dmp)} | {a.var(ddof=1) / b.var(ddof=1):.1f} | {stats.levene(a, b).pvalue:.3f} |")
    (OUT / f"ablation{suffix}.md").write_text("\n".join(md) + "\n")
    (OUT / f"ablation{suffix}.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
