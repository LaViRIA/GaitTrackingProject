"""
Evaluation against the full-3D optical reference (revision/gt3d.py).

Scores, on the 20 test trials:
  * the analytical pipeline (its output is natively 3D);
  * the released and representative (seed 2) networks as trained on the sagittal
    reference (they predict constant lateral planes);
  * TCN Lite retrained on 3D targets (runs/local/gt3d_s*/), and, if present, the
    misplacement-augmented TCN Lite (runs/local/aug15_s*/) as a sagittal network.

Every method is aligned to the reference at the first frame through the pelvis
centre, as in the manuscript. Reported: MPJPE (P95-trimmed, as in Table 4),
pelvis-relative MPJPE, untrimmed MPJPE, per-axis mean absolute error, lateral
pelvis ATE, and MPJPE on observed joint-frames only (+-20 ms). Also the inset
sensitivity of the reference (d_knee, d_ankle).

Usage: .venv/bin/python -m revision.eval3d
(GAIT_GT_MODE=sagittal: the first-revision comparison above. In 3D mode, the default,
main3d() gives the reduced analysis of the 3D switch: reference quality, the five main
seeds of TCN Lite and the Transformer anchored vs yaw-aligned with per-axis errors, and
the inset sensitivity of the reference.)
"""
import copy
import json
from pathlib import Path

import numpy as np
import torch

import revision.common as C
from revision.common import GT_MODE, OUT, ROOT, BONE_NORM, Perturbation, build_trials, load_tcn, metrics, fmt_table
from revision.gt3d import build_gt3d
from models.nn_tcn_lite import predict_full_sequence_multitask as predict_tcn
import models.nn_static_pivot as nsp

BASE = {"analytical": "Analytical", "tcn_seed2": "TCN Lite (s2, sagittal-trained)",
        "trans_seed2": "Transformer (s2, sagittal-trained)", "tcn_released": "TCN Lite (released, sagittal-trained)"}
GEOM = {"analytical_geom3d": "Analytical, 3D reference geometry",
        "tcn_seed2_geom3d": "TCN Lite (s2), lateral planes at ±s/2",
        "tcn_released_geom3d": "TCN Lite (released), lateral planes at ±s/2"}


def to3d(trials, **kw):
    """Copies of the trials with the 3D reference and the predictions re-anchored at frame 0."""
    out = []
    for t in trials:
        r = build_gt3d(t["mcd_path"], t["aruco_path"], **kw)
        g3 = r["gt"]
        if len(g3) != len(t["gt"]):
            raise ValueError(f"{t['id']}: length mismatch")
        u = copy.copy(t)
        u["gt_sag"] = t["gt"]
        u["gt"] = g3
        u["observed"] = r["observed"]
        u["preds"] = {}
        shift = g3[0, :2].mean(0) - t["gt"][0, :2].mean(0)
        for k, p in t["preds"].items():
            u["preds"][k] = p if k.endswith("_rel") else p + shift
        u["valid"] = dict(t["valid"])
        out.append(u)
    return out


def add_tcn(trials, name, ckpt, lengths3d=False):
    """lengths3d: feed the femur and tibia lengths of the 3D reference (mean of both
    legs), as the 3D-trained variant received during training."""
    model, ns, ws = load_tcn(ckpt)
    for t in trials:
        cap = nsp.prepare_static_capture(t["mcd_path"], t["aruco_path"])
        fl, tl = t["femur_length"], t["tibia_length"]
        if lengths3d:
            j3 = t["gt"]
            fl = float(np.mean([np.linalg.norm(j3[:, 2 + s] - j3[:, s], axis=1).mean() for s in (0, 1)]))
            tl = float(np.mean([np.linalg.norm(j3[:, 4 + s] - j3[:, 2 + s], axis=1).mean() for s in (0, 1)]))
        anthro = np.array([fl / BONE_NORM, tl / BONE_NORM, t["hip_width"] / BONE_NORM,
                           1.0 if t["direction"] == "R" else 0.0], dtype=np.float32)
        n = len(t["gt"])
        g0 = t["gt"][0, :2].mean(0)
        with torch.no_grad():
            pose, _, hip, valid = predict_tcn(model, cap["sensor_data"].astype(np.float32), anthro, ns,
                                              window_size=ws, initial_hip=g0[None])
        t["preds"][name] = (pose.reshape(-1, 6, 3) + hip[:, None, :])[:n]
        t["valid"][name] = np.asarray(valid[:n], bool)


def yaw_align(trials):
    """Copies with every global prediction rotated about the vertical axis through its
    frame-0 pelvis, by the yaw that best aligns its pelvis path to the reference
    (least squares in the horizontal plane). Absolute heading relative to the camera
    is not observable from the four IMUs (no magnetometer), so this is the usual
    yaw alignment of inertial-odometry evaluations; translation stays anchored at
    frame 0 only."""
    out = []
    for t in trials:
        u = copy.copy(t)
        u["preds"] = {}
        for k, p in t["preds"].items():
            if k.endswith("_rel"):
                u["preds"][k] = p
                continue
            v = t["valid"][k]
            pel, g = p[:, :2].mean(1), t["gt"][:, :2].mean(1)
            a, b = (pel - pel[0])[v][:, :2], (g - g[0])[v][:, :2]
            th = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))
            c, s = np.cos(th), np.sin(th)
            rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            u["preds"][k] = (p - pel[0]) @ rz.T + pel[0]
            u.setdefault("yaw", {})[k] = float(np.degrees(th))
        out.append(u)
    return out


def extra(trials, m):
    ax, latate, obs = [], [], []
    for t in trials:
        if m not in t["preds"]:
            continue
        v = t["valid"][m]
        d = t["preds"][m][v] - t["gt"][v]
        ax.append(np.abs(d).reshape(-1, 3))
        latate.append(np.abs(t["preds"][m][v][:, :2].mean(1)[:, 1] - t["gt"][v][:, :2].mean(1)[:, 1]))
        e = np.linalg.norm(d, axis=2)
        obs.append(e[t["observed"][v]])
    ax = np.concatenate(ax).mean(0)
    return {"|dX|": ax[0], "|dY|": ax[1], "|dZ|": ax[2], "lat. pelvis ATE": np.concatenate(latate).mean(),
            "MPJPE obs. (untrimmed)": np.concatenate(obs).mean()}


def row(trials, m, label):
    r = {"Method": label}
    r.update({k: v for k, v in metrics(trials, m).items() if k in ("MPJPE", "RelMPJPE", "MPJPE_untrimmed")})
    r.update(extra(trials, m))
    return r


def main():
    base = build_trials(cache="baseline.pkl")
    tr3 = to3d(base)
    # analytical pipeline with the 3D reference geometry (hip-centre separation, 3D segment lengths)
    g_sag = build_trials(pert=Perturbation(geom3d=True), nets=(), cache="geom3d.pkl")
    g = to3d(g_sag)
    for t, u in zip(tr3, g):
        assert t["id"] == u["id"]
        t["preds"]["analytical_geom3d"] = u["preds"]["analytical"]
        t["valid"]["analytical_geom3d"] = u["valid"]["analytical"]
    # sagittal-trained TCN Lite with its lateral planes moved to +-s/2 (best case for a sagittal model)
    for t in tr3:
        s = build_gt3d(t["mcd_path"], t["aruco_path"])["hip_sep"]
        for m in ("tcn_seed2", "tcn_released"):
            p = t["preds"][m].copy()
            pel = p[:, :2].mean(1, keepdims=True)
            p[:, :, 1] = pel[:, :, 1] + (p[:, :, 1] - pel[:, :, 1]) * s / t["hip_width"]
            t["preds"][m + "_geom3d"] = p
            t["valid"][m + "_geom3d"] = t["valid"][m]
    nets = {}
    for tag in ("gt3d", "aug15"):
        for ck in sorted((ROOT / "runs/local").glob(f"{tag}_s*/nn-results/tcn_lite/checkpoints/best_tcn_lite.pt")):
            log = ck.parents[3] / "nn-results/train_logs/tcn.log"
            if not (log.exists() and "Best val loss" in log.read_text(errors="ignore")):
                continue  # training not finished
            seed = ck.parts[-5].split("_s")[-1]
            nets[f"{tag}_s{seed}"] = ck
    for name, ck in nets.items():
        add_tcn(tr3, name, ck, lengths3d=name.startswith("gt3d"))

    cols = ["Method", "MPJPE", "RelMPJPE", "MPJPE_untrimmed", "|dX|", "|dY|", "|dZ|", "lat. pelvis ATE",
            "MPJPE obs. (untrimmed)"]

    def table(trs):
        rows = [row(trs, m, lab) for m, lab in {**BASE, **GEOM}.items()]
        for tag, lab in (("gt3d", "TCN Lite, 3D-trained"), ("aug15", "TCN Lite, misplacement-augmented (sagittal-trained)")):
            names = [k for k in nets if k.startswith(tag)]
            rs = [row(trs, k, f"{lab} {k.split('_')[-1]}") for k in names]
            rows += rs
            if len(rs) > 1:
                agg = {"Method": f"{lab}, mean ± SD over {len(rs)} seeds"}
                for c in cols[1:]:
                    v = np.array([r[c] for r in rs])
                    agg[c] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
                rows.append(agg)
        return rows

    rows = table(tr3)
    tya = yaw_align(tr3)
    rows_yaw = table(tya)
    yaws = {m: np.abs([t["yaw"][m] for t in tya if m in t.get("yaw", {})]) for m in {**BASE, **GEOM}}
    gt_heading = []
    for t in tr3:
        g = t["gt"][:, :2].mean(1)
        gt_heading.append(np.degrees(np.arctan(np.polyfit(g[:, 0], g[:, 1], 1)[0])))
    gt_heading = np.array(gt_heading)

    # sagittal reference for the same methods (Table 3 definition), for comparison
    sag = [{"Method": lab, **{k: v for k, v in metrics(base, m).items() if k in ("MPJPE", "RelMPJPE")}}
           for m, lab in BASE.items()]
    sag.append({"Method": GEOM["analytical_geom3d"],
                **{k: v for k, v in metrics(g_sag, "analytical").items() if k in ("MPJPE", "RelMPJPE")}})

    # inset sensitivity (analytical and TCN seed 2)
    sens = []
    for dk, da in ((0.0, 0.0), (0.03, 0.02), (0.05, 0.035), (0.07, 0.05)):
        t2 = to3d(base, d_knee=dk, d_ankle=da)
        sens.append({"inset knee/ankle (cm)": f"{dk*100:.0f} / {da*100:.1f}",
                     **{lab: metrics(t2, m)["MPJPE"] for m, lab in list(BASE.items())[:2]}})

    md = ["# Evaluation against the full-3D optical reference\n",
          "Reference: `revision/gt3d.py` (joint centres from the ArUco marker poses; far hip from the hip-marker orientation and the knee-centre separation). Metrics in m. MPJPE and RelMPJPE are P95-trimmed per joint as in Table 3; per-axis errors, lateral pelvis ATE and the observed-only MPJPE are untrimmed means. 'Observed' keeps joint-frames whose marker was detected within ±20 ms.\n",
          "## Anchored at frame 0 (translation only, as in the manuscript)\n",
          fmt_table(rows, cols),
          "\n## Anchored at frame 0 and yaw-aligned\n",
          f"Walking-path heading of the reference relative to the camera X axis (line fit of the pelvis path): {gt_heading.mean():.2f} ± {gt_heading.std():.2f}° (range {gt_heading.min():.1f} to {gt_heading.max():.1f}°). Fitted |yaw| correction per trial: "
          + "; ".join(f"{lab} {yaws[m].mean():.1f}° (max {yaws[m].max():.1f}°)" for m, lab in {**BASE, **GEOM}.items() if len(yaws[m])) + ".\n",
          fmt_table(rows_yaw, cols),
          "\n## Same methods against the manuscript's sagittal reference\n",
          fmt_table(sag, ["Method", "MPJPE", "RelMPJPE"]),
          "\n## Sensitivity to the marker-to-joint-centre inset (MPJPE, m)\n",
          fmt_table(sens, ["inset knee/ankle (cm)"] + [lab for lab in list(BASE.values())[:2]])]
    (OUT / "eval3d.md").write_text("\n".join(md) + "\n")
    (OUT / "eval3d.json").write_text(json.dumps({"rows": rows, "rows_yaw": rows_yaw, "gt_heading_deg": gt_heading.tolist(), "sagittal": sag, "inset": sens}, indent=1, default=str))
    print("\n".join(md))


def reference_quality():
    """Segment-length consistency of the 3D reference (both legs, near/far side), hip
    separation and lateral pelvis motion, over all 100 trials."""
    from revision.common import test_files
    from revision.gt3d import JOINTS

    rows = []
    for subset in ("train_subjects", "test_subjects"):
        for subj, mcd_path, aruco_path in test_files(subset=subset):
            r = build_gt3d(mcd_path, aruco_path)
            g, o = r["gt"], r["observed"]
            row = {"subset": subset, "hip_sep": r["hip_sep"], "hip_width": r["hip_width"]}
            for sd in ("r", "l"):
                side = "near" if sd == r["near"] else "far"
                for nm, a, b in (("femur", f"hip_{sd}", f"knee_{sd}"), ("tibia", f"knee_{sd}", f"ankle_{sd}")):
                    ia, ib = JOINTS.index(a), JOINTS.index(b)
                    m = o[:, ia] & o[:, ib]
                    if m.sum() > 10:
                        L = np.linalg.norm(g[m, ia] - g[m, ib], axis=1)
                        row[f"{nm} {side} SD (cm)"] = float(L.std() * 100)
            pel = g[:, :2].mean(1)
            row["pelvis lateral SD (cm)"] = float(pel[:, 1].std() * 100)
            row["pelvis lateral range (cm)"] = float(np.ptp(pel[:, 1]) * 100)
            rows.append(row)
    summ = [{"quantity": k, "mean": float(np.mean([r[k] for r in rows if k in r])),
             "SD": float(np.std([r[k] for r in rows if k in r])),
             "max": float(np.max([r[k] for r in rows if k in r]))} for k in sorted({k for r in rows for k in r} - {"subset", "hip_sep", "hip_width"})]
    ratio = np.array([r["hip_sep"] / r["hip_width"] for r in rows])
    return rows, summ, {"hip_sep_over_hip_width_mean": float(ratio.mean()), "sd": float(ratio.std()),
                        "hip_sep_cm_mean": float(np.mean([r["hip_sep"] for r in rows]) * 100)}


def main3d():
    assert GT_MODE == "3d"
    runs = {}
    for net in ("tcn", "trans"):
        for seed, d in C.main_runs(net)[0]:
            k = f"{net}main_s{seed}"
            C.CKPTS[k] = {"tcn": str(d / C.NET_CKPT["tcn"]) if net == "tcn" else str(C.run_dir("tcn", 2) / C.NET_CKPT["tcn"])}
            if net == "trans":
                C.CKPTS[k]["trans"] = str(d / C.NET_CKPT["trans"])
            runs[k] = f"trans_{k}" if net == "trans" else f"tcn_{k}"
    tr = build_trials(nets=tuple(runs), cache="eval3d_main.pkl")
    for t in tr:
        t["preds"] = {k: v for k, v in t["preds"].items() if not k.endswith("_rel")}
    methods = {"analytical": "Analytical"}
    methods.update({m: ("TCN Lite " if m.startswith("tcn") else "Transformer ") + m.split("_")[-1]
                    for m in runs.values()})
    cols = ["Method", "MPJPE", "RelMPJPE", "MPJPE_untrimmed", "|dX|", "|dY|", "|dZ|", "lat. pelvis ATE",
            "MPJPE obs. (untrimmed)"]

    def table(trs):
        rows = [row(trs, "analytical", "Analytical")]
        for net, lab in (("tcn_", "TCN Lite"), ("trans_", "Transformer")):
            rs = [row(trs, m, methods[m]) for m in runs.values() if m.startswith(net)]
            agg = {"Method": f"{lab}, mean ± SD over {len(rs)} seeds"}
            for c in cols[1:]:
                v = np.array([r[c] for r in rs])
                agg[c] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
            rows += rs + [agg]
        return rows

    rows = table(tr)
    tya = yaw_align(tr)
    rows_yaw = table(tya)
    yaws = {}
    for key, pre in (("Analytical", "analytical"), ("TCN Lite", "tcn_"), ("Transformer", "trans_")):
        yaws[key] = np.abs([t["yaw"][m] for t in tya for m in t.get("yaw", {}) if m.startswith(pre)])
    gt_heading = np.array([np.degrees(np.arctan(np.polyfit(t["gt"][:, :2].mean(1)[:, 0], t["gt"][:, :2].mean(1)[:, 1], 1)[0]))
                           for t in tr])
    sens = []
    rep = {"analytical": "Analytical", runs["tcnmain_s2"]: "TCN Lite s2", runs["transmain_s2"]: "Transformer s2"} \
        if "tcnmain_s2" in runs and "transmain_s2" in runs else {"analytical": "Analytical"}
    for dk, da in ((0.0, 0.0), (0.03, 0.02), (0.05, 0.035), (0.07, 0.05)):
        t2 = to3d(tr, d_knee=dk, d_ankle=da)
        sens.append({"inset knee/ankle (cm)": f"{dk*100:.0f} / {da*100:.1f}",
                     **{lab: metrics(t2, m)["MPJPE"] for m, lab in rep.items()}})
    from revision.gt3d import D_KNEE, D_ANKLE
    qrows, qsumm, qhip = reference_quality()

    md = ["# 3D reference: quality, heading and per-axis errors (3D switch)\n",
          "Reference: `revision/gt3d.py` (joint centres from the ArUco marker poses; far hip constructed from the near hip marker). "
          "Metrics in m. MPJPE and RelMPJPE are P95-trimmed per joint as in Table 3; per-axis errors, lateral pelvis ATE and the "
          "observed-only MPJPE are untrimmed means. Networks: the five main seeds (divergence rule applied) of TCN Lite and the "
          "Transformer, trained on the 3D reference with ±15° rotation augmentation.\n",
          "## Reference quality (all 100 trials)\n",
          f"Hip-joint-centre separation {qhip['hip_sep_cm_mean']:.1f} cm on average, {qhip['hip_sep_over_hip_width_mean']:.3f} ± {qhip['sd']:.3f} of the tape hip width. "
          "Within-trial SD of segment lengths on frames where both markers were detected (a rigid segment would give 0):\n",
          fmt_table(qsumm, ["quantity", "mean", "SD", "max"], "{:.2f}"),
          "\n## Anchored at frame 0 (translation only; primary)\n",
          fmt_table(rows, cols),
          "\n## Anchored at frame 0 and yaw-aligned (secondary)\n",
          f"Walking-path heading of the reference relative to the camera X axis (line fit of the pelvis path): {gt_heading.mean():.2f} ± {gt_heading.std():.2f}° "
          f"(range {gt_heading.min():.1f} to {gt_heading.max():.1f}°). Fitted |yaw| correction per trial: "
          + "; ".join(f"{k} {v.mean():.1f}° (max {v.max():.1f}°)" for k, v in yaws.items()) + ".\n",
          fmt_table(rows_yaw, cols),
          f"\n## Sensitivity to the marker-to-joint-centre inset (MPJPE, m; main setting {D_KNEE*100:.1f} / {D_ANKLE*100:.1f} cm)\n",
          fmt_table(sens, ["inset knee/ankle (cm)"] + list(rep.values()))]
    (OUT / "eval3d.md").write_text("\n".join(md) + "\n")
    (OUT / "eval3d.json").write_text(json.dumps({"rows": rows, "rows_yaw": rows_yaw, "gt_heading_deg": gt_heading.tolist(),
                                                 "inset": sens, "reference_quality": qsumm, "hip": qhip,
                                                 "yaw_abs_deg": {k: v.tolist() for k, v in yaws.items()}}, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main3d() if GT_MODE == "3d" else main()
