"""
Evaluation against the 3D optical reference (revision/gt3d.py), Section 4.8 and Table S5:

  * reference quality (hip-centre separation, within-trial SD of the segment lengths), over the
    100 trials of the training and test subjects;
  * the five main seeds of TCN Lite and the Transformer and the analytical pipeline, anchored at
    the first frame and additionally yaw-aligned, with per-axis errors and the lateral pelvis ATE;
  * the sensitivity of the results to the joint-centre insets of the reference (d_knee, d_ankle).

Metrics as in the paper: MPJPE (P95-trimmed, as in Table 4), pelvis-relative MPJPE, untrimmed MPJPE.

Usage: .venv/bin/python -m revision.eval3d
"""
import copy
import json

import numpy as np

import revision.common as C
from revision.common import GT_MODE, OUT, build_trials, metrics, fmt_table
from revision.gt3d import build_gt3d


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
            C.CKPTS[k] = {net: str(d / C.NET_CKPT[net])}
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
    # every method scored on the same frames: those valid for all methods of the trial
    tcf = []
    for t in tr:
        t2 = dict(t)
        m = np.logical_and.reduce([t["valid"][k] for k in t["preds"]])
        t2["valid"] = {k: m for k in t["preds"]}
        tcf.append(t2)
    rows_cf = [{"Method": r["Method"], "MPJPE": r["MPJPE"], "MPJPE_untrimmed": r["MPJPE_untrimmed"]} for r in table(tcf)]
    n_cf = int(sum(t["valid"]["analytical"].sum() for t in tcf))
    tya = yaw_align(tr)
    rows_yaw = table(tya)
    yaws = {}
    for key, pre in (("Analytical", "analytical"), ("TCN Lite", "tcn_"), ("Transformer", "trans_")):
        yaws[key] = np.abs([t["yaw"][m] for t in tya for m in t.get("yaw", {}) if m.startswith(pre)])
    gt_heading = np.array([np.degrees(np.arctan(np.polyfit(t["gt"][:, :2].mean(1)[:, 0], t["gt"][:, :2].mean(1)[:, 1], 1)[0]))
                           for t in tr])
    sens = []
    st, sr = C.released_seed("tcn"), C.released_seed("trans")
    rep = {"analytical": "Analytical", runs[f"tcnmain_s{st}"]: f"TCN Lite s{st} (released)",
           runs[f"transmain_s{sr}"]: f"Transformer s{sr} (released)"}
    for dk, da in ((0.0, 0.0), (0.03, 0.02), (0.05, 0.035), (0.07, 0.05)):
        t2 = to3d(tr, d_knee=dk, d_ankle=da)
        sens.append({"inset knee/ankle (cm)": f"{dk*100:.0f} / {da*100:.1f}",
                     **{lab: metrics(t2, m)["MPJPE"] for m, lab in rep.items()}})
    from revision.gt3d import D_KNEE, D_ANKLE
    qrows, qsumm, qhip = reference_quality()

    md = ["# 3D reference: quality, heading and per-axis errors (3D switch)\n",
          "Reference: `revision/gt3d.py` (joint centres from the ArUco marker poses; far hip constructed from the near hip marker). "
          "Metrics in m. MPJPE and RelMPJPE are P95-trimmed per joint as in Table 4; per-axis errors, lateral pelvis ATE and the "
          "observed-only MPJPE are untrimmed means. Networks: the five main seeds (divergence rule applied) of TCN Lite and the "
          "Transformer, trained on the 3D reference with ±15° rotation augmentation.\n",
          "## Reference quality (all 100 trials)\n",
          f"Hip-joint-centre separation {qhip['hip_sep_cm_mean']:.1f} cm on average, {qhip['hip_sep_over_hip_width_mean']:.3f} ± {qhip['sd']:.3f} of the tape hip width. "
          "Within-trial SD of segment lengths on frames where both markers were detected (a rigid segment would give 0):\n",
          fmt_table(qsumm, ["quantity", "mean", "SD", "max"], "{:.2f}"),
          "\n## Anchored at frame 0 (translation only; primary)\n",
          fmt_table(rows, cols),
          f"\n## Common frames: every method on the {n_cf} frames valid for all methods (trimmed and untrimmed MPJPE, m)\n",
          fmt_table(rows_cf, ["Method", "MPJPE", "MPJPE_untrimmed"]),
          "\n## Anchored at frame 0 and yaw-aligned (secondary)\n",
          f"Walking-path heading of the reference relative to the camera X axis (line fit of the pelvis path): {gt_heading.mean():.2f} ± {gt_heading.std():.2f}° "
          f"(range {gt_heading.min():.1f} to {gt_heading.max():.1f}°). Fitted |yaw| correction per trial: "
          + "; ".join(f"{k} {v.mean():.1f}° (max {v.max():.1f}°)" for k, v in yaws.items()) + ".\n",
          fmt_table(rows_yaw, cols),
          f"\n## Sensitivity to the marker-to-joint-centre inset (MPJPE, m; main setting {D_KNEE*100:.1f} / {D_ANKLE*100:.1f} cm)\n",
          fmt_table(sens, ["inset knee/ankle (cm)"] + list(rep.values()))]
    (OUT / "eval3d.md").write_text("\n".join(md) + "\n")
    (OUT / "eval3d.json").write_text(json.dumps({"rows": rows, "rows_common_frames": rows_cf, "frames_common": n_cf, "rows_yaw": rows_yaw, "gt_heading_deg": gt_heading.tolist(),
                                                 "inset": sens, "reference_quality": qsumm, "hip": qhip,
                                                 "yaw_abs_deg": {k: v.tolist() for k, v in yaws.items()}}, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main3d()
