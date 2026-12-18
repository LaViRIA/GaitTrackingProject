# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Score the TransPose-style runs against TCN Lite with the metrics of the paper.

Run from the code repository root:
  GAIT_GT_MODE=3d .venv/bin/python -m revision.eval_transpose [val|test]
  TP_FUSION=ve ...   velocity network (Trans-B2) only, without the supporting-foot branch
  TP_FUSION=foot ... supporting-foot branch (Trans-B1) only, without the velocity network

val : both variants on the 5 validation subjects -> the variant is selected here
      (lowest mean validation MPJPE; within 1 SE, the one with fewer parameters).
test: the selected variant (and, for information, the other one) on the 20 test trials,
      next to the 5 main TCN Lite runs on the same trials (Welch and seed-paired t-tests).
Runs: runs/3d/transpose/<variant>_aug15_s<seed>/ (revision/run_transpose.sh).
Writes runs/revision3d_leg/transpose_<split>[_ve|_foot].json and .md. Sec. IV-B uses
transpose_val_foot and transpose_val_ve (validation: each translation branch alone),
transpose_test (fused translation, Table IV) and transpose_test_ve (velocity network only).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
EXP = ROOT / "runs" / "3d" / "transpose"
OUT = ROOT / "runs" / "revision3d_leg"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

import revision.common as C  # noqa: E402

import models.nn_transpose as TP  # noqa: E402

SEEDS = (42, 1, 2, 3, 4)
SPARES = (5, 6, 7)
VARIANTS = ("tp", "tps")
LABEL = {"tp": "TransPose widths (256/64/64/256)", "tps": "quarter widths (64/16/16/64)"}


def run_dir(v, s):
    return EXP / f"{v}_aug15_s{s}"


def ckpt(v, s):
    return run_dir(v, s) / "nn-results/transpose/checkpoints/best_transpose.pt"


def best_val(v, s):
    """Best validation loss of a finished run, from its checkpoint (6 decimals, as the log prints it)."""
    if not (run_dir(v, s) / "DONE").exists() or not ckpt(v, s).exists():
        return None
    val = torch.load(ckpt(v, s), map_location="cpu", weights_only=False).get("val_loss")
    return float(f"{float(val):.6f}") if val is not None else None


def kept_runs(v):
    """Divergence rule of the paper: best validation loss > 3x the median -> replaced by a spare."""
    vals = {s: best_val(v, s) for s in SEEDS}
    done = [x for x in vals.values() if x is not None]
    if not done:
        return [], []
    med = float(np.median(done))
    keep, div, spares = [], [], iter(SPARES)
    for s in SEEDS:
        if vals[s] is None:
            continue
        if vals[s] > C.DIVERGED_FACTOR * med:
            div.append(s)
            for sp in spares:
                vs = best_val(v, sp)
                if vs is not None and vs <= C.DIVERGED_FACTOR * med:
                    keep.append(sp)
                    break
        else:
            keep.append(s)
    return keep, div


def load_tp(path):
    ck = torch.load(path, map_location=C.DEVICE, weights_only=False)
    cfg = ck.get("config") or {}
    model = TP.TransPoseLeg(input_dim=28, **(cfg.get("arch") or {})).to(C.DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    model.gt_mode = cfg.get("gt_mode", "3d")
    return model, C._norm_stats(ck, path), int(cfg.get("window_size", 25))


def drift(trials, name):
    ates, ends = [], []
    for t in trials:
        v = t["valid"][name]
        hip = t["preds"][name][:, :2].mean(1)
        e = np.linalg.norm(hip[v] - t["gt"][v][:, :2].mean(1), axis=1)
        ates.append(e.mean())
        ends.append(e[-1])
    return float(np.mean(ates)), float(np.mean(ends))


def main(split):
    subset = "val_subjects" if split == "val" else "test_subjects"
    # TP_FUSION=ve: velocity network only (Trans-B2), chosen on validation after the fused
    # TransPose translation drifted; the default is the fused translation of TransPose.
    fusion = os.environ.get("TP_FUSION", "fused")
    if fusion == "ve":
        TP.S_LO, TP.S_HI = 2.0, 3.0  # contact weight w = 0: velocity network only
    elif fusion == "foot":
        TP.S_LO, TP.S_HI = -2.0, -1.0  # contact weight w = 1: supporting foot only
    elif fusion != "fused":
        raise SystemExit(f"TP_FUSION must be fused, ve or foot, got {fusion!r}")
    split = split + ("" if fusion == "fused" else f"_{fusion}")
    # the TransPose runs go through the "ttl" slot of build_trials with the TCN predictor
    C.LOADERS["ttl"] = load_tp
    C.PREDICT["ttl"] = C.PREDICT["tcn"]
    runs = {v: kept_runs(v) for v in VARIANTS}
    C.CKPTS = {}
    for v, (keep, _) in runs.items():
        for s in keep:
            C.CKPTS[f"{v}s{s}"] = {"ttl": str(ckpt(v, s))}
    tcn_seeds = [s for s, _ in C.main_runs("tcn")[0]]
    for s in tcn_seeds:
        C.CKPTS[f"tcns{s}"] = {"tcn": str(C.run_dir("tcn", s) / C.NET_CKPT["tcn"])}
    trials = C.build_trials(ana_cfgs={}, nets=tuple(C.CKPTS), split_subset=subset, cache=None)

    def score(name):
        m = C.metrics(trials, name)
        m["ATE"], m["END"] = drift(trials, name)
        return m

    res = {"split": subset, "tcn": {s: score(f"tcn_tcns{s}") for s in tcn_seeds}}
    params = {}
    for v, (keep, div) in runs.items():
        res[v] = {"diverged": div, "seeds": {s: score(f"ttl_{v}s{s}") for s in keep}}
        if keep:
            params[v] = load_tp(ckpt(v, keep[0]))[0].count_parameters()
    res["params"] = params

    def summ(d):
        a = {k: np.array([r[k] for r in d.values()]) for k in ("MPJPE", "RelMPJPE", "ATE", "END")}
        return {k: (float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")) for k, x in a.items()}

    md = [f"# TransPose-style network vs TCN Lite ({subset})\n",
          "P95-trimmed global and pelvis-relative MPJPE (cm), mean ± SD over seeds; ATE: mean pelvis "
          "position error; END: pelvis error at the last frame (cm).\n",
          "| model | params | seeds (diverged) | MPJPE | Rel. MPJPE | ATE | END |", "|---|---|---|---|---|---|---|"]
    n_tcn = C.load_tcn(C.run_dir("tcn", tcn_seeds[0]) / C.NET_CKPT["tcn"])[0]
    n_tcn = sum(p.numel() for p in n_tcn.parameters() if p.requires_grad)
    rows = [("TCN Lite (paper)", n_tcn, f"{tcn_seeds}", summ(res["tcn"]))]
    for v in VARIANTS:
        if res[v]["seeds"]:
            rows.append((f"TransPose-style, {LABEL[v]}", params[v],
                         f"{list(res[v]['seeds'])} ({res[v]['diverged']})", summ(res[v]["seeds"])))
    for name, p, sd, s in rows:
        md.append(f"| {name} | {p:,} | {sd} | " + " | ".join(
            f"{100 * s[k][0]:.2f} ± {100 * s[k][1]:.2f}" for k in ("MPJPE", "RelMPJPE", "ATE", "END")) + " |")

    if split.startswith("val") and fusion != "fused":
        md.append("\nValidation scores of one translation branch alone (Sec. IV-B); the variant is selected "
                  "with the fused translation (transpose_val).")
    elif split.startswith("val"):
        sel = {}
        for v in VARIANTS:
            x = np.array([r["MPJPE"] for r in res[v]["seeds"].values()])
            if len(x):
                sel[v] = (x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)
        best = min(sel, key=lambda v: sel[v][0])
        ok = [v for v in sel if sel[v][0] <= sel[best][0] + sel[best][1]]
        res["selected"] = min(ok, key=lambda v: params[v])
        md.append(f"\nSelected on validation (lowest mean MPJPE; within 1 SE, fewest parameters): "
                  f"**{res['selected']}** ({LABEL[res['selected']]}).")
    else:
        md.append("\nComparison with TCN Lite on the test trials:")
        for v in VARIANTS:
            d = res[v]["seeds"]
            if not d:
                continue
            for k in ("MPJPE", "RelMPJPE"):
                a = np.array([r[k] for r in d.values()])
                b = np.array([r[k] for r in res["tcn"].values()])
                w = stats.ttest_ind(a, b, equal_var=False).pvalue
                common = [s for s in d if s in res["tcn"]]
                pd = (np.array([d[s][k] - res["tcn"][s][k] for s in common]))
                pp = stats.ttest_1samp(pd, 0).pvalue if len(pd) > 1 else float("nan")
                md.append(f"- {v} {k}: Δ = {100 * (a.mean() - b.mean()):+.2f} cm (Welch p = {w:.3f}); "
                          f"seed-paired Δ = {100 * pd.mean():+.2f} ± {100 * pd.std(ddof=1):.2f} (p = {pp:.3f}, n = {len(pd)})")
    (OUT / f"transpose_{split}.json").write_text(json.dumps(res, indent=1, default=str))
    (OUT / f"transpose_{split}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val")
