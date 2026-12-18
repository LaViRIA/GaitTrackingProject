#!/usr/bin/env python
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""Aggregate evaluate_full_neural_vs_analytical.py logs over several training seeds.

Usage (from the repository root):
    .venv/bin/python reproducibility/aggregate_seeds.py runs/3d_eval_leg/slot[0-9]* \
        [--json runs/revision3d_leg/aggregate3d.json]

Each run directory must contain eval.log (as produced by revision/eval_seeds3d.py in
runs/3d_eval_leg/slot<k>/). The divergence rule of the paper (validation loss, Sec. III-G) is
applied before, when revision/eval_seeds3d.py assembles the slots, so every run is kept here.
--diverged-above <m> additionally excludes a network's run whose global test MPJPE exceeds <m>
metres (not used for the paper).
"""
import re, json, argparse
from pathlib import Path
import numpy as np

METHODS = ["Static", "Oracle", "TCN Lite", "TTL Lite", "Transformer", "Analytical"]
BLOCKS = ["rel_mpjpe", "mpjpe", "mae", "rmse"]  # order of GENERAL lines in the log
CKPTS = {
    "PivotNet": "nn-results/pivot_classifier/checkpoints/best_pivot_classifier.pt",
    "Static": "nn-results/static_pivot/checkpoints/best_static_model.pt",
    "TCN Lite": "nn-results/tcn_lite/checkpoints/best_tcn_lite.pt",
    "TTL Lite": "nn-results/ttl_lite/checkpoints/best_ttl_lite.pt",
    "Transformer": "nn-results/transformer_multitask/checkpoints/best_multitask_model_trans.pt",
}


def parse_log(path):
    txt = Path(path).read_text(errors="replace")
    gen = re.findall(r"^\s+GENERAL\s+(.*)$", txt, re.M)
    if len(gen) < 4:
        raise ValueError(f"{path}: expected 4 GENERAL lines, found {len(gen)}")
    out = {}
    for name, line in zip(BLOCKS, gen[:4]):
        vals = [float(v) for v in re.findall(r"(-?\d+\.\d+)\s*m", line)]
        out[name] = dict(zip(METHODS, vals))
    m = re.search(r"PivotNet classification accuracy:\s*([\d.]+)%", txt)
    out["pivot_acc"] = float(m.group(1)) if m else None
    return out


def ckpt_epochs(d):
    import torch
    ep = {}
    for k, rel in CKPTS.items():
        p = Path(d) / rel
        if p.exists():
            c = torch.load(p, map_location="cpu", weights_only=False)
            ep[k] = c.get("epoch") if isinstance(c, dict) else None
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--diverged-above", type=float, default=float("inf"),
                    help="exclude a network's run whose global MPJPE (m) exceeds this (default: keep every run)")
    a = ap.parse_args()

    runs = {}
    for d in a.dirs:
        log = Path(d) / "eval.log"
        if not log.exists():
            print(f"skip {d}: no eval.log"); continue
        try:
            r = parse_log(log)
        except ValueError as e:
            print(f"skip {d}: {e}"); continue
        r["epochs"] = ckpt_epochs(d)
        name = Path(d).name
        if name in runs:
            name = f"{Path(d).parent.name}/{name}"
        runs[name] = r
    seeds = sorted(runs, key=lambda s: (int(re.sub(r"\D", "", Path(s).name) or 0), s))
    n = len(seeds)
    print(f"Runs aggregated (n={n}): {', '.join(seeds)}\n")

    thr = a.diverged_above
    diverged = {m: [s for s in seeds if runs[s]["mpjpe"][m] > thr] for m in METHODS if m not in ("Static", "Oracle", "Analytical")}
    if any(diverged.values()):
        print(f"Diverged runs (global MPJPE > {thr} m), excluded from mean/SD:")
        for m, ss in diverged.items():
            for s in ss:
                print(f"  {m} {s}: {runs[s]['mpjpe'][m]:.3f} m")
        print()
    def kept(m):
        return [s for s in seeds if s not in diverged.get(m, [])]

    summary = {}
    for blk in BLOCKS:
        print(f"== {blk} (m) ==")
        hdr = f"{'method':<12} " + " ".join(f"{s[-9:]:>9} " for s in seeds) + f" {'n':>3} {'mean':>8} {'SD':>7} {'min':>7} {'max':>7}"
        print(hdr)
        summary[blk] = {}
        for m in METHODS:
            allv = np.array([runs[s][blk][m] for s in seeds])
            v = np.array([runs[s][blk][m] for s in kept(m)])
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            summary[blk][m] = {"values": allv.tolist(), "n": len(v), "excluded": diverged.get(m, []),
                               "mean": v.mean(), "sd": sd, "min": v.min(), "max": v.max()}
            line = f"{m:<12} " + " ".join(f"{x:9.4f}" + ("*" if s in diverged.get(m, []) else " ") for x, s in zip(allv, seeds)) \
                + f" {len(v):3d} {v.mean():8.4f} {sd:7.4f} {v.min():7.4f} {v.max():7.4f}"
            print(line)
        print()
    if any(diverged.values()):
        print("(* = diverged run, not included in n/mean/SD/min/max)\n")

    # relative improvement vs analytical, per seed then mean ± SD
    print("== Δ global MPJPE vs analytical (%), computed per seed ==")
    summary["delta_mpjpe_pct"] = {}
    for m in METHODS[:-1]:
        d = np.array([(runs[s]["mpjpe"]["Analytical"] - runs[s]["mpjpe"][m]) / runs[s]["mpjpe"]["Analytical"] * 100 for s in kept(m)])
        sd = d.std(ddof=1) if len(d) > 1 else 0.0
        summary["delta_mpjpe_pct"][m] = {"values": d.tolist(), "mean": d.mean(), "sd": sd}
        print(f"{m:<12} {d.mean():+7.2f} ± {sd:5.2f}   [" + ", ".join(f"{x:+.1f}" for x in d) + "]")

    print("\n== Winner (lowest global MPJPE among NN) per seed ==")
    nn = ["TCN Lite", "TTL Lite", "Transformer"]
    for s in seeds:
        best = min(nn, key=lambda m: runs[s]["mpjpe"][m])
        print(f"  {s}: {best}  (" + ", ".join(f"{m} {runs[s]['mpjpe'][m]:.4f}" for m in nn) + ")")

    # comparisons between networks: Welch t-test over the kept runs of each network (a seed does not
    # pair runs of different architectures, so the runs are treated as independent samples)
    try:
        from scipy.stats import ttest_ind
    except Exception as e:
        ttest_ind = None
        print("  (stats unavailable:", e, ")")
    for blk, label in (("mpjpe", "global MPJPE"), ("rel_mpjpe", "pelvis-relative MPJPE")):
        print(f"\n== Differences between networks ({label}, Welch t-test over runs) ==")
        for a_, b_ in (("TCN Lite", "Transformer"), ("TCN Lite", "TTL Lite"), ("Transformer", "TTL Lite")):
            xa = np.array([runs[s][blk][a_] for s in kept(a_)])
            xb = np.array([runs[s][blk][b_] for s in kept(b_)])
            if len(xa) > 1 and len(xb) > 1 and ttest_ind is not None:
                p = ttest_ind(xa, xb, equal_var=False).pvalue
                print(f"  {a_} − {b_}: {100 * (xa.mean() - xb.mean()):+.2f} cm (n = {len(xa)}, {len(xb)}), Welch p = {p:.3g}")

    print("\n== Best epochs per seed ==")
    for s in seeds:
        print(f"  {s}: " + ", ".join(f"{k} {v}" for k, v in runs[s]["epochs"].items()) + f" | PivotNet acc {runs[s]['pivot_acc']}%")
    acc = np.array([runs[s]["pivot_acc"] for s in seeds if runs[s]["pivot_acc"] is not None])
    if len(acc) > 1:
        summary["pivot_acc"] = {"values": acc.tolist(), "mean": acc.mean(), "sd": acc.std(ddof=1)}
        print(f"  PivotNet test accuracy over runs: {acc.mean():.1f} ± {acc.std(ddof=1):.1f} % (mean ± SD)")

    if a.json:
        Path(a.json).write_text(json.dumps({"seeds": seeds, "runs": runs, "summary": summary}, indent=2, default=float))
        print(f"\nSaved {a.json}")


if __name__ == "__main__":
    main()
