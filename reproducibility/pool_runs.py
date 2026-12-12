#!/usr/bin/env python
"""Pool multi-seed runs from one or more machines: the effect of the GPU model (Supplementary Section S7).

Usage (from the package root):
    python reproducibility/pool_runs.py reference_results/rtx*            # the paper's 15 runs
    python reproducibility/pool_runs.py reference_results/rtx* runs       # ... plus your own runs/
    python reproducibility/pool_runs.py runs --out runs                   # your runs only

Each argument is a folder holding seed_<s>/eval.log (the layout written by
reproducibility/multiseed.sh); the folder name labels the machine. Writes
runs.csv (one row per machine x seed x method) and summary.txt (pooled and
per-machine statistics, ANOVA, paired TCN Lite vs. Transformer test) to --out
when given, and always prints the summary.
A run is diverged, and excluded, when its global MPJPE exceeds 0.5 m.
Parses both the Spanish and the English log formats of the evaluator.
"""
import re, csv, argparse
from pathlib import Path
import numpy as np
from scipy import stats

METHODS = ["Static", "Oracle", "TCN Lite", "TTL Lite", "Transformer", "Analytical"]
NETS = METHODS[:-1]
SEQ = ["TCN Lite", "TTL Lite", "Transformer"]
BLOCKS = ["rel_mpjpe", "mpjpe", "mae", "rmse"]  # order of the GENERAL lines in the log
DIVERGED = 0.5


def parse_log(path):
    txt = Path(path).read_text(errors="replace")
    gen = re.findall(r"^\s+GENERAL\s+(.*)$", txt, re.M)
    if len(gen) < 4:
        raise ValueError(f"{path}: expected 4 GENERAL lines, found {len(gen)}")
    out = {b: dict(zip(METHODS, [float(v) for v in re.findall(r"(-?\d+\.\d+)\s*m", line)]))
           for b, line in zip(BLOCKS, gen[:4])}
    m = re.search(r"(?:PivotNet classification accuracy|Exactitud de Clasificación PivotNet):\s*([\d.]+)%", txt)
    out["pivot_acc"] = float(m.group(1)) if m else None
    return out


def msd(v):
    v = np.asarray(v, float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("dirs", nargs="+", type=Path, help="machine folders holding seed_<s>/eval.log")
    ap.add_argument("--out", type=Path, help="folder for runs.csv and summary.txt")
    a = ap.parse_args()
    machines, runs = [], {}
    for d in a.dirs:
        logs = sorted(d.glob("seed_*/eval.log"), key=lambda p: int(p.parent.name[5:]))
        if not logs:
            ap.error(f"{d}: no seed_<s>/eval.log found")
        g = d.resolve().name
        if g in machines:
            ap.error(f"two folders are named {g}; machine labels must be distinct")
        machines.append(g)
        for p in logs:
            runs[(g, int(p.parent.name[5:]))] = parse_log(p)
    SEEDS = sorted({s for _, s in runs}, key=lambda s: [k[1] for k in runs].index(s))
    ok = lambda k, m: runs[k]["mpjpe"][m] <= DIVERGED

    if a.out:
      a.out.mkdir(parents=True, exist_ok=True)
      with open(a.out / "runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["machine", "seed", "method", "mpjpe_m", "mae_m", "rmse_m", "rel_mpjpe_m",
                    "delta_mpjpe_pct", "diverged", "pivot_acc_pct"])
        for (g, s), r in runs.items():
            A = r["mpjpe"]["Analytical"]
            for m in METHODS:
                w.writerow([g, s, m] + [f"{r[b][m]:.4f}" for b in ["mpjpe", "mae", "rmse", "rel_mpjpe"]]
                           + [f"{(A - r['mpjpe'][m]) / A * 100:.2f}", int(not ok((g, s), m)), r["pivot_acc"]])

    L = []
    p = L.append
    p(f"Machines: {', '.join(machines)}; seeds {SEEDS}; {len(runs)} runs")
    p("Diverged (global MPJPE > 0.5 m, excluded): " + ", ".join(
        f"{m} {g} seed {s} ({runs[(g, s)]['mpjpe'][m]:.3f} m)" for (g, s) in runs for m in NETS if not ok((g, s), m)))
    an = {(b, runs[k][b]["Analytical"]) for k in runs for b in BLOCKS}
    p("Analytical (deterministic): " + ", ".join(f"{b} {v:.4f}" for b, v in sorted(an)))
    acc = [r["pivot_acc"] for r in runs.values() if r["pivot_acc"] is not None]
    p(f"PivotNet in-pipeline accuracy: {np.mean(acc):.2f} +/- {np.std(acc, ddof=1):.2f} % (n={len(acc)})")

    def vals(b, m, g=None):
        return [runs[k][b][m] for k in runs if ok(k, m) and (g is None or k[0] == g)]

    p("\n== Pooled over all machines: mean +/- SD [min-max] (m); delta = MPJPE reduction vs. analytical, per run")
    for m in NETS:
        v = vals("mpjpe", m)
        d = [(runs[k]["mpjpe"]["Analytical"] - runs[k]["mpjpe"][m]) / runs[k]["mpjpe"]["Analytical"] * 100 for k in runs if ok(k, m)]
        cells = [f"{b} {msd(vals(b, m))[0]:.4f}+/-{msd(vals(b, m))[1]:.4f}" for b in ["mpjpe", "mae", "rmse", "rel_mpjpe"]]
        p(f"  {m:<12} n={len(v):2d}  " + "  ".join(cells) + f"  [{min(v):.4f}-{max(v):.4f}]  delta {msd(d)[0]:+.2f}+/-{msd(d)[1]:.2f} %")

    p("\n== Per machine, global MPJPE mean +/- SD (m), and one-way ANOVA across machines")
    for m in NETS:
        cells = [f"{g}: {msd(vals('mpjpe', m, g))[0]:.4f}+/-{msd(vals('mpjpe', m, g))[1]:.4f} (n={len(vals('mpjpe', m, g))})" for g in machines]
        groups = lambda b: [vals(b, m, g) for g in machines]
        ps = [f"{b} p={stats.f_oneway(*groups(b)).pvalue:.2f}" for b in BLOCKS] \
            if len(machines) > 1 and all(len(x) > 1 for x in groups("mpjpe")) else ["n/a (needs 2+ machines with 2+ runs)"]
        p(f"  {m:<12} " + " | ".join(cells) + " | ANOVA " + ", ".join(ps))

    common = [s for s in SEEDS if all((g, s) in runs for g in machines)]
    p(f"\n== Two-way ANOVA without replication (seed x machine), global MPJPE, seeds common to all machines {common}")
    for m in NETS:
        if len(machines) < 2 or len(common) < 2:
            p("  n/a (needs 2+ machines and 2+ common seeds)"); break
        if any(not ok((g, s), m) for g in machines for s in common):
            p(f"  {m:<12} skipped (diverged runs)"); continue
        Y = np.array([[runs[(g, s)]["mpjpe"][m] for s in common] for g in machines])
        a_, b_ = Y.shape; mu = Y.mean()
        ssg = b_ * ((Y.mean(1) - mu) ** 2).sum(); sss = a_ * ((Y.mean(0) - mu) ** 2).sum()
        sse = ((Y - mu) ** 2).sum() - ssg - sss; dfe = (a_ - 1) * (b_ - 1)
        pg = stats.f.sf(ssg / (a_ - 1) / (sse / dfe), a_ - 1, dfe); ps = stats.f.sf(sss / (b_ - 1) / (sse / dfe), b_ - 1, dfe)
        p(f"  {m:<12} machine p={pg:.3f}  seed p={ps:.4f}")

    p("\n== Paired TCN Lite - Transformer, global MPJPE, runs matched by machine and seed")
    ks = [k for k in runs if ok(k, "Transformer")]
    t = np.array([runs[k]["mpjpe"]["TCN Lite"] for k in ks]); tr = np.array([runs[k]["mpjpe"]["Transformer"] for k in ks])
    p(f"  n={len(ks)}  diff {msd(t - tr)[0]:+.4f}+/-{msd(t - tr)[1]:.4f} m  Transformer lower in {int((t > tr).sum())}/{len(ks)}"
      + (f"  t-test p={stats.ttest_rel(t, tr).pvalue:.2e}  Wilcoxon p={stats.wilcoxon(t, tr).pvalue:.2e}" if len(ks) > 2 else ""))

    p("\n== Per run: best sequence model, and sequence models worse than the analytical pipeline")
    for k, r in runs.items():
        cand = [m for m in SEQ if ok(k, m)]
        best = min(cand, key=lambda m: r["mpjpe"][m])
        worse = [f"{m} {r['mpjpe'][m]:.4f}" for m in cand if r["mpjpe"][m] >= r["mpjpe"]["Analytical"]]
        p(f"  {k[0]:<22} seed {k[1]:<2}  best {best:<11}" + (f"  WORSE THAN ANALYTICAL: {', '.join(worse)}" if worse else ""))

    v = vals("mpjpe", "TCN Lite"); mu = np.mean(v)
    k = min((k for k in runs), key=lambda k: abs(runs[k]["mpjpe"]["TCN Lite"] - mu))
    p(f"\nTCN Lite run closest to the pooled mean ({mu:.4f} m): {k[0]} seed {k[1]} ({runs[k]['mpjpe']['TCN Lite']:.4f} m)")
    if a.out:
        (a.out / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
