"""
Stage-4 ablations on the current TCN Lite and Transformer (revision/abl_jobs_stage4.txt).

Each variant (3 seeds: 42, 1, 2) is scored on the TEST subjects, as Table 8. The paired
difference is taken against the main runs of the same seeds:
  runs/3d/<net>_aug<deg>_leg_abl_<variant>_s<seed>   vs   runs/3d/<net>_aug15_leg_s<seed>
Descriptive only; nothing here is used for selection. The divergence rule (best validation
loss > 3x the median of the network's main runs) flags failed runs, which are excluded.

Usage: GAIT_MAIN_TAG=leg .venv/bin/python -m revision.ablation4
Writes runs/revision3d_leg/ablation4.json and ablation4.md.
"""
import json

import numpy as np
from scipy import stats

import revision.common as C

SEEDS = (42, 1, 2)
LOSS = ["no_bias", "no_traj", "no_height", "no_bone", "no_smooth", "no_speed", "no_bias_traj", "mse_only"]
DESIGN = {"tcn": ["noleg", "noaug", "win15", "win50", "dil1"],
          "trans": ["noleg", "noaug", "win15", "win50", "noattn", "nolstm"]}
LABEL = {"no_bias": "without L_bias", "no_traj": "without L_traj", "no_height": "without L_height",
         "no_bone": "without L_bone", "no_smooth": "without L_smooth", "no_speed": "without L_speed",
         "no_bias_traj": "without L_bias and L_traj", "mse_only": "pose + displacement MSE only",
         "noleg": "no leg-length scaling", "noaug": "no rotation augmentation",
         "win15": "window 15 samples", "win50": "window 50 samples",
         "dil1": "no dilation (all 1)", "noattn": "no self-attention", "nolstm": "no BiLSTM"}


def score_dirs(items, split="test_subjects"):
    """items: {key: (net, run_dir)} -> {key: metrics}; cached like revision/arch_search.py."""
    cache_path = C.OUT / f"arch_scores_{split}.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = {}
    for key, (net, d) in items.items():
        ck = d / C.NET_CKPT[net]
        if not ((d / "DONE").exists() and ck.exists()):
            continue
        stamp = (d / "DONE").read_text().strip()
        if cache.get(str(d), {}).get("stamp") != stamp:
            todo[key] = (net, d, stamp, ck)
    if todo:
        for key, (net, _, _, ck) in todo.items():
            C.CKPTS[key] = {net: str(ck)}
        trials = C.build_trials(ana_cfgs={}, nets=tuple(todo), split_subset=split, cache=None)
        for key, (net, d, stamp, _) in todo.items():
            m = C.metrics(trials, f"{net}_{key}")
            cache[str(d)] = {"stamp": stamp, **{k: float(v) for k, v in m.items()},
                             "best_val": C.best_val(d, net)}
        cache_path.write_text(json.dumps(cache, indent=1))
    return {k: cache[str(d)] for k, (net, d) in items.items() if str(d) in cache}


def main():
    items = {}
    for net in ("tcn", "trans"):
        for s in SEEDS:
            items[f"{net}__main__s{s}"] = (net, C.run_dir(net, s))
            for v in LOSS + DESIGN[net]:
                aug = "0" if v == "noaug" else "15"
                items[f"{net}__{v}__s{s}"] = (net, C.run_dir(net, s, aug=aug, tag=f"abl_{v}"))
    sc = score_dirs(items)
    res, md = {}, ["# Ablations on the current TCN Lite and Transformer (test subjects, seeds 42, 1, 2)\n",
                   "Global and pelvis-relative MPJPE (cm, P95-trimmed); Δ = variant − main run of the same "
                   "seed (mean ± SD over seeds, paired t-test). Diverged: best validation loss > 3x the median "
                   "of the network's main runs (excluded).\n"]
    for net in ("tcn", "trans"):
        main_vals = [C.best_val(C.run_dir(net, s), net) for s in C.MAIN_SEEDS]
        med = float(np.median([v for v in main_vals if v is not None]))
        base = {s: sc[f"{net}__main__s{s}"] for s in SEEDS}
        md += [f"## {net}\n", f"Main runs (seeds 42, 1, 2): MPJPE {100 * np.mean([b['MPJPE'] for b in base.values()]):.2f}, "
               f"Rel. {100 * np.mean([b['RelMPJPE'] for b in base.values()]):.2f}\n",
               "| variant | n | diverged | MPJPE | Δ MPJPE | p | Rel. MPJPE | Δ Rel. | p |", "|---|---|---|---|---|---|---|---|---|"]
        res[net] = {}
        for v in LOSS + DESIGN[net]:
            ok, div = [], []
            for s in SEEDS:
                r = sc.get(f"{net}__{v}__s{s}")
                if r is None:
                    continue
                (div if r["best_val"] is not None and r["best_val"] > 3 * med else ok).append((s, r))
            row = {"n": len(ok), "diverged": [s for s, _ in div]}
            cells = []
            for m in ("MPJPE", "RelMPJPE"):
                d = np.array([r[m] - base[s][m] for s, r in ok])
                x = np.array([r[m] for s, r in ok])
                p = stats.ttest_rel(x, x - d).pvalue if len(d) > 1 else float("nan")
                row[m] = float(x.mean()) if len(x) else float("nan")
                row["d_" + m] = float(d.mean()) if len(d) else float("nan")
                row["sd_d_" + m] = float(d.std(ddof=1)) if len(d) > 1 else float("nan")
                row["p_" + m] = float(p)
                cells += [f"{100 * row[m]:.2f}", f"{100 * row['d_' + m]:+.2f} ± {100 * row['sd_d_' + m]:.2f}", f"{p:.3f}"]
            res[net][v] = row
            md.append(f"| {LABEL[v]} | {row['n']} | {len(div)} | " + " | ".join(cells) + " |")
        md.append("")
    (C.OUT / "ablation4.json").write_text(json.dumps(res, indent=1))
    (C.OUT / "ablation4.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
