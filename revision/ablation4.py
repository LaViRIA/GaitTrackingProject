# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Stage-4 ablations on the current TCN Lite and Transformer (revision/abl_jobs_stage4.txt).

Each variant (3 seeds: 42, 1, 2) is scored on the TEST subjects, as the ablation table (Secs. III-F and IV-G). The paired
difference is taken against the main runs of the same seeds:
  runs/3d/<net>_aug<deg>_leg_abl_<variant>_s<seed>   vs   runs/3d/<net>_aug15_leg_s<seed>
Descriptive only; nothing here is used for selection. The divergence rule (best validation
loss > 3x the median of the network's main runs) flags failed runs, which are excluded.

Usage: .venv/bin/python -m revision.ablation4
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
        if cache.get(str(d), {}).get("stamp") != stamp or "ATE" not in cache[str(d)]:
            todo[key] = (net, d, stamp, ck)
    if todo:
        for key, (net, _, _, ck) in todo.items():
            C.CKPTS[key] = {net: str(ck)}
        trials = C.build_trials(ana_cfgs={}, nets=tuple(todo), split_subset=split, cache=None)
        for key, (net, d, stamp, _) in todo.items():
            m = C.metrics(trials, f"{net}_{key}")
            ates, ends = [], []
            for t in trials:  # pelvis drift: mean and final error of the mid-hip trajectory
                vv = t["valid"][f"{net}_{key}"]
                hip = t["preds"][f"{net}_{key}"][:, :2].mean(1)
                e = np.linalg.norm(hip[vv] - t["gt"][vv][:, :2].mean(1), axis=1)
                ates.append(e.mean())
                ends.append(e[-1])
            cache[str(d)] = {"stamp": stamp, **{k: float(v) for k, v in m.items()},
                             "best_val": C.best_val(d, net), "ATE": float(np.mean(ates)), "END": float(np.mean(ends))}
        cache_path.write_text(json.dumps(cache, indent=1))
    return {k: cache[str(d)] for k, (net, d) in items.items() if str(d) in cache}


def main():
    items, mains = {}, {}
    for net in ("tcn", "trans"):
        mains[net] = [s for s, _ in C.main_runs(net)[0]]
        for s in set(mains[net]) | set(SEEDS):
            items[f"{net}__main__s{s}"] = (net, C.run_dir(net, s))
        for s in SEEDS:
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
        base = {
            s: sc[f"{net}__main__s{s}"]
            for s in SEEDS
            if f"{net}__main__s{s}" in sc
            and (sc[f"{net}__main__s{s}"]["best_val"] is None or sc[f"{net}__main__s{s}"]["best_val"] <= 3 * med)
        }
        md += [f"## {net}\n", f"Main runs (seeds {list(base)}): MPJPE {100 * np.mean([b['MPJPE'] for b in base.values()]):.2f}, "
               f"Rel. {100 * np.mean([b['RelMPJPE'] for b in base.values()]):.2f}\n",
               "| variant | n | diverged | MPJPE | Δ MPJPE | p | Rel. MPJPE | Δ Rel. | p | ATE | endpoint |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        full = [sc[f"{net}__main__s{s}"] for s in mains[net]]
        res[net] = {"full": {"n": len(full), "seeds": mains[net], **{k: float(np.mean([r[k] for r in full])) for k in ("MPJPE", "RelMPJPE", "ATE", "END")},
                             "sd_MPJPE": float(np.std([r["MPJPE"] for r in full], ddof=1)),
                             "sd_RelMPJPE": float(np.std([r["RelMPJPE"] for r in full], ddof=1))}}
        f = res[net]["full"]
        md.append(f"| full loss (main runs, seeds {mains[net]}) | {f['n']} | 0 | {100 * f['MPJPE']:.2f} ± {100 * f['sd_MPJPE']:.2f} | — | — | "
                  f"{100 * f['RelMPJPE']:.2f} ± {100 * f['sd_RelMPJPE']:.2f} | — | — | {100 * f['ATE']:.1f} | {100 * f['END']:.1f} |")
        for v in LOSS + DESIGN[net]:
            ok, div = [], []
            for s in SEEDS:
                r = sc.get(f"{net}__{v}__s{s}")
                if r is None or s not in base:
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
            for m in ("ATE", "END"):
                row[m] = float(np.mean([r[m] for s, r in ok])) if ok else float("nan")
            row["sd_MPJPE"] = float(np.std([r["MPJPE"] for s, r in ok], ddof=1)) if len(ok) > 1 else float("nan")
            row["sd_RelMPJPE"] = float(np.std([r["RelMPJPE"] for s, r in ok], ddof=1)) if len(ok) > 1 else float("nan")
            cells[0] = f"{100 * row['MPJPE']:.2f} ± {100 * row['sd_MPJPE']:.2f}"
            cells[3] = f"{100 * row['RelMPJPE']:.2f} ± {100 * row['sd_RelMPJPE']:.2f}"
            res[net][v] = row
            md.append(f"| {LABEL[v]} | {row['n']} | {len(div)} | " + " | ".join(cells) + f" | {100 * row['ATE']:.1f} | {100 * row['END']:.1f} |")
        md.append("")
    (C.OUT / "ablation4.json").write_text(json.dumps(res, indent=1))
    (C.OUT / "ablation4.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
