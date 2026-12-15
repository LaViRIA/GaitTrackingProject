"""
Scoring of the architecture search (revision/arch_grid.py) on the VALIDATION subjects.

Selection protocol (fixed before any run; see the plan of the architecture search):
  * metric: global MPJPE (P95-trimmed, as in Table III) on the 5 validation subjects of
    data_split.json, mean over seeds; pelvis-relative MPJPE and divergences reported alongside;
  * divergence: a run whose best validation loss exceeds 3x the median of its family (all
    runs scored together) is a failure; it is excluded from the mean and counted;
  * parsimony: among the candidates whose mean is within one standard error of the best
    candidate's mean, the one with the fewest parameters is selected.
The test subjects are never read here unless --split test_subjects is given explicitly
(stage 3, after the winners are fixed).

Scores are cached per run in runs/revision3d_leg/arch_scores_<split>.json (keyed by the
run directory and its DONE time stamp), so the script can be rerun while runs finish.

Usage: .venv/bin/python -m revision.arch_search STAGE SEEDS IDS...
  e.g. .venv/bin/python -m revision.arch_search screen "42 1 2" stage1a tcn:base trans:base ttl:base
Writes runs/revision3d_leg/arch_<stage>.json, .md and arch_<stage>_<family>.png.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

import revision.common as C
from revision.arch_grid import BASE_EQUIV, NET, ids, is_base, n_params

DIVERGED_FACTOR = 3.0


def run_dir(fid, seed):
    family, aid = fid.split(":", 1)
    if is_base(fid):
        return C.run_dir(NET[family], seed)
    return C.run_dir(NET[family], seed, tag=f"arch_{aid}")


def score(fids, seeds, split):
    cache_path = C.OUT / f"arch_scores_{split}.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo, runs = {}, []
    for fid in fids:
        net = NET[fid.split(":", 1)[0]]
        # For the paper ("base") architectures on the test split, use the Table III
        # seed selection (substituting spare seeds for any diverged main seed).
        if split == "test_subjects" and is_base(fid) and list(seeds) == list(C.MAIN_SEEDS):
            keep, _, missing = C.main_runs(net)
            fid_seeds = [s for s, _ in keep] if not missing else seeds
        else:
            fid_seeds = seeds
        for s in fid_seeds:
            d = run_dir(fid, s)
            ck = d / C.NET_CKPT[net]
            if not ((d / "DONE").exists() and ck.exists()):
                continue
            stamp = (d / "DONE").read_text().strip()
            runs.append((fid, s, str(d)))
            if cache.get(str(d), {}).get("stamp") != stamp:
                key = f"{fid.replace(':', '_')}__s{s}"
                todo[key] = (net, str(d), stamp, ck)
    if todo:
        for key, (net, _, _, ck) in todo.items():
            C.CKPTS[key] = {net: str(ck)}
        trials = C.build_trials(ana_cfgs={}, nets=tuple(todo), split_subset=split, cache=None)
        for key, (net, d, stamp, _) in todo.items():
            m = C.metrics(trials, f"{net}_{key}")
            cache[d] = {"stamp": stamp, **{k: float(v) for k, v in m.items()},
                        "best_val": C.best_val(C.Path(d), net)}
        cache_path.write_text(json.dumps(cache, indent=1))
    return [(fid, s, cache[d]) for fid, s, d in runs]


def summarise(scored):
    by_family = defaultdict(list)
    for fid, s, r in scored:
        by_family[fid.split(":", 1)[0]].append((fid, s, r))
    out = {}
    for family, rows in by_family.items():
        med = float(np.median([r["best_val"] for _, _, r in rows]))
        cands = defaultdict(lambda: {"ok": [], "rel": [], "diverged": [], "seeds": []})
        for fid, s, r in rows:
            c = cands[fid]
            if r["best_val"] > DIVERGED_FACTOR * med:
                c["diverged"].append(s)
            else:
                c["ok"].append(r["MPJPE"])
                c["rel"].append(r["RelMPJPE"])
                c["seeds"].append(s)
        table = []
        for fid, c in cands.items():
            n = len(c["ok"])
            mean = float(np.mean(c["ok"])) if n else float("inf")
            sd = float(np.std(c["ok"], ddof=1)) if n > 1 else float("nan")
            table.append({"id": fid, "params": n_params(fid), "n": n, "diverged": len(c["diverged"]),
                          "MPJPE": mean, "SD": sd, "SE": sd / np.sqrt(n) if n > 1 else float("nan"),
                          "RelMPJPE": float(np.mean(c["rel"])) if n else float("nan"),
                          "per_seed": dict(zip(map(str, c["seeds"]), c["ok"])),
                          "base": is_base(fid)})
        table.sort(key=lambda t: t["MPJPE"])
        best = table[0]
        thr = best["MPJPE"] + (best["SE"] if np.isfinite(best["SE"]) else 0.0)
        within = [t for t in table if t["MPJPE"] <= thr]
        chosen = min(within, key=lambda t: t["params"])
        out[family] = {"median_best_val": med, "table": table, "best_by_mean": best["id"],
                       "within_1se": [t["id"] for t in within], "selected": chosen["id"]}
    return out


def report(res, stage, split):
    md = [f"# Architecture search: {stage} ({split.replace('_', ' ')})\n",
          "Global MPJPE and pelvis-relative MPJPE (cm, P95-trimmed), mean over the non-diverged "
          "seeds; SE = SD/sqrt(n). Diverged: best validation loss > 3x the family median. "
          "Selected: fewest parameters among the candidates within one SE of the best mean.\n"]
    for family, r in res.items():
        md += [f"## {family}\n",
               f"Best mean: `{r['best_by_mean']}`; within 1 SE: {', '.join(f'`{i}`' for i in r['within_1se'])}; "
               f"**selected: `{r['selected']}`**.\n",
               "| rank | candidate | params | n | diverged | MPJPE | SD | Rel. MPJPE | per seed |",
               "|---|---|---|---|---|---|---|---|---|"]
        for k, t in enumerate(r["table"], 1):
            name = t["id"] + (" (paper)" if t["base"] else "")
            ps = ", ".join(f"s{s}: {100 * v:.1f}" for s, v in t["per_seed"].items())
            md.append(f"| {k} | {name} | {t['params']:,} | {t['n']} | {t['diverged']} | "
                      f"{100 * t['MPJPE']:.2f} | {100 * t['SD']:.2f} | {100 * t['RelMPJPE']:.2f} | {ps} |")
        base = [t for t in r["table"] if t["base"]]
        if base and len(base[0]["per_seed"]) > 1:
            from scipy.stats import ttest_ind

            xb = np.array(list(base[0]["per_seed"].values()), float)
            md.append("\nDifference from the architecture of the paper (Welch t-test over seeds; different "
                      "architectures are not paired by seed):\n")
            for t in r["table"]:
                xa = np.array(list(t["per_seed"].values()), float)
                if t["base"] or len(xa) < 2 or not np.all(np.isfinite(xa)):
                    continue
                pv = ttest_ind(xa, xb, equal_var=False).pvalue
                md.append(f"- `{t['id']}`: {100 * (xa.mean() - xb.mean()):+.2f} cm (Welch p = {pv:.2f})")
        md.append("")
    (C.OUT / f"arch_{stage}.md").write_text("\n".join(md))
    (C.OUT / f"arch_{stage}.json").write_text(json.dumps(res, indent=1, default=str))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for family, r in res.items():
            t = [x for x in r["table"] if np.isfinite(x["MPJPE"])]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.errorbar([x["params"] for x in t], [100 * x["MPJPE"] for x in t],
                        yerr=[100 * (x["SD"] if np.isfinite(x["SD"]) else 0) for x in t], fmt="o", ms=4, capsize=2)
            for x in t:
                ax.annotate(x["id"].split(":", 1)[1], (x["params"], 100 * x["MPJPE"]), fontsize=6)
            ax.set_xscale("log")
            ax.set_xlabel("Trainable parameters")
            ax.set_ylabel(f"MPJPE, {split.split('_')[0]} subjects (cm)")
            ax.set_title(family)
            fig.tight_layout()
            fig.savefig(C.OUT / f"arch_{stage}_{family}.png", dpi=150)
            plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("plot skipped:", e)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("seeds")
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--split", default="val_subjects", choices=["val_subjects", "test_subjects"])
    a = ap.parse_args()
    if a.split == "test_subjects" and not a.stage.startswith("test"):
        raise SystemExit("the test subjects are scored only in a stage named test* (stage 3)")
    fids = [f for st in a.ids for f in ids(st)]
    fids = list(dict.fromkeys(f"{f.split(':')[0]}:base" if is_base(f) else f for f in fids))
    seeds = [int(s) for s in a.seeds.split()]
    res = summarise(score(fids, seeds, a.split))
    report(res, a.stage, a.split)


if __name__ == "__main__":
    main()
