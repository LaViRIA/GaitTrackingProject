"""
Robustness of TCN Lite trained with simulated sensor misplacement (TCN_ROT_AUG_DEG=15,
runs/local/aug15_s*/), under the same conditions as revision/robustness.py.
Only finished runs (training log complete) are used. The representative seed-2 TCN Lite
is re-evaluated alongside as a cross-check of the conditions.

Usage: .venv/bin/python -m revision.robustness_aug
"""
import json

import numpy as np

from revision.common import CKPTS, OUT, ROOT, Perturbation, build_trials, metrics, fmt_table

SENSORS = ["RF", "RT", "LF", "LT"]


def finished(tag):
    out = []
    for ck in sorted((ROOT / "runs/local").glob(f"{tag}_s*/nn-results/tcn_lite/checkpoints/best_tcn_lite.pt")):
        log = ck.parents[3] / "nn-results/train_logs/tcn.log"
        if log.exists() and "Best val loss" in log.read_text(errors="ignore"):
            out.append((ck.parts[-5], str(ck)))
    return out


def main():
    runs = finished("aug15")
    if not runs:
        raise SystemExit("no finished aug15 runs")
    for name, ck in runs:
        CKPTS[name] = {"tcn": ck}
    nets = ("seed2",) + tuple(n for n, _ in runs)
    conds = [("Unperturbed", Perturbation())]
    for ax_name, ax in (("X", 0), ("Y", 1), ("Z", 2)):
        for deg in (5, 10, 20):
            rv = np.zeros(3)
            rv[ax] = deg
            conds.append((f"all sensors {deg}° about {ax_name}", Perturbation(rotation_deg={s: rv for s in SENSORS})))
    rng = np.random.default_rng(1)  # same draws as revision/robustness.py
    rand = {}
    for deg in (5, 10, 20):
        for rep in range(5):
            rv = {}
            for s in SENSORS:
                u = rng.normal(size=3)
                rv[s] = deg * u / np.linalg.norm(u)
            rand.setdefault(deg, []).append(rv)
    conds += [("causal input filter", Perturbation(causal=True)),
              ("tape-measured lengths", Perturbation(anthro_lengths=True)),
              ("causal + tape-measured lengths", Perturbation(causal=True, anthro_lengths=True))]

    def evaluate(p):
        tr = build_trials(pert=p, ana_cfgs={}, nets=nets)
        r = {"TCN Lite (s2)": metrics(tr, "tcn_seed2")["MPJPE"]}
        v = [metrics(tr, f"tcn_{n}")["MPJPE"] for n, _ in runs]
        r["aug runs"] = v
        r["aug mean"] = float(np.mean(v))
        r["aug sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        r["aug rel"] = float(np.mean([metrics(tr, f"tcn_{n}")["RelMPJPE"] for n, _ in runs]))
        return r

    rows = []
    for label, p in conds:
        r = {"Condition": label, **evaluate(p)}
        rows.append(r)
        print(r, flush=True)
    for deg, rvs in rand.items():
        rs = [evaluate(Perturbation(rotation_deg=rv)) for rv in rvs]
        r = {"Condition": f"each sensor {deg}° about a random axis (5 draws)",
             "TCN Lite (s2)": float(np.mean([x["TCN Lite (s2)"] for x in rs])),
             "aug mean": float(np.mean([x["aug mean"] for x in rs])),
             "aug sd": float(np.std([x["aug mean"] for x in rs])),
             "aug rel": float(np.mean([x["aug rel"] for x in rs]))}
        rows.append(r)
        print(r, flush=True)
    md = ["# TCN Lite trained with simulated misplacement (max 15°), global MPJPE (m)\n",
          f"Runs: {', '.join(n for n, _ in runs)}. 'aug mean ± sd': mean over seeds (for random-axis rows: mean over seeds, then mean ± SD over the 5 draws).\n",
          fmt_table([{**r, "aug mean ± sd": f"{r['aug mean']:.4f} ± {r['aug sd']:.4f}"} for r in rows],
                    ["Condition", "TCN Lite (s2)", "aug mean ± sd", "aug rel"])]
    (OUT / "robustness_aug.md").write_text("\n".join(md) + "\n")
    (OUT / "robustness_aug.json").write_text(json.dumps(rows, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
