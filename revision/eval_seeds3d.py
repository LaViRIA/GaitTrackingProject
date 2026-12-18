# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org

"""
Per-seed evaluation of the networks of the paper (Table III).

The 3D runs train one network per directory (revision/train_run.sh). For each of the
5 seed slots this script assembles runs/3d_eval_leg/slot<k>/: a snapshot of the code plus the
checkpoints of that slot's static network, pivot classifier, TCN Lite, TTL Lite and
Transformer (after the divergence rule of revision/common.main_runs: a diverged run is
replaced by the next spare seed), then runs evaluate_full_neural_vs_analytical.py there
(GAIT_GT_MODE=3d) and writes eval.log. Aggregate with
    .venv/bin/python reproducibility/aggregate_seeds.py runs/3d_eval_leg/slot[0-9]*

Usage: .venv/bin/python -m revision.eval_seeds3d [--jobs 2]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from revision.common import (DIVERGED_FACTOR, GT_MODE, MAIN_SEEDS, MAIN_TAG, ROOT, SPARE_SEEDS, best_val,
                             main_runs, run_dir)

NET_DIRS = {"static": "static_pivot", "pivot": "pivot_classifier", "tcn": "tcn_lite",
            "ttl": "ttl_lite", "trans": "transformer_multitask"}
OUT = ROOT / "runs" / f"3d_eval_{MAIN_TAG}"


def assemble(only=None):
    per_net, report = {}, {}
    for n in NET_DIRS:
        keep, diverged, missing = main_runs(n)
        if missing and only is None:
            raise SystemExit(f"{n}: runs missing {missing}")
        per_net[n] = keep
        report[n] = {"seeds": [s for s, _ in keep], "diverged": diverged}
        # spare seeds that were trained (used or not), with their best validation loss and whether
        # they diverged by the same rule (3x the median of the main seeds)
        vals = [best_val(run_dir(n, s), n) for s in MAIN_SEEDS]
        vals = [v for v in vals if v is not None]
        if vals:
            med = float(np.median(vals))
            report[n]["spares"] = {s: {"best_val": v, "diverged": v > DIVERGED_FACTOR * med}
                                   for s in SPARE_SEEDS if (v := best_val(run_dir(n, s), n)) is not None}
    slots = []
    for k in (range(len(MAIN_SEEDS)) if only is None else [only]):
        d = OUT / f"slot{k}"
        eval_log = d / "eval.log"
        if eval_log.exists() and "RELATIVE IMPROVEMENTS" in eval_log.read_text(errors="ignore"):
            slots.append((d, True))
            continue
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        tar = subprocess.run(
            f"tar -C '{ROOT}' -cf - --exclude=./.git --exclude=./.venv --exclude=./runs --exclude=./DataSet "
            f"--exclude=__pycache__ --exclude=./DataSet_GaitFromIMU.zip --exclude=./nn-results --exclude=./released_runs . | tar -C '{d}' -xf -",
            shell=True)
        if tar.returncode:
            raise SystemExit("snapshot failed")
        used = {}
        for n, sub in NET_DIRS.items():
            seed, src = per_net[n][k]
            shutil.copytree(src / "nn-results" / sub / "checkpoints", d / "nn-results" / sub / "checkpoints")
            used[n] = {"seed": seed, "run": src.name}
        (d / "slot.json").write_text(json.dumps(used, indent=1))
        slots.append((d, False))
    if only is None:
        (OUT / "slots.json").write_text(json.dumps(report, indent=1, default=str))
    return slots, report


def evaluate(d):
    env = {**os.environ, "GAIT_GT_MODE": "3d", "MPLBACKEND": "Agg"}
    with open(d / "eval.log", "w") as f:
        r = subprocess.run([sys.executable, "evaluate_full_neural_vs_analytical.py",
                            "--dataset", str(ROOT / "DataSet")], cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT)
    return d.name, r.returncode


def main():
    assert GT_MODE == "3d"
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--only", type=int, help="evaluate a single slot (smoke test)")
    a = ap.parse_args()
    slots, report = assemble(a.only)
    print(json.dumps(report, default=str))
    todo = [d for d, done in slots if not done]
    failed = []
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, rc in ex.map(evaluate, todo):
            print(name, "OK" if rc == 0 else f"FAILED ({rc})", flush=True)
            if rc != 0:
                failed.append(f"{name} (rc={rc})")
    if failed:
        raise SystemExit(f"Evaluation failed for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
