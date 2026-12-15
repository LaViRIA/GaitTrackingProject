"""Package the trained runs of the paper (3D reference) into released_runs/3d/ for the repository.

Each training run of revision/train_monster.sh lives in runs/3d/<run>/, a full snapshot of the
package (about 6 MB). Only what the evaluation needs is kept:
  * DONE (the run finished),
  * the run's own checkpoint and norm_stats.json,
  * its training log, with every progress-bar line reduced to its final state (the evaluation
    reads "Best val loss" from it for the divergence rule),
  * train.out (the command that was run).
reproducibility/restore_3d_runs.sh copies them back to runs/3d/, where the revision scripts expect them.

Runs packaged (those behind the tables of the paper):
  main      <net>_aug15_leg_s<seed>  for TCN Lite, TTL Lite, Transformer (seeds 42,1,2,3,4 and the
            spare seeds 5,6,7 that exist), static_aug0_s<seed> and pivot_aug0_s<seed>
            (Tables III, V and VI, Figs. 2–5)
  ablation  <net>_aug{15,0}_leg_abl_<variant>_s<seed>  (additional results, not in the paper; revision/abl_jobs_stage4.txt)
  transpose transpose/tps_aug15_s<seed>  (Table IV; the selected quarter-width variant)
  pilot     tcn_aug{0,15}_s{42,1,2}  (augmentation pilot (additional results, not in the paper); trained before the leg-length
            scaling, scored by revision/pilot3d.py with GAIT_MAIN_TAG="")
Not packaged: the 240 runs of the architecture search (about 220 MB of checkpoints) and the full-width
TransPose variant (16 MB per run); their scores are in reference_results/revision3d_leg/.

Usage: .venv/bin/python reproducibility/package_3d_runs.py [SRC=runs/3d] [DST=released_runs/3d]
"""
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/3d"
DST = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "released_runs/3d"

NET = {  # run-name prefix -> (checkpoint folder, checkpoint file, log name)
    "tcn": ("tcn_lite", "best_tcn_lite.pt", "tcn.log"),
    "ttl": ("ttl_lite", "best_ttl_lite.pt", "ttl.log"),
    "trans": ("transformer_multitask", "best_multitask_model_trans.pt", "trans.log"),
    "static": ("static_pivot", "best_static_model.pt", "static.log"),
    "pivot": ("pivot_classifier", "best_pivot_classifier.pt", "pivot.log"),
    "transpose": ("transpose", "best_transpose.pt", "transpose.log"),
}
PATTERNS = ["tcn_aug15_leg_s*", "ttl_aug15_leg_s*", "trans_aug15_leg_s*", "static_aug0_s*", "pivot_aug0_s*",
            "*_aug15_leg_abl_*_s*", "*_aug0_leg_abl_*_s*", "transpose/tps_aug15_s*",
            "tcn_aug0_s42", "tcn_aug0_s1", "tcn_aug0_s2", "tcn_aug15_s42", "tcn_aug15_s1", "tcn_aug15_s2"]


def trim_log(text):
    """Keep the final state of every progress-bar line (the text after the last carriage return)."""
    out = [line.split("\r")[-1] for line in text.split("\n")]
    return "\n".join(l for l in out if l.strip()) + "\n"


def main():
    runs = sorted({d for p in PATTERNS for d in SRC.glob(p) if d.is_dir()})
    n = 0
    for d in runs:
        rel = d.relative_to(SRC)
        net = "transpose" if rel.parts[0] == "transpose" else rel.name.split("_")[0]
        folder, ck, log = NET[net]
        ckpt = d / "nn-results" / folder / "checkpoints" / ck
        lg = d / "nn-results" / "train_logs" / log
        if not (d / "DONE").exists() or not ckpt.exists() or not lg.exists():
            print("skip (unfinished):", rel)
            continue
        if not re.search(r"Best val(?:idation)? loss", lg.read_text(errors="ignore")):
            print("skip (no best validation loss in the log):", rel)
            continue
        o = DST / rel
        (o / "nn-results" / folder / "checkpoints").mkdir(parents=True, exist_ok=True)
        (o / "nn-results" / "train_logs").mkdir(parents=True, exist_ok=True)
        shutil.copy2(d / "DONE", o / "DONE")
        shutil.copy2(ckpt, o / "nn-results" / folder / "checkpoints" / ck)
        ns = ckpt.parent / "norm_stats.json"
        if ns.exists():
            shutil.copy2(ns, o / "nn-results" / folder / "checkpoints" / "norm_stats.json")
        raw = lg.read_bytes().decode(errors="ignore")  # keep the carriage returns (no newline translation)
        raw = re.sub(r"/\S*?/GaitTrackingProject/", "", raw)  # local absolute paths -> package-relative
        raw = re.sub(r"/\S*?/transpose_exp/runs/", "runs/3d/transpose/", raw)  # trained outside the package
        (o / "nn-results" / "train_logs" / log).write_text(trim_log(raw))
        if (d / "train.out").exists():
            (o / "train.out").write_text(re.sub(r"\S*/GaitTrackingProject/", "", (d / "train.out").read_text()))
        n += 1
    size = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file())
    print(f"packaged {n} runs into {DST} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
