#!/usr/bin/env bash
# EARLIER DRAFT: not used for the results of the paper (see "Scripts of earlier drafts" in README.md).
# Loss-term ablation of TCN Lite (revision, reviewer 1 MC3).
# Each run trains TCN Lite in its own copy of the package with some loss terms
# zeroed (TCN_LOSS_ZERO), then evaluates it on the test subjects.
# Usage: revision/ablation_tcn.sh [PARALLEL_JOBS]   (default 3)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../reproducibility/_common.sh"
JOBS="${1:-3}"
OUTDIR="$RUNS_DIR/ablation"
mkdir -p "$OUTDIR"
VARIANTS=(
  "full:none"
  "no_bias:bias"
  "no_traj:traj"
  "no_height:height"
  "no_bone:bone"
  "no_smooth:smooth"
  "no_speed:speed"
  "no_bias_traj:bias,traj"
  "mse_only:speed,traj,bias,height,bone,smooth"
)
SEEDS=(${SEEDS:-42 1 2})
run_one() {
  local name="$1" zero="$2" seed="$3"
  [ "$zero" = none ] && zero=""
  local d="$OUTDIR/${name}_s${seed}"
  if [ -f "$d/eval.log" ] && grep -q "RELATIVE IMPROVEMENTS" "$d/eval.log"; then echo "skip $name s$seed"; return; fi
  snapshot_repo "$d"
  cd "$d"
  echo "[$(date +%T)] start $name seed $seed (zero: ${zero:-none})"
  TCN_LOSS_ZERO="$zero" PYTHON="$PYTHON" DATASET="$DATASET" SEED="$seed" ./train_all.sh tcn > train.out 2>&1
  MPLBACKEND=Agg "$PYTHON" evaluate_full_neural_vs_analytical.py --dataset "$DATASET" > eval.log 2>&1
  echo "[$(date +%T)] done  $name seed $seed: $(grep -m1 GENERAL eval.log)"
}
export -f run_one snapshot_repo
export OUTDIR PYTHON DATASET REPO
for s in "${SEEDS[@]}"; do for v in "${VARIANTS[@]}"; do echo "${v%%:*} ${v#*:} $s"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$0" "$1" "$2"' 
