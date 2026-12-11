#!/usr/bin/env bash
# EARLIER DRAFT: not used for the results of the paper (see "Scripts of earlier drafts" in README.md).
# Extra seeds (3, 4) for the key ablation variants; runs after ablation_tcn.sh finishes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while pgrep -f "revision/ablation_tcn.sh" > /dev/null; do sleep 60; done
source reproducibility/_common.sh
OUTDIR="$RUNS_DIR/ablation"
run_one() {
  local name="$1" zero="$2" seed="$3"
  [ "$zero" = none ] && zero=""
  local d="$OUTDIR/${name}_s${seed}"
  if [ -f "$d/eval.log" ] && grep -q "RELATIVE IMPROVEMENTS" "$d/eval.log"; then echo "skip $name s$seed"; return; fi
  snapshot_repo "$d"; cd "$d"
  echo "[$(date +%T)] start $name seed $seed (zero: ${zero:-none})"
  TCN_LOSS_ZERO="$zero" PYTHON="$PYTHON" DATASET="$DATASET" SEED="$seed" ./train_all.sh tcn > train.out 2>&1
  MPLBACKEND=Agg "$PYTHON" evaluate_full_neural_vs_analytical.py --dataset "$DATASET" > eval.log 2>&1
  echo "[$(date +%T)] done  $name seed $seed"
}
export -f run_one snapshot_repo; export OUTDIR PYTHON DATASET REPO
for s in 3 4; do for v in "full none" "no_traj traj" "no_bias_traj bias,traj"; do echo "$v $s"; done; done \
  | xargs -P 3 -L 1 bash -c 'run_one "$0" "$1" "$2"'
