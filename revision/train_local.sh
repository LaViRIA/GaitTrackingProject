#!/usr/bin/env bash
# EARLIER DRAFT: not used for the results of the paper (see "Scripts of earlier drafts" in README.md).
# Local (CPU) TCN Lite trainings for the revision: misplacement augmentation and
# 3D targets. Each run trains in its own copy of the package, then evaluates it.
# Usage: revision/train_local.sh [PARALLEL_JOBS] [VARIANT ...]
#   variants: base (no new option; CPU control), aug15 (TCN_ROT_AUG_DEG=15), gt3d (TCN_GT_MODE=3d), gt3d_aug15 (both)
# Seeds: SEEDS env (default "42 1 2"). Threads per job: THREADS env (default 4).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../reproducibility/_common.sh"
JOBS="${1:-3}"; shift || true
VARIANTS=("$@")
[ $# -eq 0 ] && VARIANTS=(aug15 gt3d)
OUTDIR="$RUNS_DIR/local"
mkdir -p "$OUTDIR"
SEEDS=(${SEEDS:-42 1 2})
export THREADS="${THREADS:-4}"
run_one() {
  local name="$1" seed="$2" envs=""
  case "$name" in
    base) envs="TCN_ROT_AUG_DEG=0" ;;  # CPU control without augmentation
    aug15) envs="TCN_ROT_AUG_DEG=15" ;;
    gt3d) envs="TCN_GT_MODE=3d" ;;
    gt3d_aug15) envs="TCN_GT_MODE=3d TCN_ROT_AUG_DEG=15" ;;
    *) echo "unknown variant $name"; return 1 ;;
  esac
  local d="$OUTDIR/${name}_s${seed}"
  if [ -f "$d/eval.log" ] && grep -q "RELATIVE IMPROVEMENTS" "$d/eval.log"; then echo "skip $name s$seed"; return; fi
  rm -rf "$d"; mkdir -p "$d"
  tar -C "$REPO" -cf - --exclude=./.git --exclude=./.venv --exclude=./runs --exclude=./DataSet \
      --exclude='*.zip' --exclude='__pycache__' . | tar -C "$d" -xf -
  cd "$d"
  echo "[$(date +%T)] start $name seed $seed ($envs)"
  env $envs CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS \
      PYTHON="$PYTHON" DATASET="$DATASET" SEED="$seed" ./train_all.sh tcn > train.out 2>&1
  env $envs CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$THREADS MPLBACKEND=Agg \
      "$PYTHON" evaluate_full_neural_vs_analytical.py --dataset "$DATASET" > eval.log 2>&1
  echo "[$(date +%T)] done  $name seed $seed: $(grep -m1 GENERAL eval.log)"
}
export -f run_one
export OUTDIR PYTHON DATASET REPO
for s in "${SEEDS[@]}"; do for v in "${VARIANTS[@]}"; do echo "$v $s"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$0" "$1"'
