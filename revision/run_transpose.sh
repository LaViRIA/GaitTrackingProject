#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Train the TransPose-style network (models/nn_transpose.py) in snapshots of the code repository.
#   revision/run_transpose.sh REPO JOBS "variant:seed variant:seed ..."
# Variants: tp  = TransPose widths (Table 7 of the TransPose paper, Yi et al. 2021: S1 256, S2 64, B1 64, B2 256)
#           tps = the same with a quarter of the widths (64, 16, 16, 64)
# Each run: REPO/runs/3d/transpose/<variant>_aug15_s<seed>/ (DONE on success; finished runs are skipped).
# The training protocol is that of TCN Lite (train_all.sh "tcn"), with GAIT_GT_MODE=3d,
# GAIT_ROT_AUG_DEG=15 and the default leg-length scaling, as the main runs of the paper.
set -euo pipefail
REPO="$(cd "$1" && pwd)"; JOBS="$2"; LIST="$3"
EXP="$REPO/runs/3d/transpose"
export DATASET="${DATASET:-$REPO/DataSet}" PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
export EXP REPO
mkdir -p "$EXP"

run_one() {
  local v="${1%%:*}" seed="${1##*:}"
  local name="${v}_aug15_s${seed}" d="$EXP/${v}_aug15_s${seed}"
  if [ -f "$d/DONE" ]; then echo "[$(date +%T)] skip  $name"; return 0; fi
  local arch=""
  case "$v" in
    tp)  arch='' ;;
    tps) arch='{"h_s1": 64, "h_s2": 16, "h_b1": 16, "h_b2": 64}' ;;
    *) echo "unknown variant $v"; return 1 ;;
  esac
  rm -rf "$d"; mkdir -p "$d"
  tar -C "$REPO" -cf - --exclude=./.git --exclude=./.venv --exclude=./runs --exclude=./DataSet \
      --exclude='__pycache__' --exclude=./DataSet_GaitFromIMU.zip --exclude=./DataSet_Final \
      --exclude=./reference_results --exclude=./released_runs . | tar -C "$d" -xf -
    mkdir -p "$d/nn-results/train_logs"
  cd "$d"
  echo "[$(date +%T)] start $name"
  if env GAIT_GT_MODE=3d GAIT_ROT_AUG_DEG=15 GAIT_ARCH="$arch" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 MPLBACKEND=Agg \
       "$PYTHON" -m models.nn_transpose --window-size 25 --window-stride 2 --batch-size 12 \
       --lr 5e-4 --epochs 500 --patience 60 --seed "$seed" --data-split data_split.json \
       --dataset "$DATASET" > nn-results/train_logs/transpose.log 2>&1; then
    date +%FT%T > DONE; echo "[$(date +%T)] done  $name"
  else
    echo "[$(date +%T)] FAIL  $name (see $d/nn-results/train_logs/transpose.log)" >&2
    return 1
  fi
}
export -f run_one
printf '%s\n' $LIST | xargs -P "$JOBS" -I{} bash -c 'run_one "$1"' _ {}
