#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Trainings of the networks (full-3D reference, models/targets3d.py) on one machine.
# Each run trains one network with one seed in its own snapshot of the package:
#   runs/3d/<net>_aug<deg>[_<TAG>]_s<seed>/   (DONE marker written on success; finished runs are skipped,
#                                      so the script can simply be restarted after an outage)
#
# Usage: revision/train_run.sh JOBS "NETS" "AUGS" "SEEDS" [extra env assignments...]
#   e.g. revision/train_run.sh 3 "tcn" "0 15" "42 1 2"
#        revision/train_run.sh 3 "pivot static tcn ttl trans" "15" "42 1 2 3 4"
#   extra env, e.g. TCN_LOSS_ZERO=bone, is passed to the training and appended to the run name
#   via TAG (e.g. TAG=nobone).
# GPU: all jobs share CUDA device 0 (each TCN/TTL/Transformer job needs about 1.1 GB).
set -euo pipefail
# Run from a private copy, so that editing this file while it runs cannot break it.
if [ -z "${_TM_COPY:-}" ]; then
  REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  tmp="$(mktemp /tmp/train_run.XXXXXX.sh)"
  cp "${BASH_SOURCE[0]}" "$tmp"
  _TM_COPY=1 REPO="$REPO" exec bash "$tmp" "$@"
else
  trap 'rm -f "$0"' EXIT
fi
JOBS="$1"; NETS="$2"; AUGS="$3"; SEEDS="$4"; shift 4
EXTRA="$*"
export REPO EXTRA
export PYTHON="${PYTHON:-$REPO/.venv/bin/python}"
export DATASET="${DATASET:-$REPO/DataSet}"
export OUTDIR="${OUTDIR:-$REPO/runs/3d}"
export TAG="${TAG:-}"
export THREADS="${THREADS:-3}"
mkdir -p "$OUTDIR"

run_one() {
  local net="$1" aug="$2" seed="$3"
  local name="${net}_aug${aug}${TAG:+_$TAG}_s${seed}"
  local d="$OUTDIR/$name"
  if [ -f "$d/DONE" ]; then echo "[$(date +%T)] skip  $name"; return 0; fi
  rm -rf "$d"; mkdir -p "$d"
  tar -C "$REPO" -cf - --exclude=./.git --exclude=./.venv --exclude=./runs --exclude=./DataSet \
      --exclude='__pycache__' --exclude=./DataSet_GaitFromIMU.zip --exclude=./DataSet_Final \
      --exclude=./reference_results --exclude=./released_runs . | tar -C "$d" -xf -
  cd "$d"
  echo "[$(date +%T)] start $name"
  if env GAIT_GT_MODE=3d GAIT_ROT_AUG_DEG="$aug" $EXTRA OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
       MPLBACKEND=Agg PYTHON="$PYTHON" DATASET="$DATASET" SEED="$seed" ./train_all.sh "$net" > train.out 2>&1; then
    date +%FT%T > DONE
    echo "[$(date +%T)] done  $name"
  else
    echo "[$(date +%T)] FAIL  $name (see $d/train.out)" >&2
    return 1
  fi
}
export -f run_one
for s in $SEEDS; do for a in $AUGS; do for n in $NETS; do echo "$n $a $s"; done; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$0" "$1" "$2"'
