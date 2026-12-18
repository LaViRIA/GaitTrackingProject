#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Screening of the input low-pass cutoff of TCN Lite (Sec. III-F: moving the 7 Hz cutoff within
# 5-13 Hz; revision/cutoff_check.py). TCN Lite is retrained with input cutoffs of
# 5, 7, 9, 11 and 13 Hz, seeds 42 and 1, with the settings of train_all.sh and the 3D runs
# (full-3D targets, 15 deg rotation augmentation) except a shortened training of 90 epochs
# (the end of the second cosine cycle): 10 runs, ~35 min with 5 trainings in parallel on an
# RTX 4060. Each run trains in its own snapshot, in which CUTOFF_FREQ is patched in
# models/nn_tcn_lite.py (training input) and models/nn_static_pivot.py (evaluation input);
# the working tree is never modified.
#   train  -> runs/cutoff_check/fc<Hz>_s<seed>/   (restartable: finished runs are skipped)
#   score  -> runs/cutoff_check/scores.jsonl, runs/revision3d_leg/cutoff_check.{json,md}
#             (validation subjects only)
# Usage: reproducibility/cutoff_check.sh [train] [score]     (default: both)
#        JOBS=<n> parallel trainings (default 5), CUTOFFS="5 7 9 11 13", SEEDS="42 1"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
CUTOFFS="${CUTOFFS:-5 7 9 11 13}"
SEEDS="${SEEDS:-42 1}"
OUTDIR="$REPO/runs/cutoff_check"
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(train score)
mkdir -p "$OUTDIR"

train_one() {
  local fc="$1" seed="$2" d="$OUTDIR/fc${1}_s${2}"
  if [ -f "$d/DONE" ]; then echo "skip fc$fc s$seed"; return 0; fi
  snapshot_repo "$d"
  ln -s "$DATASET" "$d/DataSet"
  sed -i "s/^CUTOFF_FREQ = 7 .*/CUTOFF_FREQ = $fc/" "$d/models/nn_tcn_lite.py" "$d/models/nn_static_pivot.py"
  grep -q "^CUTOFF_FREQ = $fc$" "$d/models/nn_tcn_lite.py" && grep -q "^CUTOFF_FREQ = $fc$" "$d/models/nn_static_pivot.py" \
    || { echo "could not patch CUTOFF_FREQ in $d" >&2; return 1; }
  cd "$d"; mkdir -p nn-results/train_logs
  stamp "start fc$fc s$seed"
  if env GAIT_GT_MODE=3d GAIT_ROT_AUG_DEG=15 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg \
      "$PYTHON" -m models.nn_tcn_lite --window-size 25 --window-stride 2 --batch-size 12 --lr 5e-4 \
      --epochs 90 --patience 60 --seed "$seed" --data-split data_split.json --dataset DataSet \
      > nn-results/train_logs/tcn.log 2>&1; then
    date +%FT%T > DONE; stamp "done  fc$fc s$seed"
  else
    stamp "FAIL  fc$fc s$seed (see $d/nn-results/train_logs/tcn.log)" >&2
    return 1
  fi
}

for step in "${STEPS[@]}"; do
  case "$step" in
    train)
      need_gpu
      export -f train_one snapshot_repo stamp
      export OUTDIR REPO
      for s in $SEEDS; do for f in $CUTOFFS; do echo "$f $s"; done; done \
        | xargs -P "${JOBS:-5}" -L 1 bash -c 'train_one "$0" "$1"' ;;
    score)
      rm -f "$OUTDIR/scores.jsonl"
      first="${SEEDS%% *}"
      for f in $CUTOFFS; do
        stamp "score fc$f (validation subjects)"
        (cd "$OUTDIR/fc${f}_s${first}" && MPLBACKEND=Agg "$PYTHON" -m revision.cutoff_check score "$f" $SEEDS \
            --out "$OUTDIR/scores.jsonl")
      done
      (cd "$REPO" && "$PYTHON" -m revision.cutoff_check summary --out "$OUTDIR/scores.jsonl") ;;
    *) echo "unknown step $step (use: train score)" >&2; exit 1 ;;
  esac
done
