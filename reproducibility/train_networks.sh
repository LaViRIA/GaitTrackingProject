#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Train the networks of the paper (GPU). Each training runs in its own snapshot of the package,
# runs/3d/<run>/, and writes a DONE marker; finished runs are skipped, so the script can simply be
# run again after an interruption. Durations below were measured on an RTX 5070 with 6 trainings
# in parallel (wall-clock per group with JOBS=6).
#
#   main       TCN Lite, TTL Lite, Transformer, seeds 42 1 2 3 4, plus spare Transformer seeds 5 6 7
#              (divergence rule)             -> runs/3d/<net>_aug15_leg_s<seed>      18 runs, ~1.5 h
#              Tables III, V and VI, Figs. 2–4
#   aux        static network and stance-foot classifier, seeds 42 1 2 3 4
#                                            -> runs/3d/{static,pivot}_aug0_s<seed>   10 runs, ~10 min
#   transpose  TransPose-style network, quarter widths (selected) and full widths, 5 seeds each
#                                            -> runs/3d/transpose/<tps|tp>_aug15_s<seed>  10 runs, ~45 min
#              Table IV
#
# Usage: reproducibility/train_networks.sh [GROUP ...]     (default: main aux transpose)
#        JOBS=<n> sets the number of trainings run in parallel on the GPU (default 6, about 1.1 GB each)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_gpu
cd "$REPO"
JOBS="${JOBS:-6}"
GROUPS_="${*:-main aux transpose}"
export THREADS="${THREADS:-2}"
for g in $GROUPS_; do
  stamp "training group $g (JOBS=$JOBS)"
  case "$g" in
    main)
      TAG=leg revision/train_run.sh "$JOBS" "tcn ttl trans" 15 "42 1 2 3 4" GAIT_LEG_SCALE=1
      TAG=leg revision/train_run.sh "$JOBS" "trans" 15 "5 6 7" GAIT_LEG_SCALE=1 ;;
    aux)
      revision/train_run.sh "$JOBS" "pivot static" 0 "42 1 2 3 4" ;;
    transpose)
      revision/run_transpose.sh . "$JOBS" "tps:42 tps:1 tps:2 tps:3 tps:4 tp:42 tp:1 tp:2 tp:3 tp:4" ;;
    *) echo "unknown group $g (main, aux, transpose)" >&2; exit 2 ;;
  esac
done
stamp "finished runs: main $(( $(count_done 'tcn_aug15_leg_s*') + $(count_done 'ttl_aug15_leg_s*') + $(count_done 'trans_aug15_leg_s*') ))/18," \
  "aux $(( $(count_done 'static_aug0_s*') + $(count_done 'pivot_aug0_s*') ))/10," \
  "transpose $(count_done 'transpose/*_aug15_s*')/10"
echo "Failed runs (no DONE) keep their log in runs/3d/<run>/train.out; run this script again to retry them."
