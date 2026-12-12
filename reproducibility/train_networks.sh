#!/usr/bin/env bash
# Train the networks of the paper (GPU). Each training runs in its own snapshot of the package,
# runs/3d/<run>/, and writes a DONE marker; finished runs are skipped, so the script can simply be
# run again after an interruption. Durations below were measured on an RTX 5070 with 6 trainings
# in parallel (wall-clock per group with JOBS=6).
#
#   main       TCN Lite, TTL Lite, Transformer, seeds 42 1 2 3 4, plus spare Transformer seeds 5 6 7
#              (divergence rule)             -> runs/3d/<net>_aug15_leg_s<seed>      18 runs, ~1.5 h
#              Tables 4, 5, 7 and 8, S4 and S5, Figures 2-6
#   aux        static network and stance-foot classifier, seeds 42 1 2 3 4
#                                            -> runs/3d/{static,pivot}_aug0_s<seed>   10 runs, ~10 min
#   transpose  TransPose-style network, quarter widths (selected) and full widths, 5 seeds each
#                                            -> runs/3d/transpose/<tps|tp>_aug15_s<seed>  10 runs, ~45 min
#              Table 6
#   pilot      augmentation pilot of Supplementary Section S2: TCN Lite without leg-length scaling, 0 and 15 deg,
#              seeds 42 1 2                  -> runs/3d/tcn_aug{0,15}_s<seed>          6 runs, ~1 h
#
# Usage: reproducibility/train_networks.sh [GROUP ...]     (default: main aux transpose pilot)
#        JOBS=<n> sets the number of trainings run in parallel on the GPU (default 6, about 1.1 GB each)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_gpu
cd "$REPO"
JOBS="${JOBS:-6}"
GROUPS_="${*:-main aux transpose pilot}"
export THREADS="${THREADS:-2}"
for g in $GROUPS_; do
  stamp "training group $g (JOBS=$JOBS)"
  case "$g" in
    main)
      TAG=leg revision/train_monster.sh "$JOBS" "tcn ttl trans" 15 "42 1 2 3 4" GAIT_LEG_SCALE=1
      TAG=leg revision/train_monster.sh "$JOBS" "trans" 15 "5 6 7" GAIT_LEG_SCALE=1 ;;
    aux)
      revision/train_monster.sh "$JOBS" "pivot static" 0 "42 1 2 3 4" ;;
    transpose)
      revision/run_transpose.sh . "$JOBS" "tps:42 tps:1 tps:2 tps:3 tps:4 tp:42 tp:1 tp:2 tp:3 tp:4" ;;
    pilot)
      revision/train_monster.sh "$JOBS" tcn "0 15" "42 1 2" GAIT_LEG_SCALE=0 ;;
    *) echo "unknown group $g (main, aux, transpose, pilot)" >&2; exit 2 ;;
  esac
done
stamp "finished runs: main $(( $(count_done 'tcn_aug15_leg_s*') + $(count_done 'ttl_aug15_leg_s*') + $(count_done 'trans_aug15_leg_s*') ))/18," \
  "aux $(( $(count_done 'static_aug0_s*') + $(count_done 'pivot_aug0_s*') ))/10," \
  "transpose $(count_done 'transpose/*_aug15_s*')/10, pilot $(( $(count_done 'tcn_aug0_s*') + $(count_done 'tcn_aug15_s*') ))/6"
echo "Failed runs (no DONE) keep their log in runs/3d/<run>/train.out; run this script again to retry them."
