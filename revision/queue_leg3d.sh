#!/usr/bin/env bash
# Retraining with leg-length-normalised pose targets (GAIT_LEG_SCALE=1, models/targets3d.py),
# 3D reference, ±15° rotation augmentation. Runs are tagged "leg":
#   runs/3d/<net>_aug15_leg_s<seed>            main runs (TCN Lite, TTL Lite, Transformer)
#   runs/3d/tcn_aug15_leg_<variant>_s<seed>    TCN Lite loss ablation ("full" = the main runs)
# The static network and the pivot classifier do not use the pose head and are not retrained.
# Usage: revision/queue_leg3d.sh main|ablation [JOBS]   (restartable; finished runs are skipped)
#   VARIANTS="no_bias:bias no_traj:traj" restricts the ablation to a subset (to split it across machines).
set -uo pipefail
cd "$(dirname "$0")/.."
ROLE="$1"; JOBS="${2:-6}"; AUG=15
export THREADS="${THREADS:-2}"
case "$ROLE" in
  main)
    TAG=leg revision/train_monster.sh "$JOBS" "tcn ttl trans" "$AUG" "42 1 2 3 4" GAIT_LEG_SCALE=1
    # spare seeds for the divergence rule (used only if a main run diverges)
    TAG=leg revision/train_monster.sh "$JOBS" "trans" "$AUG" "5 6 7" GAIT_LEG_SCALE=1 ;;
  ablation)
    ALL="no_bias:bias no_traj:traj no_height:height no_bone:bone no_smooth:smooth no_speed:speed no_bias_traj:bias,traj mse_only:speed,traj,bias,height,bone,smooth"
    for v in ${VARIANTS:-$ALL}; do
      name="${v%%:*}"; zero="${v#*:}"
      echo "$name $zero"
    done | xargs -P 2 -L 1 bash -c 'TAG="leg_$0" revision/train_monster.sh '"$((JOBS / 2))"' tcn '"$AUG"' "42 1 2" GAIT_LEG_SCALE=1 TCN_LOSS_ZERO="$1"' ;;
  *) echo "role must be main or ablation" >&2; exit 2 ;;
esac
echo "[$(date +%T)] QUEUE DONE ($ROLE)"
