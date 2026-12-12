#!/usr/bin/env bash
# Retraining with leg-length-normalised pose targets (GAIT_LEG_SCALE=1, models/targets3d.py),
# 3D reference, ±15° rotation augmentation. Runs are tagged "leg":
#   runs/3d/<net>_aug15_leg_s<seed>            main runs (TCN Lite, TTL Lite, Transformer)
#   runs/3d/static_aug0_s<seed>, pivot_aug0_s<seed>   static network and stance-foot classifier
#                                              (role "aux": 3D reference, no augmentation, no leg scaling,
#                                              which they do not use; they are not tagged "leg")
#   runs/3d/tcn_aug15_leg_<variant>_s<seed>    EARLIER TCN Lite loss ablation (role "ablation"), superseded:
#                                              Table S2 of the paper uses the stage-4 ablation of both
#                                              networks instead (revision/abl_jobs_stage4.txt, run with
#                                              revision/queue_arch.sh; scored by revision/ablation4.py)
# Usage: revision/queue_leg3d.sh main|aux|ablation [JOBS]   (restartable; finished runs are skipped)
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
  aux)
    revision/train_monster.sh "$JOBS" "pivot static" 0 "42 1 2 3 4" ;;
  ablation)
    ALL="no_bias:bias no_traj:traj no_height:height no_bone:bone no_smooth:smooth no_speed:speed no_bias_traj:bias,traj mse_only:speed,traj,bias,height,bone,smooth"
    for v in ${VARIANTS:-$ALL}; do
      name="${v%%:*}"; zero="${v#*:}"
      echo "$name $zero"
    done | xargs -P 2 -L 1 bash -c 'TAG="leg_$0" revision/train_monster.sh '"$((JOBS / 2))"' tcn '"$AUG"' "42 1 2" GAIT_LEG_SCALE=1 TCN_LOSS_ZERO="$1"' ;;
  *) echo "role must be main, aux or ablation" >&2; exit 2 ;;
esac
echo "[$(date +%T)] QUEUE DONE ($ROLE)"
