#!/usr/bin/env bash
# EARLIER DRAFT: not used for the results of the paper (see "Scripts of earlier drafts" in README.md).
# 3D switch, Phase 3 queue on monster: main runs (aug15, adopted after the pilot), then
# the TCN Lite loss ablation in 3D ("full" = the main tcn_aug15 runs). Restartable.
set -uo pipefail
cd "$(dirname "$0")/.."
AUG=15
revision/train_monster.sh 6 "tcn ttl trans" "$AUG" "42 1 2 3 4"
lane() {
  for v in "$@"; do
    name="${v%%:*}"; zero="${v#*:}"
    TAG="$name" revision/train_monster.sh 3 "tcn" "$AUG" "42 1 2" TCN_LOSS_ZERO="$zero"
  done
}
lane "no_bias:bias" "no_traj:traj" "no_height:height" "no_bone:bone" &
lane "no_smooth:smooth" "no_speed:speed" "no_bias_traj:bias,traj" "mse_only:speed,traj,bias,height,bone,smooth" &
wait
echo "[$(date +%T)] QUEUE DONE"
