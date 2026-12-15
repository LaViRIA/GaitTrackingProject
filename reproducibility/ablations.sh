#!/usr/bin/env bash
# Trainings of the ablations (additional results, not in the paper; GPU): 27 variants of TCN Lite and the Transformer
# (8 loss terms each, plus design variants: no leg-length scaling, no rotation augmentation,
# windows of 15 and 50 samples, no dilation / no self-attention / no BiLSTM), seeds 42 1 2:
# 81 runs, ~6 h with 6 trainings in parallel on an RTX 5070.
#   -> runs/3d/<net>_aug<deg>_leg_abl_<variant>_s<seed>/   (job list: revision/abl_jobs_stage4.txt)
# Restartable (finished runs are skipped). They are scored, against the main runs of the same seeds,
# by reproducibility/test_networks.sh (revision/ablation4.py).
# Several machines: HOSTIDX=i NHOSTS=N on machine i of N, then gather runs/3d/ on one machine.
# Usage: reproducibility/ablations.sh          LANES=<n> per job, 2 jobs at a time (default 3: 6 trainings)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_gpu
cd "$REPO"
stamp "ablation trainings (additional results, not in the paper)"
revision/queue_arch.sh revision/abl_jobs_stage4.txt "${HOSTIDX:-0}" "${NHOSTS:-1}" "${LANES:-3}"
stamp "finished ablation runs: $(count_done '*_leg_abl_*_s*')/81"
