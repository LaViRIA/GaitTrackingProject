#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Architecture search (Secs. III-F and IV-G): 240 trainings (GPU) and their scoring.
# Needs the main runs of reproducibility/train_networks.sh (the paper architectures are the
# "base" candidates of the search, scored from the main runs).
#
# Steps (each can be run alone; trainings are restartable, finished runs are skipped):
#   train1   stage 1a (capacity grid, 44 jobs x 3 seeds) and stage 1b (refinements, 30 jobs x 3 seeds)
#                                                              132 + 90 runs, ~13 h with 6 lanes
#   score1   rank the stage-1 candidates on the VALIDATION subjects -> arch_screen.md, arch_stage1.md
#   train2   stage 2: the 3 finalists per family, seeds 3 and 4   18 runs, ~1.5 h
#   score2   final ranking on the validation subjects (5 seeds)   -> arch_final.md   (selection)
#   test     the selected architectures and the paper's, once on the TEST subjects -> arch_test_winners.md
#   (default: all five steps)
# Outputs: runs/3d/<net>_aug15_leg_arch_<id>_s<seed>/ and runs/revision3d_leg/arch_*.{md,json};
# compare with reference_results/revision3d_leg/.
#
# The candidates of stage 1b and stage 2 are those our stage-1 ranking selected (revision/arch_grid.py,
# STAGE1B_BEST and STAGE2; job files revision/arch_jobs_stage*.txt), and the winners scored in "test"
# are those of our stage 2 (tcn:d6_w1_h24, trans:h12_a2_l2, ttl:w05_h8_a2). With retrained networks
# the rankings can differ within the seed spread; check arch_stage1.md and arch_final.md against the
# reference before reading "test".
#
# Several machines: run the training steps on machine i of N with HOSTIDX=i NHOSTS=N (same package and
# dataset everywhere), copy all runs/3d/ folders to one machine, and run the scoring steps there.
# Usage: reproducibility/arch_search.sh [STEP ...]       LANES=<n> per job, 2 jobs at a time (default 3: 6 trainings)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"
export GAIT_GT_MODE=3d
LANES="${LANES:-3}"; HOSTIDX="${HOSTIDX:-0}"; NHOSTS="${NHOSTS:-1}"
STEPS="${*:-train1 score1 train2 score2 test}"
BASE="tcn:base trans:base ttl:base"
WINNERS="tcn:d6_w1_h24 trans:h12_a2_l2 ttl:w05_h8_a2"

need_main() {
  local n=$(( $(count_done 'tcn_aug15_leg_s*') + $(count_done 'ttl_aug15_leg_s*') + $(count_done 'trans_aug15_leg_s*') ))
  [ "$n" -ge 15 ] || { echo "The main runs are missing ($n of at least 15 found): run reproducibility/train_networks.sh main," \
                            "or reproducibility/restore_3d_runs.sh to use the released ones." >&2; exit 1; }
}
for s in $STEPS; do
  stamp "architecture search: $s"
  case "$s" in
    train1) need_gpu
            revision/queue_arch.sh revision/arch_jobs_stage1a.txt "$HOSTIDX" "$NHOSTS" "$LANES"
            revision/queue_arch.sh revision/arch_jobs_stage1b.txt "$HOSTIDX" "$NHOSTS" "$LANES" ;;
    train2) need_gpu
            revision/queue_arch.sh revision/arch_jobs_stage2.txt "$HOSTIDX" "$NHOSTS" "$LANES" ;;
    score1) need_main
            "$PYTHON" -m revision.arch_search screen "42 1 2" stage1a $BASE
            "$PYTHON" -m revision.arch_search stage1 "42 1 2" stage1a stage1b $BASE ;;
    score2) need_main
            "$PYTHON" -m revision.arch_search final "42 1 2 3 4" stage2 $BASE ;;
    test)   need_main
            "$PYTHON" -m revision.arch_search test_winners "42 1 2 3 4" $WINNERS $BASE --split test_subjects ;;
    *) echo "unknown step $s (train1, score1, train2, score2, test)" >&2; exit 2 ;;
  esac
done
stamp "architecture search done: runs/revision3d_leg/arch_*.md"
