#!/usr/bin/env bash
# One command for a whole reproduction. Choose a mode (README, "Choosing how far to reproduce"):
#
#   released  evaluate the released networks of the paper: every table and figure       CPU, ~30 min
#             (restore_3d_runs.sh, test_networks.sh, tables_figures.sh; the architecture-search tables and figure (additional results, not in the paper) from
#             our architecture-search scores in reference_results/revision3d_leg/)
#   retrain   retrain every network of the paper with the architectures it reports, then evaluate:
#             train_networks.sh, ablations.sh, cutoff_check.sh, test_networks.sh, tables_figures.sh
#                                                                                  GPU, ~10.5 h
#   full      as retrain, plus the architecture search (additional results, not in the paper; arch_search.sh)  GPU, ~25-30 h
#
# (durations for one machine with an RTX 5070 running 6 trainings in parallel; option A on a 10-core laptop CPU)
# Creates the environment (setup_env.sh) and fetches the dataset (get_dataset.sh) if they are missing.
# Every step is restartable: run the same command again after an interruption and finished trainings
# are skipped. A log of the whole run is written to runs/reproduce_<mode>.log.
# Usage: reproducibility/reproduce_all.sh released|retrain|full
set -euo pipefail
MODE="${1:-}"
case "$MODE" in released|retrain|full) ;; *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;; esac
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
cd "$REPO"
mkdir -p runs
exec > >(tee -a "runs/reproduce_$MODE.log") 2>&1
echo "[$(date '+%F %T')] reproduce_all.sh $MODE"
[ -x .venv/bin/python ] || "$HERE/setup_env.sh"
[ -d "${DATASET:-DataSet}" ] || "$HERE/get_dataset.sh"

if [ "$MODE" = released ]; then
  "$HERE/restore_3d_runs.sh"
else
  "$HERE/train_networks.sh"
  [ "$MODE" = full ] && "$HERE/arch_search.sh" train1 score1 train2 score2
  "$HERE/ablations.sh"
  "$HERE/cutoff_check.sh"   # input-cutoff screening (additional results, not in the paper), validation subjects
fi
"$HERE/test_networks.sh"
[ "$MODE" = full ] && "$HERE/arch_search.sh" test
"$HERE/tables_figures.sh"
echo "[$(date '+%F %T')] reproduce_all.sh $MODE finished: runs/revision3d_leg/INDEX.md lists every output"
