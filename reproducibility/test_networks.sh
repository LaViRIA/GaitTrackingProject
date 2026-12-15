#!/usr/bin/env bash
# Score the trained networks on the 20 test trials (CPU is enough; about 7 min on a 10-core laptop CPU). Uses whatever is in runs/3d/:
# your retrained runs, or the released ones (reproducibility/restore_3d_runs.sh). A group whose runs
# are missing is skipped with a message.
#
#   main       Table III: every method, seed slot by seed slot (static network, stance-foot classifier,
#              TCN Lite, TTL Lite, Transformer; divergence rule applied), then aggregated over seeds
#              -> runs/3d_eval_leg/slot*/eval.log, runs/revision3d_leg/aggregate3d.json      ~5 min
#   ablations  ablation table, additional results (not in the paper) (revision/ablation4.py)                 -> runs/revision3d_leg/ablation4.md
#   transpose  Table IV and Sec. IV-B: variant selected on the validation subjects (fused translation),
#              each translation branch alone on the validation subjects, then the test subjects with the
#              fused translation and with the velocity network only. Without the full-width runs (not
#              released), only the quarter-width rows are computed.
#              -> runs/revision3d_leg/transpose_{val,val_foot,val_ve,test,test_ve}.md
#   pilot      augmentation pilot (additional results, not in the paper)                -> runs/revision3d/pilot3d.json
# (The architecture search is scored by reproducibility/arch_search.sh.)
#
# Earlier results of these groups are recomputed (set KEEP=1 to keep finished seed slots, for
# example after an interruption). Compare the outputs with reference_results/revision3d_leg/.
# Usage: reproducibility/test_networks.sh [GROUP ...]      (default: main ablations transpose pilot)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"
[ "$(cd DataSet 2>/dev/null && pwd -P)" = "$DATASET" ] || {
  echo "The evaluation scripts read DataSet/ at the package root: link it there (ln -s \"$DATASET\" DataSet)." >&2; exit 1; }
export GAIT_GT_MODE=3d GAIT_MAIN_TAG=leg MPLBACKEND=Agg
OUT=runs/revision3d_leg
GROUPS_="${*:-main ablations transpose pilot}"
for g in $GROUPS_; do
  case "$g" in
    main)
      n=$(( $(count_done 'tcn_aug15_leg_s*') + $(count_done 'ttl_aug15_leg_s*') + $(count_done 'trans_aug15_leg_s*') + $(count_done 'static_aug0_s*') + $(count_done 'pivot_aug0_s*') ))
      if [ "$n" -lt 25 ]; then stamp "skip main: $n of 25+ main/aux runs found"; continue; fi
      stamp "Table III: evaluation of the 5 seed slots"
      [ "${KEEP:-0}" = 1 ] || rm -rf runs/3d_eval_leg
      "$PYTHON" -m revision.eval_seeds3d
      "$PYTHON" reproducibility/aggregate_seeds.py runs/3d_eval_leg/slot* --diverged-above inf --json "$OUT/aggregate3d.json" \
        | tee "$OUT/aggregate3d.txt" ;;
    ablations)
      n=$(count_done '*_leg_abl_*_s*')
      if [ "$n" -lt 81 ]; then stamp "skip ablations: $n of 81 runs found"; continue; fi
      stamp "Ablations (additional results, not in the paper)"
      "$PYTHON" -m revision.ablation4 ;;
    transpose)
      n=$(count_done 'transpose/tps_aug15_s*')
      if [ "$n" -lt 5 ]; then stamp "skip transpose: $n of 5 quarter-width runs found"; continue; fi
      stamp "Table IV: TransPose-style network"
      "$PYTHON" -m revision.eval_transpose val
      TP_FUSION=foot "$PYTHON" -m revision.eval_transpose val
      TP_FUSION=ve "$PYTHON" -m revision.eval_transpose val
      "$PYTHON" -m revision.eval_transpose test
      TP_FUSION=ve "$PYTHON" -m revision.eval_transpose test ;;
    pilot)
      n=$(( $(count_done 'tcn_aug0_s*') + $(count_done 'tcn_aug15_s*') ))
      if [ "$n" -lt 6 ]; then stamp "skip pilot: $n of 6 runs found"; continue; fi
      stamp "Augmentation pilot (additional results, not in the paper)"
      GAIT_MAIN_TAG="" "$PYTHON" -m revision.pilot3d ;;
    *) echo "unknown group $g (main, ablations, transpose, pilot)" >&2; exit 2 ;;
  esac
done
stamp "testing done: runs/revision3d_leg/ (compare with reference_results/revision3d_leg/)"
