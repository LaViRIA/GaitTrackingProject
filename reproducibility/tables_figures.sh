#!/usr/bin/env bash
# Compute the tables and draw the figures of the paper (CPU; about 25 min on a 10-core laptop CPU, half of it Table 3). Needs the networks in runs/3d/ (the released
# ones, reproducibility/restore_3d_runs.sh, or your retrained runs). Tables 4, 6, S2 and S3 come from
# reproducibility/test_networks.sh and reproducibility/arch_search.sh; this script lists them in the index.
#
# Steps (default: all, in this order; each one alone with its name):
#   tune      Table 3 (analytical hyperparameters, tuned on the training subjects)  tune3d.md, tune3d_gain.json
#   reference Sections 3.2 and S6 (3D segment lengths, joint-centre insets), Table S5, Section 4.8  eval3d.md
#             and the scoring of observed frames only                                      observed.md
#             and the dataset statistics (detection rates, synchronization check, durations,
#             accelerometer saturation of Section 4.6)                                  reference_dataset.md
#   analyses  Table S1 sensitivity.md; Table 5, Table 7 and Sections 4.1, 4.3, 4.4 analysis_main.md;
#             Table 8 baselines.md; Table S4 robustness.md; Section 5 subject21.md and
#             resources.md
#   timing    Table 2 (runs/timing/) and Section 4.2 (TransPose-style vs TCN Lite, runs/revision3d_leg/timing_transpose.txt);
#             absolute times depend on the CPU, compare the ratios
#   figures   Figures 2-6 (released networks) and Figure S1 -> runs/figures3d/v2_manuscript/figures/; the values
#             of Sections 4.4 and 4.5 that the figure script prints -> runs/figures3d/figs.log
#   index     runs/revision3d_leg/INDEX.md: every table and figure, its file here and its reference file
# Outputs go to runs/revision3d_leg/ unless stated; reference outputs are in reference_results/ (same file names).
#
# Cached test-trial predictions (runs/revision3d_leg/*.pkl) are deleted first so that the current
# networks are used; KEEP=1 keeps them (for example after an interruption).
# Usage: reproducibility/tables_figures.sh [STEP ...]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
cd "$REPO"
[ "$(cd DataSet 2>/dev/null && pwd -P)" = "$DATASET" ] || {
  echo "The analysis scripts read DataSet/ at the package root: link it there (ln -s \"$DATASET\" DataSet)." >&2; exit 1; }
export GAIT_GT_MODE=3d GAIT_MAIN_TAG=leg MPLBACKEND=Agg
OUT=runs/revision3d_leg; mkdir -p "$OUT"
STEPS="${*:-tune reference analyses timing figures index}"
py() { stamp "  $*"; "$PYTHON" -m "$@"; }
for pat in 'tcn_aug15_leg_s*' 'ttl_aug15_leg_s*' 'trans_aug15_leg_s*' 'static_aug0_s*' 'pivot_aug0_s*'; do
  [ "$(count_done "$pat")" -ge 1 ] || { echo "Networks missing in runs/3d/ ($pat): run reproducibility/restore_3d_runs.sh" \
    "or reproducibility/train_networks.sh first." >&2; exit 1; }
done
[ "${KEEP:-0}" = 1 ] || rm -f "$OUT"/*.pkl

for s in $STEPS; do
  stamp "step $s"
  case "$s" in
    tune)      py revision.tune3d; py revision.tune3d_gain ;;
    reference) py revision.eval3d; py revision.observed
               py revision.reference_dataset ;;
    analyses)  py revision.sensitivity; py revision.analysis_main; py revision.baselines
               py revision.robustness; py revision.subject21
               py revision.resources ;;
    timing)    reproducibility/timing.sh
               py revision.timing_transpose | tee "$OUT/timing_transpose.txt" ;;
    figures)   reproducibility/figures.sh ;;
    index)     "$PYTHON" reproducibility/index_outputs.py ;;
    *) echo "unknown step $s (tune, reference, analyses, timing, figures, index)" >&2; exit 2 ;;
  esac
done
stamp "done; see runs/revision3d_leg/INDEX.md"
