#!/usr/bin/env bash
# Regenerate the figures of the manuscript.
#
# Figures 2-6 with the released networks of the 3D runs (per network, the main seed with the lowest
# validation loss: runs/3d/tcn_aug15_leg_s42, trans_aug15_leg_s5, ...; restore the released runs
# first with reproducibility/restore_3d_runs.sh, or retrain them), and Figure S1 (architecture
# search) from runs/revision3d_leg/arch_*.json, or from reference_results/revision3d_leg/ if absent.
# Output: runs/figures3d/v2_manuscript/figures/*.png, runs/figures3d/figs.log (with the gait metrics of
# Section 4.5). The figure files map to the paper as:
#   fig6_3d_joint_trajectories_en      Figure 2     fig4_trajectory_and_drift_analysis_en  Figure 5
#   fig2_temporal_error_comparison_en  Figure 3     fig8_architecture_search_2x2           Figure S1
#   fig3_statistical_error_distribution_en Figure 4
#   fig5_biomechanical_agreement_en    Figure 6
#
# Runs in a copy of the repository, so the working tree is not modified.
# Usage:  reproducibility/figures.sh
set -euo pipefail
export GAIT_GT_MODE="${GAIT_GT_MODE:-3d}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

d="$RUNS_DIR/figures3d"
snapshot_released_3d "$d"
label="released 3D"

cd "$d"
echo "[$(date +%T)] generating figures with the $label checkpoints in $d"
MPLBACKEND=Agg "$PYTHON" generate_manuscript_figures.py --no-cache --dataset "$DATASET" > figs.log 2>&1
arch="$REPO/runs/revision3d_leg"
[ -f "$arch/arch_stage1.json" ] && [ -f "$arch/arch_final.json" ] || arch="$REPO/reference_results/revision3d_leg"
(cd "$REPO" && MPLBACKEND=Agg "$PYTHON" -m revision.arch_figure \
    "$d/v2_manuscript/figures/fig8_architecture_search_2x2.png" "$arch") >> figs.log 2>&1
echo "[$(date +%T)] done: $d/v2_manuscript/figures/"
ls v2_manuscript/figures/*.png
