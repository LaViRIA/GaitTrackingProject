#!/usr/bin/env bash
# Regenerate the figures of the manuscript.
#
# Figures 2-5 of the paper (and one additional figure, not in the paper) with the released networks of the 3D runs (per network, the main seed with the lowest
# validation loss: runs/3d/tcn_aug15_leg_s42, trans_aug15_leg_s5, ...; restore the released runs
# first with reproducibility/restore_3d_runs.sh, or retrain them), and the architecture-search
# figure (additional output, not in the paper) from runs/revision3d_leg/arch_*.json, or from
# reference_results/revision3d_leg/ if absent.
# Output: runs/figures3d/paper_output/figures/*.png, runs/figures3d/figs.log (with the gait metrics of
# Sec. IV-E). The figure files map to the paper as:
#   fig6_3d_joint_trajectories_en          Fig. 2
#   fig3_statistical_error_distribution_en Fig. 3
#   fig4_trajectory_and_drift_analysis_en  Fig. 4
#   fig5_biomechanical_agreement_en        Fig. 5
#   fig2_temporal_error_comparison_en      additional output, not in the paper
#   fig8_architecture_search_2x2           additional output, not in the paper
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
    "$d/paper_output/figures/fig8_architecture_search_2x2.png" "$arch") >> figs.log 2>&1
echo "[$(date +%T)] done: $d/paper_output/figures/"
ls paper_output/figures/*.png
