#!/usr/bin/env bash
# Regenerate the figures of the manuscript.
#
# Default (GAIT_GT_MODE=3d, the paper): Figures 2-6 with the representative networks of the 3D runs,
# seed 2 (runs/3d/{tcn,ttl,trans}_aug15_leg_s2, static_aug0_s2, pivot_aug0_s2; restore the released
# runs first with reproducibility/restore_3d_runs.sh, or retrain them), and Figure A1 (architecture
# search) from runs/revision3d_leg/arch_*.json, or from reference_results/revision3d_leg/ if absent.
# Output: runs/figures3d/v2_manuscript/figures/*.png, runs/figures3d/figs.log (with the gait metrics of
# Section 4.8). The figure files map to the paper as:
#   fig6_3d_joint_trajectories_en      Figure 2     fig4_trajectory_and_drift_analysis_en  Figure 6
#   fig2_temporal_error_comparison_en  Figure 3     fig8_architecture_search_2x2           Figure A1
#   fig3_statistical_error_distribution_en Figure 4
#   fig5_biomechanical_agreement_en    Figure 5
#
# Earlier draft (GAIT_GT_MODE=sagittal): the sagittal-plane figures with nn-results/representative_seed2/
# (or CHECKPOINTS=released for the released sagittal checkpoints); output in runs/figures/.
#
# Runs in a copy of the repository, so the working tree is not modified.
# Usage:  reproducibility/figures.sh
set -euo pipefail
export GAIT_GT_MODE="${GAIT_GT_MODE:-3d}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if [ "$GAIT_GT_MODE" = "3d" ]; then
    d="$RUNS_DIR/figures3d"
    declare -A RUN=(
        [tcn_lite/checkpoints/best_tcn_lite.pt]=tcn_aug15_leg_s2
        [ttl_lite/checkpoints/best_ttl_lite.pt]=ttl_aug15_leg_s2
        [transformer_multitask/checkpoints/best_multitask_model_trans.pt]=trans_aug15_leg_s2
        [static_pivot/checkpoints/best_static_model.pt]=static_aug0_s2
        [pivot_classifier/checkpoints/best_pivot_classifier.pt]=pivot_aug0_s2
    )
    for f in "${!RUN[@]}"; do
        [ -f "$REPO/runs/3d/${RUN[$f]}/nn-results/$f" ] || {
            echo "Missing runs/3d/${RUN[$f]}/nn-results/$f: run reproducibility/restore_3d_runs.sh first" >&2; exit 1; }
    done
    snapshot_repo "$d"
    for f in "${!RUN[@]}"; do
        cp "$REPO/runs/3d/${RUN[$f]}/nn-results/$f" "$d/nn-results/$f"
        ns="$REPO/runs/3d/${RUN[$f]}/nn-results/$(dirname "$f")/norm_stats.json"
        [ -f "$ns" ] && cp "$ns" "$d/nn-results/$(dirname "$f")/norm_stats.json"
    done
    label="3D seed-2"
else
    CHECKPOINTS="${CHECKPOINTS:-representative_seed2}"
    d="$RUNS_DIR/figures"
    snapshot_repo "$d"
    if [ "$CHECKPOINTS" != "released" ]; then
        src="$d/nn-results/$CHECKPOINTS"
        [ -d "$src" ] || { echo "Checkpoint folder nn-results/$CHECKPOINTS not found" >&2; exit 1; }
        (cd "$src" && find . -type f ! -name README.md) | while read -r f; do cp "$src/$f" "$d/nn-results/$f"; done
    fi
    label="sagittal $CHECKPOINTS"
fi

cd "$d"
echo "[$(date +%T)] generating figures with the $label checkpoints in $d"
MPLBACKEND=Agg "$PYTHON" generate_manuscript_figures.py --no-cache --dataset "$DATASET" > figs.log 2>&1
if [ "$GAIT_GT_MODE" = "3d" ]; then
    arch="$REPO/runs/revision3d_leg"
    [ -f "$arch/arch_stage1.json" ] && [ -f "$arch/arch_final.json" ] || arch="$REPO/reference_results/revision3d_leg"
    (cd "$REPO" && MPLBACKEND=Agg "$PYTHON" -m revision.arch_figure \
        "$d/v2_manuscript/figures/fig8_architecture_search_2x2.png" "$arch") >> figs.log 2>&1
fi
echo "[$(date +%T)] done: $d/v2_manuscript/figures/"
ls v2_manuscript/figures/*.png
