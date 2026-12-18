#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Regenerate Figs. 2-4 of the paper with the released networks of the 3D runs (per network, the main
# seed with the lowest validation loss: runs/3d/tcn_aug15_leg_s42, trans_aug15_leg_s5, ...; restore
# the released runs first with reproducibility/restore_3d_runs.sh, or retrain them).
# Output: runs/figures3d/paper_output/figures/*.{png,pdf}, and runs/figures3d/figs.log with the values
# of Secs. IV-C, IV-D and IV-E and of the figure captions that the figure script prints.
# The figure files map to the paper as (Fig. 1 is a photograph of the hardware):
#   fig3_statistical_error_distribution_en Fig. 2
#   fig4_trajectory_and_drift_analysis_en  Fig. 3
#   fig5_biomechanical_agreement_en        Fig. 4
#
# Runs in a copy of the repository, so the working tree is not modified.
# Usage:  reproducibility/figures.sh
set -euo pipefail
export GAIT_GT_MODE="${GAIT_GT_MODE:-3d}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

d="$REPO/runs/figures3d"
snapshot_released_3d "$d"

cd "$d"
echo "[$(date +%T)] generating figures with the released 3D checkpoints in $d"
MPLBACKEND=Agg "$PYTHON" generate_manuscript_figures.py --no-cache --dataset "$DATASET" > figs.log 2>&1
echo "[$(date +%T)] done: $d/paper_output/figures/"
ls paper_output/figures/*.png
