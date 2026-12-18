#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Latency benchmark of Table II (benchmark_timing.py): TCN Lite, TTL Lite and the
# Transformer, one 25-sample window with batch size 1 on one CPU core and on the GPU if present,
# and the analytical pipeline per frame. Uses the released networks of the paper (runs/3d/, restored with
# reproducibility/restore_3d_runs.sh or retrained); the time does not depend on the weights.
# Run it on an otherwise idle machine; it runs twice, and the two JSON files should agree within a few %.
# Absolute times depend on the processor: compare the ratios between methods with the paper.
# Usage:  reproducibility/timing.sh [extra benchmark_timing.py args]
# Output: runs/timing/timing_run{1,2}.{json,log}
set -euo pipefail
export GAIT_GT_MODE="${GAIT_GT_MODE:-3d}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
out="$REPO/runs/timing"; mkdir -p "$out"
snapshot_released_3d "$REPO/runs/timing_snapshot"
cd "$REPO/runs/timing_snapshot"
for r in 1 2; do
    f="$out/timing_run$r"
    echo "[$(date +%T)] timing run $r -> $f.json"
    "$PYTHON" benchmark_timing.py --dataset "$DATASET" --out "$f.json" "$@" 2>&1 | tee "$f.log"
done
