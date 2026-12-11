#!/usr/bin/env bash
# Latency benchmark of Table 2 and Section 4.5 (benchmark_timing.py): TCN Lite, TTL Lite and the
# Transformer, one 25-sample window with batch size 1 on one CPU core and on the GPU if present,
# and the analytical pipeline per frame. Uses the seed-2 networks of the paper (runs/3d/, restored with
# reproducibility/restore_3d_runs.sh or retrained); the time does not depend on the weights.
# Run it on an otherwise idle machine; it runs twice, and the two JSON files should agree within a few %.
# Absolute times depend on the processor: compare the ratios between methods with the paper.
# Usage:  reproducibility/timing.sh [extra benchmark_timing.py args]
# Output: runs/timing/timing_<host>_run{1,2}.{json,log}
set -euo pipefail
export GAIT_GT_MODE="${GAIT_GT_MODE:-3d}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
out="$RUNS_DIR/timing"; mkdir -p "$out"
if [ "$GAIT_GT_MODE" = "3d" ]; then
    snapshot_seed2_3d "$RUNS_DIR/timing_snapshot"
    cd "$RUNS_DIR/timing_snapshot"
else
    cd "$REPO"   # checkpoints in nn-results/
fi
for r in 1 2; do
    f="$out/timing_$(hostname -s)_run$r"
    echo "[$(date +%T)] timing run $r -> $f.json"
    "$PYTHON" benchmark_timing.py --dataset "$DATASET" --out "$f.json" "$@" 2>&1 | tee "$f.log"
done
