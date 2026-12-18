# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Shared helpers for the reproducibility scripts (sourced, not executed).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$REPO/.venv/bin/python}"

DATASET="${DATASET:-$REPO/DataSet}"
if [ ! -d "$DATASET" ]; then
    echo "Dataset not found at $DATASET." >&2
    echo "Unzip DataSet_GaitFromIMU.zip and move DataSet_Final/DataSet/ to the repository root as DataSet/," >&2
    echo "or set DATASET to the folder that holds one sub-folder per subject, e.g.  DATASET=/data/DataSet $0 ..." >&2
    exit 1
fi
DATASET="$(cd "$DATASET" && pwd -P)"
export DATASET PYTHON
[ -x "$PYTHON" ] || { echo "Python not found at $PYTHON (run reproducibility/setup_env.sh or set PYTHON)" >&2; exit 1; }

# Copy the package (code and data_split.json) into $1 so that
# training/evaluation, which write to ./nn-results, never touch the working tree.
snapshot_repo() {
    local dest="$1"
    rm -rf "$dest"; mkdir -p "$dest"
    tar -C "$REPO" -cf - \
        --exclude=./.git --exclude=./.venv --exclude=./runs --exclude=./DataSet --exclude='__pycache__' \
        --exclude=./DataSet_GaitFromIMU.zip --exclude=./DataSet_Final --exclude=./reference_results \
        --exclude=./paper_output --exclude=./Results --exclude=./released_runs . | tar -C "$dest" -xf -
}

# Training needs a CUDA GPU (CPU training works but takes weeks); FORCE_CPU=1 skips the check.
need_gpu() {
    [ "${FORCE_CPU:-0}" = 1 ] && return 0
    "$PYTHON" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' || {
        echo "No CUDA GPU visible to torch. Training on a CPU is impractical (see README); set FORCE_CPU=1 to try anyway." >&2
        exit 1; }
}

# Number of finished runs (DONE marker) under runs/3d matching a glob, e.g. count_done 'tcn_aug15_leg_s*'
count_done() { local n=0 f; for f in "$REPO"/runs/3d/$1/DONE; do [ -f "$f" ] && n=$((n + 1)); done; echo "$n"; }

stamp() { echo "[$(date '+%F %T')] $*"; }

# Snapshot of the package in $1 with the released networks of the paper (runs/3d/, restored or
# retrained; per network, the main seed with the lowest validation loss, revision/common.released_seed)
# in nn-results/, where evaluate_full_neural_vs_analytical.py, the figure script and the timing
# benchmark look for them.
snapshot_released_3d() {
    local dest="$1" f ns
    local -a S
    read -r -a S < <(cd "$REPO" && "$PYTHON" -c 'import revision.common as C; print(*[C.released_seed(n, a) for n, a in (("tcn", None), ("ttl", None), ("trans", None), ("static", "0"), ("pivot", "0"))])' 2>/dev/null | tail -1)
    [ "${#S[@]}" -eq 5 ] || { echo "Could not determine the released seeds (runs/3d missing?)" >&2; exit 1; }
    echo "released seeds: tcn ${S[0]}, ttl ${S[1]}, trans ${S[2]}, static ${S[3]}, pivot ${S[4]}"
    declare -A RUN=(
        [tcn_lite/checkpoints/best_tcn_lite.pt]=tcn_aug15_leg_s${S[0]}
        [ttl_lite/checkpoints/best_ttl_lite.pt]=ttl_aug15_leg_s${S[1]}
        [transformer_multitask/checkpoints/best_multitask_model_trans.pt]=trans_aug15_leg_s${S[2]}
        [static_pivot/checkpoints/best_static_model.pt]=static_aug0_s${S[3]}
        [pivot_classifier/checkpoints/best_pivot_classifier.pt]=pivot_aug0_s${S[4]}
    )
    for f in "${!RUN[@]}"; do
        [ -f "$REPO/runs/3d/${RUN[$f]}/nn-results/$f" ] || {
            echo "Missing runs/3d/${RUN[$f]}/nn-results/$f: run reproducibility/restore_3d_runs.sh first" >&2; exit 1; }
    done
    snapshot_repo "$dest"
    for f in "${!RUN[@]}"; do
        mkdir -p "$dest/nn-results/$(dirname "$f")"
        cp "$REPO/runs/3d/${RUN[$f]}/nn-results/$f" "$dest/nn-results/$f"
        ns="$REPO/runs/3d/${RUN[$f]}/nn-results/$(dirname "$f")/norm_stats.json"
        [ -f "$ns" ] && cp "$ns" "$dest/nn-results/$(dirname "$f")/norm_stats.json"
    done
    return 0
}
