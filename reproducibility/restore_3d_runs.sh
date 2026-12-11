#!/usr/bin/env bash
# Copy the released trained runs of the paper (released_runs/3d/, see reproducibility/package_3d_runs.py)
# to runs/3d/, where the revision scripts look for them. A run that already exists in runs/3d/
# (for example one you retrained) is left untouched.
# Usage: reproducibility/restore_3d_runs.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SRC=released_runs/3d; DST=runs/3d
n=0; kept=0
while IFS= read -r done; do
  run="${done#"$SRC"/}"; run="${run%/DONE}"
  if [ -e "$DST/$run/DONE" ]; then kept=$((kept + 1)); continue; fi
  mkdir -p "$DST/$run"
  cp -R "$SRC/$run/." "$DST/$run/"
  n=$((n + 1))
done < <(find "$SRC" -name DONE | LC_ALL=C sort)
echo "restored $n runs into $DST ($kept already present, left untouched)"
