#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Copy the released trained runs of the paper (released_runs/3d/, README "Released networks")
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
