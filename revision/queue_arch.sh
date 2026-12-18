#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Architecture search queue (revision/arch_grid.py): runs the job lines of JOBFILE assigned to
# this host (line i goes to host i mod NHOSTS), 2 jobs at a time with 3 seed lanes each (6 lanes).
# A job line is "<net> <tag> <seeds,comma,separated> [ENV=VALUE ...]"; each seed trains in
# runs/3d/<net>_aug15_<tag>_s<seed> (train_run.sh; restartable, finished runs are skipped).
# ENV values must not contain spaces (the architecture is passed as GAIT_ARCH_ID=<family>:<id>).
# A first ENV item AUG=<deg> sets the rotation augmentation of that job (default 15; it is also
# part of the run name: runs/3d/<net>_aug<deg>_<tag>_s<seed>).
# Usage: revision/queue_arch.sh JOBFILE HOSTIDX NHOSTS [LANES_PER_JOB]
set -uo pipefail
cd "$(dirname "$0")/.."
JOBFILE="$1"; IDX="$2"; N="$3"; LANES="${4:-3}"; AUG=15
export THREADS="${THREADS:-2}"
awk -v i="$IDX" -v n="$N" 'NF && (NR - 1) % n == i' "$JOBFILE" \
  | xargs -P 2 -L 1 bash -c 'net="$0"; tag="$1"; seeds="${2//,/ }"; shift 2; aug='"$AUG"'
      case "${1:-}" in AUG=*) aug="${1#AUG=}"; shift;; esac
      TAG="$tag" revision/train_run.sh '"$LANES"' "$net" "$aug" "$seeds" "$@"'
echo "[$(date +%T)] QUEUE DONE ($JOBFILE host $IDX/$N)"
