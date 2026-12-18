#!/usr/bin/env bash
# Reconstructing 3D Lower-Limb Joint Trajectories During Gait from Four Wearable IMUs
#
# Moisés Badajoz-Martínez, Miguel-Ángel Mireles-Vázquez, Fernando Correa-Tomé, Magali Arellano-Vázquez, Felipe Torres-del-Carmen and Juan-Pablo Ramírez-Paredes
#
# Universidad de Guanajuato, Mexico, 2026-2027.
#
# Contact: jpi.ramirez@ugto.mx, jpiramirez@ieee.org
#
# Download the dataset of the paper from OSF (https://osf.io/xkduy), check it, and unpack it as
# DataSet/ at the root of this package, where every script looks for it:
#   <package root>/DataSet/1/  ...  <package root>/DataSet/30/   (mcd-<n>.csv and arUcos-<n>.csv per trial)
# If you downloaded DataSet_GaitFromIMU.zip yourself, put it at the package root first; it is not
# downloaded again. The zip and the leftover DataSet_Final/Readme.md (the file format) stay in place.
# Usage: reproducibility/get_dataset.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ZIP=DataSet_GaitFromIMU.zip
ZIP_SHA=0d6501d4ba9848967068187e10fcba4f70984d7ae3f0815241a9e4bf00f0478e
TREE_SHA=8fbb39c3304fef2d66608b38ffb0236e8f9bfff455ac125d5a72c689a458c430
tree_sha() { (cd DataSet && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum | cut -d' ' -f1); }

if [ -d DataSet ]; then
  if [ "$(tree_sha)" = "$TREE_SHA" ]; then echo "DataSet/ is already in place and matches the paper's copy."; exit 0; fi
  echo "DataSet/ exists but differs from the paper's copy; move it away and run this script again." >&2; exit 1
fi
if [ ! -f "$ZIP" ]; then
  echo "Downloading $ZIP from OSF ..."
  curl -fL -o "$ZIP.part" https://osf.io/download/t94gb/ || {
    rm -f "$ZIP.part"
    echo "Download failed: get $ZIP by hand from https://osf.io/xkduy and put it in $(pwd)/" >&2; exit 1; }
  mv "$ZIP.part" "$ZIP"
fi
echo "$ZIP_SHA  $ZIP" | sha256sum -c - || {
  echo "Checksum mismatch: $ZIP is not the file of the paper (delete $ZIP and re-run to download again)." >&2; exit 1; }
unzip -q -o "$ZIP" 'DataSet_Final/*'
mv DataSet_Final/DataSet ./DataSet
[ "$(tree_sha)" = "$TREE_SHA" ] || { echo "Unpacked DataSet/ does not match the paper's copy." >&2; exit 1; }
echo "DataSet/ ready: $(ls DataSet | wc -l) subject folders (the format is described in DataSet_Final/Readme.md)."
