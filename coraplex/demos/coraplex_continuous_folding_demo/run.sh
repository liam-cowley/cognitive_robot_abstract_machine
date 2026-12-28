#!/bin/bash
# run.sh OUT: folds the T-shirt once and writes a video. FOLD_DEMO_DATA, NEDO_CHECKPOINT and GARMENT_KEYPOINT_MODEL have to be set, see README.md
set -e
cd "$(dirname "$0")"
for name in FOLD_DEMO_DATA NEDO_CHECKPOINT GARMENT_KEYPOINT_MODEL; do [ -n "${!name}" ] || { echo "$name is not set, see README.md"; exit 1; }; done
export MUJOCO_GL=egl PYTHONPATH="$PWD:$PYTHONPATH"
python fold_demo.py "$1"
if [ "${TWIN:-1}" = 1 ]; then python film.py "$1" "$1/folding.mp4"; fi
