#!/bin/bash
# Run the keypoint fold demo: run.sh OUTPUT_DIRECTORY [perceive|fold]
# IAI_OBJECTS_PREFIX: an ament prefix holding iai_objects from the ros-jazzy branch of iai_maps (the washing machine URDF).
# KEYPOINT_MODEL: the keypoint model directory, if not weights/garment_keypoints_2fold of an installed robokudo_suturo.
REPOSITORY="$(cd "$(dirname "$0")/../../../.." && pwd)"
source /opt/ros/jazzy/setup.bash 2>/dev/null
source ~/suturo_cram_ws/install/setup.bash 2>/dev/null || true
[ -n "$IAI_OBJECTS_PREFIX" ] && export AMENT_PREFIX_PATH=$IAI_OBJECTS_PREFIX:$AMENT_PREFIX_PATH
export CRAM_ORM_BUILD=never CI=true
export PYTHONPATH=$REPOSITORY:$(ls -d $REPOSITORY/*/src | tr '\n' ':')$PYTHONPATH
PY=${PY:-~/.virtualenvs/liam-suturo-cram-env/bin/python}
cd "$(dirname "$0")"
exec systemd-run --user --scope -q -p MemoryMax=24G $PY ${DEMO:-keypoint_fold_demo.py} "$@"
