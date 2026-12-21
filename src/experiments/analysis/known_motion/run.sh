#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export FALL_PROJECT="${FALL_PROJECT:-$HOME/fall_project}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS="${WORKERS:-8}"
py="${PYTHON:-python3}"
gv="${GVHMR_PYTHON:-/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python}"
cache=$("$py" -B -c 'from paths_bmir import CACHE; print(CACHE)')
mkdir -p "$cache"
exec 9>"$cache/pose.lock"
flock 9
"$gv" -Bu recover_pose.py --gpus "${GPUS:-0,1}"
"$gv" -Bu prepare_pose.py
"$py" -Bu known_motion.py
"$py" -Bu verify.py
