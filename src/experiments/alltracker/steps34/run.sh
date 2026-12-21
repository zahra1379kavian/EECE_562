#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WORKERS=${WORKERS:-10}
py=${PYTHON:-python3}
gv=${RENDER_PYTHON:-/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python}
mkdir -p logs results
if [[ $(find rendered -name scene.json 2>/dev/null | wc -l) != 19 ]]; then
    CUDA_VISIBLE_DEVICES=${RENDER_GPU:-1} "$gv" -u render_ap.py 2>&1 | tee logs/render.log
fi
if [[ $(find rendered/alltracker -name 'ap*.npz' 2>/dev/null | wc -l) != 19 ]]; then
    CUDA_VISIBLE_DEVICES=${TRACK_GPU:-0} "$py" -u track_ap.py 2>&1 | tee logs/track.log
fi
for module in numerical render_scores sensitivity spectra frequency checks plot; do
    "$py" -u "$module.py" 2>&1 | tee "logs/$module.log"
done
