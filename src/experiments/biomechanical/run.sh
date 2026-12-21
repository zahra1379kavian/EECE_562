#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WORKERS=${WORKERS:-10}
python_bin=${PYTHON:-python3}
mkdir -p results
exec 9>results/run.lock
flock -n 9
for stage in inputs sagittal test_model tune generate evaluate summarize uncertainty spectral paired check_geometry comparison figures tables verify; do
    "$python_bin" -B -u "$stage.py" 2>&1 | tee "results/$stage.log"
done
