#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin=${PYTHON:-python3}
"$python_bin" alltracker/inputs.py
"$python_bin" alltracker/test_trackers.py
"$python_bin" -u alltracker/train.py --workers "${WORKERS:-17}" | tee alltracker/fit.log
"$python_bin" alltracker/score.py
"$python_bin" alltracker/compare.py
"$python_bin" alltracker/plot.py
