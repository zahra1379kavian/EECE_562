#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python_bin=${PYTHON:-python3}
"$python_bin" test_course.py
"$python_bin" prepare.py
"$python_bin" -u fit.py --workers "${WORKERS:-12}" | tee results/fit.log
"$python_bin" evaluate.py
"$python_bin" check_results.py
"$python_bin" figures.py
