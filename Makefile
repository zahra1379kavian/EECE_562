PYTHON ?= python3
EXPERIMENTS = src/experiments
MOTION = $(EXPERIMENTS)/analysis/known_motion

export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: check results-check test paper figure archive-check

check: results-check test

results-check:
	$(PYTHON) $(MOTION)/verify.py --summaries-only
	$(PYTHON) $(MOTION)/table_rows.py --check
	$(PYTHON) $(EXPERIMENTS)/biomechanical/tables.py --check

test:
	$(PYTHON) src/test_joint_model.py
	$(PYTHON) $(EXPERIMENTS)/test_course.py
	$(PYTHON) $(EXPERIMENTS)/full_body/test_smoother.py
	$(PYTHON) $(EXPERIMENTS)/biomechanical/test_model.py --synthetic

paper:
	mkdir -p build/manuscript
	cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build/manuscript main.tex

figure:
	mkdir -p build/figures
	BMIR_PAPER_DIR="$(CURDIR)/build" $(PYTHON) $(MOTION)/plot_rendered.py

archive-check:
	cd archive && sha256sum --quiet -c *.sha256
