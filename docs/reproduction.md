# Reproducing the analysis

## Checks available in a clone

Run the [setup commands](../README.md#run-the-checks) from the repository root. The original numerical environment used Python 3.10.12. The version pins in [requirements.txt](../requirements.txt) cover the course code and CPU checks. To use an existing interpreter, pass `PYTHON=/path/to/python` to Make.

| Command | What it does |
|---|---|
| `make results-check` | Recomputes means and medians from 3,000 numerical site scores and 9,690 rendered site scores. Checks the known-motion and BMIR table rows in `main.tex`. Requires NumPy and pandas. |
| `make test` | Tests the joint model, lumbar likelihood and gradients, filtered uncertainty, independent 3D smoother, rigid motion and covariance propagation. |
| `make check` | Runs both sets of checks on CPU. |
| `make figure` | Writes the rendered-sway heatmap to `build/figures/bmir_rendered_sites.png`. Requires Matplotlib and Times New Roman. |
| `make paper` | Builds the [full report](../manuscript/main.pdf) in `build/manuscript/` with latexmk, pdfLaTeX and BibTeX. |

The [results](../results/) and [figures](../figures/) directories hold the supplied study outputs. New lab runs write alongside their source modules in ignored directories. The [source manuscript](../manuscript/main.tex) remains unchanged when tables are regenerated.

## Full lab workflow

The original recording study relies on data and licensed software maintained separately from this course repository. The lab machine provides the following resources.

- A `fall_project` checkout with the archived camera reconstruction and feature extraction pipelines. `FALL_PROJECT` defaults to `$HOME/fall_project`. The original reconstruction folders include `reconstruct_sensors_by_camera/stupid idea/extension` and `extension_corrected/method1_fixed`.
- The paired recordings, frozen windows, clock maps, camera tracks and comparison outputs on the lab mounts, including `/Data/zkavian/reconstruct_sensors_by_camera`. The parent project supplies its own Python environment and data loaders.
- For rendering, tracking and pose recovery, the original GPU environments, PyTorch3D, SMPL-X model files, GVHMR, RTMW-L and AllTracker weights. `RENDER_PYTHON` and `GVHMR_PYTHON` select those interpreters. `RENDER_GPU`, `TRACK_GPU` and `GPUS` set device choices.

From the repository root, configure the lab environment and run the stages in order.

```bash
export FALL_PROJECT="$HOME/fall_project"
export PYTHON="$FALL_PROJECT/.venv/bin/python"
export WORKERS=8

src/experiments/run.sh
src/experiments/alltracker/run.sh
src/experiments/alltracker/steps34/run.sh
src/experiments/full_body/run.sh
src/experiments/biomechanical/run.sh
src/experiments/analysis/known_motion/run.sh
"$PYTHON" src/experiments/analysis/kalman_consistency.py
```

1. [Lumbar estimation](../src/experiments/) constructs matched windows, fits the Lucas–Kanade models and scores the held-out predictions.
2. [AllTracker](../src/experiments/alltracker/) refits the models using matched tracks. [Steps 3 and 4](../src/experiments/alltracker/steps34/) add controlled motion, rendered videos, spectra and timing tests.
3. The [independent smoother](../src/experiments/full_body/) builds the shared video cache. [BMIR](../src/experiments/biomechanical/) uses that cache, the standing folds and spectral results. Its table exporter writes a separate `results/main.tex` under the model directory.
4. [Known motion](../src/experiments/analysis/known_motion/) checks all 15 sites on simulated and rendered motion. The Kalman consistency script reports the appendix diagnostics.

A new run fingerprints the current scripts and inputs. The historical fold hashes describe the original source tree. Keep that snapshot separate from new fits. For a fresh set of known-motion outputs, set `BMIR_TABLES` to the directory containing the new site CSVs. `BMIR_PAPER_DIR` selects a manuscript directory.

## Earlier experiments

The [pilot](notes/STAGE_2_RESULTS.md), [joint model](notes/JOINT_MODEL_RESULTS.md) and [bend test](notes/BEND_TEST_RESULTS.md) document the development experiments. Their input windows and model variants differ from the final matched study. The [initial research plan](notes/PLAN.md) gives the original hypotheses.

## Source snapshots

| Input | Source revision |
|---|---|
| `Signal_processing_course_project` | `b386879cedf5d9771c58edd508626a1f2b2b8744` |
| `fall_project/reconstruct_sensors_by_camera/SSmodel-idea` | `5a63978c498fcfae4435de1adebda40a0cef3e48` in `fall_project` |

The local project also contains a private `archive/` with the supplied outputs, historical plans, scripts and run metadata. `make archive-check` verifies the local files against the original SHA-256 manifests. This target is available only with that snapshot.
