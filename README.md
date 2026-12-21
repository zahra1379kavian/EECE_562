# From Video to Virtual IMUs Using Bayesian State Estimation

**EECE 562 · University of British Columbia**

[Eight-page paper](manuscript/manuscript.pdf) · [Full report and appendices](manuscript/main.pdf) · [Results](results/) · [Reproduction guide](docs/reproduction.md)

How much of the motion measured by a wearable sensor can a camera recover? Bayesian Multi-Site IMU Reconstruction (BMIR) estimates three-axis specific force and angular velocity at 15 body sites. During quiet standing, a Kalman filter and smoother use video tracks of the shin, pelvis and upper trunk to estimate lumbar motion.

![The lumbar model converts three video tracks to tilt and acceleration. Worn IMU signals enter during training only.](figures/algorithm_overview.png)

## What the experiments show

Across 63 matched standing trials from 34 people, BMIR estimated **lumbar sway power** more consistently with worn IMUs than calibrated pelvis lean did. Agreement is measured with the absolute-agreement intraclass correlation, ICC(A,1), in the 0.1–3.5 Hz band.

| Standing condition | Trials | Calibrated pelvis lean | BMIR |
|---|---:|---:|---:|
| Eyes closed | 31 | 0.812 | **0.926** |
| Eyes open | 32 | 0.477 | **0.928** |

The eyes-closed **waveform error** comparison was inconclusive. The mean paired difference in RMSE was +0.0035 m/s² for BMIR minus calibrated lean, with a 95% bootstrap interval from −0.0020 to +0.0130 m/s². The study used internal validation. Tracking error and unobserved trunk bend limit how precisely video can recover the signal.

[Power and RMS agreement](results/bmir/ap_agreement.csv) · [Paired waveform comparisons](results/bmir/sway_paired.csv) · [Known-motion results](src/experiments/analysis/known_motion/)

## Run the checks

Use Python 3.10 and GNU Make. The checks run on CPU with the files in this repository.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make check
```

`make check` runs numerical tests, recomputes 360 site summaries from simulated and rendered motion, and verifies generated table rows against the LaTeX manuscript. For just the result checks, install NumPy and pandas and run `make results-check`.

## Explore the repository

| Directory | Contents |
|---|---|
| [src/](src/) | State-space models, data preparation, experiment runners and tests |
| [results/](results/) | Aggregate measurements, synthetic trial scores and model settings |
| [figures/](figures/) | Experiment plots, diagrams and model comparisons |
| [manuscript/](manuscript/) | LaTeX sources, bibliography, publication figures and both PDFs |
| [docs/](docs/reproduction.md) | Reproduction instructions and earlier experiments |

Participant recordings, per-person predictions, training folds, licensed assets and run caches stay outside Git. The [lab workflow](docs/reproduction.md#full-lab-workflow) explains the extra inputs needed to refit the models.
