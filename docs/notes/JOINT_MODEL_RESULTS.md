# Joint state-space model · Implementation of PLAN.md and results

The pilot (`run_stage_2.py`, `state_space.py`, [STAGE_2_RESULTS.md](STAGE_2_RESULTS.md)) is left unchanged, so its saved results stay reproducible. The model and experiment described in [PLAN.md](PLAN.md) are implemented in new files:

| File | What it does |
| --- | --- |
| [`joint_model.py`](../../src/joint_model.py) | 12-state model (shin, thigh, mean trunk, unexplained bend; each with angle, rate and angular acceleration), camera and IMU observation equations, Kalman-filter likelihood, maximum-likelihood fit, smoother with covariances, predicted lumbar channels with 95% intervals |
| [`joint_data.py`](../../src/joint_data.py) | Archived Lucas–Kanade upper-trunk, pelvis and mid-shin tracks at decoded frame times; background correction; forward axis from the shoulders and heel-to-toe; view, occlusion and foot-movement masks; view fusion; GVHMR geometry; IMU channels; the pilot's scoring inputs |
| [`run_joint_model.py`](../../src/run_joint_model.py) | `prepare` → `feasibility` (five development participants, then the settings are frozen with code hashes) → `main` (leave-one-participant-out fits and every outcome in PLAN.md) |
| [`test_joint_model.py`](../../src/test_joint_model.py) | 7 checks, all passing: the Kalman likelihood and smoother match brute-force Gaussian algebra, the camera rows carry no bend term, both PLAN.md sign rules hold, and simulated bend coefficients are recovered |

## What now follows PLAN.md

| PLAN.md | Implementation |
| --- | --- |
| 12 states, Matérn 5/2 per coordinate, pooled time scales | Yes; one time scale and one sway size per coordinate, shared by all training participants |
| Camera observes shin, pelvis and upper-trunk displacement; no bend term | Yes; displacement rows, not pre-converted angles |
| Lumbar acceleration and pitch rate; sternum, thigh, shin pitch rates in training | Yes, as observation rows. A uses the lumbar channels with bend fixed at 0; B adds bend; C adds the three extra gyros |
| Fit bend coefficients, time scales and noise jointly by Kalman likelihood | Yes (L-BFGS on exact gradients; three starting points for the bend coefficients) |
| Skip missing observations | Lost tracks, masked frames and invalid IMU samples are skipped; gaps over 0.12 s are not bridged |
| Held-out person: smooth the video, predict on the IMU clock, bend estimate 0 that widens the interval | Yes |
| Archived LK tracks; shoulder and heel-to-toe axes; background check; masks for occlusion, foot movement, poorly separated views | Yes |
| Segment lengths from GVHMR, trunk split at SPINE2, lumbar height at SPINE1 | Yes |
| Compare views, rescore at the clock-uncertainty bounds, verify signs | `cross_view.csv`, `clock_bounds.csv`, unit tests, and a recorded-sign check |
| Five-person feasibility check, then freeze | `frozen_settings.json`; the main stage refuses to run if the code changed |
| Primary outcome, decision rule, all secondary checks | `summary.csv`, `bootstrap.csv`, `decision_rule.csv`, bend-rate share, single-difference refits of C, coefficient uncertainty and correlation, pitch rate, eyes open, AP feature MAE and ICC, phase randomization, 95% interval coverage, coverage and flat-prediction flags |

**Choices the plan left open:**
- **View fusion:** views are combined by inverse-variance weights on a 30 Hz grid, rather than putting every view's own frame times on one timeline.
- **Filtering:** all fitted channels are high-passed at 0.1 Hz to remove tracking drift, and the IMU is low-passed at 6 Hz before sampling at 30 Hz.
- **Trunk lever arms:** the torso tracks are bands centred at 17.5% and 82.5% of hip-to-shoulder height. So the trunk length is the distance between the bands, and the lower-trunk share `w` is the part of that span below SPINE2. The pelvis band's own small lever arm is ignored, as in the plan's camera matrix.

## Coverage and feasibility

- **Scored clips:** 31 of 32 eyes-closed clips (one clip lasts only 9.9 s) and 32 of 34 eyes-open clips. Two eyes-open clips failed the tracker’s quality checks for every torso track.
- **Views:** 182 views used. 30 failed torso quality control and 6 had no usable forward axis. Foot movement was masked in 9 views.
- **Views agree:** median cross-view correlation is 0.96 for the pelvis, 0.97 for the upper trunk and 0.80 for the shin.
- **Development checks (five participants):**
  - Camera–IMU timing: median lag 0.13 s (pass).
  - Recorded accelerometer sign: forward tilt gives negative force in 10/10 clips (pass).
  - Lumbar−sternum bend: 16× the gyro noise floor (pass).
  - Pitch axis: gyro Y was the best match in only 24 of 40 sensor–clip pairs (**fail**, rule 80%).
- **Why the main stage still ran:** the axis failure came from the camera. Its shin rate matches no shin-gyro axis in 8 of 10 clips, while the thigh and lumbar Y axes matched in 9/10 and 8/10. The reason is recorded in `joint_results/override_reason.md`, and no setting was changed after the check.

## Primary result

Eyes closed, 31 clips; signed zero-lag correlation and RMSE after the pilot's 3.5 Hz low-pass and centering.

| Method | Median correlation | Median RMSE (m/s²) | Beats a flat zero line |
| --- | ---: | ---: | ---: |
| Flat zero line | — | 0.087 | — |
| Frozen GVHMR → WIMUSim | 0.207 | 0.129 | 8 / 31 |
| A, no bend | 0.232 | 0.122 | 11 / 31 |
| B, lumbar-only bend | **0.517** | 0.105 | 12 / 31 |
| C, extra IMUs in training | 0.124 | 0.130 | 3 / 31 |
| C, hip difference only | 0.069 | 0.130 | |
| C, knee difference only | 0.244 | 0.120 | |

**Decision rule: fails.**
- **C vs B (eyes closed):** C is worse, with mean correlation change −0.36 (95% CI −0.49 to −0.24) and RMSE +0.029 m/s² (+0.017 to +0.042). Eyes open is the same (−0.38).
- **C vs the frozen pipeline:** also fails.
- **B vs A:** B raises correlation by 0.22 (0.13 to 0.31).
- **Against a flat line:** no camera model beats predicting zero on RMSE.

## Why the full model does worse than the pilot

The camera leg angles have the right timing but the wrong size.

| | Shin | Thigh |
|---|---:|---:|
| Correlation with IMU-measured angle | 0.67 | 0.75 |
| Camera size ÷ IMU size | 1.8× | 3.5× |

This size error has knock-on effects in the fit:
- **No camera scale parameter.** Room calibration is unavailable and the plan has no camera gain, so the likelihood keeps the camera motion as real. It estimates camera noise at only 0.005–0.02 px.
- **IMU channels marked as noise.** The fit then labels the IMU channels as noisy: lumbar accelerometer noise 0.26 m/s², and thigh and shin gyro noise 0.04–0.05 rad/s, about 10× the real leg rotation.
- **Conflicting bend coefficients.** B and C point in opposite directions: B is (−4.28, −1.06) and C is (+1.00, +0.15).
- **Prediction intervals too wide.** They cover 99.8% of recorded samples, not 95%.
- **Bend-rate check fails.** The predicted bend rate is worse than predicting zero bend: −43.6 for B and −3.4 for C.
- **Standard errors not credible.** Because the fit treats every 30 Hz sample as independent, the Hessian standard errors are tiny (±0.003–0.013). Fold-to-fold spread is the honest uncertainty: B's hip coefficient runs from −4.36 to −3.55. The hip and knee predictors correlate at −0.72, so B's two coefficients are only well determined as a sum: −5.34.
- **Timing is not the cause.** Shifting the camera clock to its uncertainty bounds, or by ±0.1 s, changes correlation by 0.04 or less.

The pilot did better on RMSE because its regression rescaled the camera angles (B: 0.085 m/s², 22/31 clips better than a flat line). The full model also needs a camera scale and correlated tracking error before it can be judged fairly.

## Answer for the research question

Training with sternum, thigh and shin IMUs does not improve video-only lumbar prediction. In the full model it makes prediction clearly worse. The [bend predictability test](BEND_TEST_RESULTS.md) shows why: even clean IMU leg angles cannot predict a new person's trunk bend (best held-out R² 0.05). So the C idea should stop, whatever is done about camera noise.

## Reproduce

Run from `src/` on the lab server. Timings: prepare 8 s, feasibility about 5 min, main about 17 min with 12 workers.

```bash
PY=python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY test_joint_model.py
$PY run_joint_model.py prepare --workers 8
$PY run_joint_model.py feasibility
$PY run_joint_model.py main --workers 12 --override   # the axis check fails for the camera reason above
$PY bend_predictability_test.py
```

| Output in `joint_results/` | Contents |
| --- | --- |
| `summary.csv`, `clips.csv` | Waveform scores, bend-rate share and 95% interval coverage, by method and clip |
| `bootstrap.csv`, `decision_rule.csv` | Paired participant comparisons and the PLAN.md decision rule |
| `pooled_fits.json`, `fold_parameters.csv` | All fitted parameters, multi-start results, standard errors and per-fold estimates |
| `ap_feature_agreement.csv` | AP RMS and power agreement (ICC, Spearman, MAE) |
| `clock_bounds.csv`, `cross_view.csv`, `predictor_collinearity.csv` | Timing sensitivity, view agreement, hip–knee predictor correlation |
| `coverage.csv`, `scored_coverage.csv`, `view_decisions.csv` | Clip and view coverage, masks, flat-prediction flags |
| `feasibility_clips.csv`, `frozen_settings.json`, `override_reason.md` | Development checks, frozen settings with code hashes, why the main stage ran |
| `waveforms/` | Recorded, frozen and predicted acceleration, pitch and bend-rate traces |
