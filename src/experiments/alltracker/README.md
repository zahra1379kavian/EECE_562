# AllTracker rerun of Steps 1 and 2

[Workflow](../../../docs/reproduction.md) · [Results](../../../results/alltracker) · [Figures](../../../figures/alltracker)

This analysis uses the AllTracker measurements from the earlier virtual IMU project. It also refits every method with Lucas–Kanade (LK) tracks from the same frames and patches. The [earlier 30 Hz LK analysis](../README.md) is preserved separately.

[Paired RMSE differences](../../../figures/alltracker/paired_rmse.png) · [Earlier virtual IMU comparison](../../../figures/alltracker/dl_comparison.png) · [Matched trackers](../../../figures/alltracker/matched_trackers.png) · [Step 1](../../../figures/alltracker/step1_baselines.png) · [Step 2](../../../figures/alltracker/step2_ablation.png) · [Coverage by participant](../../../figures/alltracker/step2_coverage.png) · [Example waveform](../../../figures/alltracker/step2_example.png) · [Acceleration by band](../../../figures/alltracker/bands_acc.png) · [Pitch by band](../../../figures/alltracker/bands_pitch.png) · [Pitch-axis check](../../../figures/alltracker/pitch_axis.png)

## What changed with AllTracker?

**The final state-space smoother reduced mean error compared with the earlier sign-corrected virtual IMU and the matched LK smoother. Its advantage over calibrated tilt remains uncertain.** The primary signal is lower-back forward–backward acceleration at 0.1–3.5 Hz with eyes closed. All methods used the same 31 of 32 eyes-closed and 32 of 34 eyes-open recordings from 34 participants. These recordings informed earlier work, so the results provide internal validation.

| Method | Eyes-closed median RMSE (m/s²) | Eyes-closed median correlation | Eyes-open median RMSE (m/s²) | Eyes-open median correlation |
|---|---:|---:|---:|---:|
| Earlier DL router as saved | 0.1378 | −0.700 | 0.0961 | −0.528 |
| Earlier DL router with tilt sign corrected | 0.0633 | 0.700 | 0.0502 | 0.528 |
| AllTracker calibrated tilt | 0.0522 | 0.680 | 0.0430 | 0.620 |
| AllTracker correlated-error smoother | 0.0646 | 0.681 | 0.0574 | 0.522 |
| AllTracker final smoother with scale and personal sway | 0.0543 | 0.737 | 0.0440 | 0.677 |
| Matched LK final smoother | 0.0567 | 0.774 | 0.0490 | 0.634 |

The table reports medians. The [paired analysis](../../../figures/alltracker/paired_rmse.png) takes the difference for each person first and averages those differences. With eyes closed, mean RMSE for the AllTracker final smoother was 0.0097 m/s² lower than for the corrected router (95% bootstrap interval for the change −0.0139 to −0.0055) and 0.0146 lower than for the matched LK smoother (−0.0283 to −0.0059). Compared with calibrated tilt, mean RMSE was 0.0035 higher (−0.0020 to +0.0130). The [accuracy rule](../../../results/alltracker/decision.csv) requires a clear improvement over both calibrated tilt and zero. No state-space method met that rule. The comparison against the corrected router also favors calibrated tilt on its own (−0.0131, interval −0.0252 to −0.0055).

The AllTracker smoother's higher median correlation compared with the corrected router for eyes closed is uncertain. The paired mean change in correlation was +0.003 (−0.040 to +0.048). For eyes open it was +0.071 (+0.028 to +0.120). In the eyes-closed recordings median correlation for the smoother fell from 0.786 at 0.1–1 Hz to 0.225 at 1–3.5 Hz. All bootstrap intervals use 10,000 participant resamples with seed 19. The extra tracker and router comparisons are exploratory.

In the [Step 1 table](../../../results/alltracker/step1.csv), calibrated tilt uses pelvis displacement divided by leg length to estimate lean. It predicts acceleration from gravity times the negative lean angle, with one gain estimated on training participants. The correlated-error smoother allows tracking errors to persist across frames. The final smoother adds camera scale and adapts sway size and speed from the held-out video. It uses the whole recording to estimate motion at each instant.

## How useful were the 95% prediction intervals?

At each time point the interval gives a range of plausible worn IMU readings. Coverage is the fraction of measured samples inside it. Width is the upper endpoint minus the lower endpoint. The score adds 40 times the distance outside the interval to its width, so lower is better. The [Step 2 table](../../../results/alltracker/step2.csv) averages these quantities over participants. The [experimental workflow](../../../docs/reproduction.md) requires 90–98% mean coverage and a lower score than calibrated tilt.

| Eyes closed, 0.1–3.5 Hz | Coverage | Width (m/s²) | Interval score |
|---|---:|---:|---:|
| Calibrated tilt | 94.7% | 0.283 | 0.565 |
| Correlated-error smoother | 95.8% | 0.393 | 0.860 |
| Final smoother | 96.0% | 0.321 | 0.598 |
| Forward filter | 97.7% | 0.365 | 0.436 |

The correlated-error model's intervals were 1.39 times as wide as calibrated tilt's. Its score was worse by 0.295 (95% interval +0.032 to +0.744). The previous 30 Hz analysis gave a ratio of 2.66. The matched 10 Hz LK analysis also reduced that ratio to 1.43. The change from the old run includes different sampling, patches, geometry and tracking-error lags.

The forward filter was the only state-space variant to meet the interval rule by point estimate. The fitted score advantage is fragile. Its score minus calibrated tilt was −0.129 (95% interval −0.427 to +0.028). The sensitivity check (`results/score_sensitivity.csv`, local) omits each person in turn from the average while keeping all fits fixed. Omitting one person changes that difference to +0.015. In this recording the forward filter's mean interval width was 1.783 m/s² and coverage was 99.1%, versus 0.229 m/s² and 24.4% for tilt. The right panel in the [coverage figure](../../../figures/alltracker/step2_coverage.png) shows this pair. All participants remain in the main results.

**Checks and limitations.** The [motion tests](../../../results/alltracker/known_motion.csv) and all ten recorded sign checks (`results/recorded_sign.csv`, local) passed. In five separate development participants the required positive Y axis was strongest in 26 of 40 sensor–recording pairs for AllTracker, below the 80% target. The counts were lumbar 8, sternum 6, thigh 9 and shin 3 out of 10 each. We retained the original pitch axis. The matched LK check passed 25 of 40. All 68 participant folds completed and passed the fit and waveform checks. The AllTracker shin scale reached its upper bound of 5 in 33 of 34 fits. Treat the fitted gains cautiously as physical calibration. See fit diagnostics (`results/fit_diagnostics.csv`, local).

## How to reproduce the analysis

Run `WORKERS=17 ./run.sh` from this directory on the lab server. The script uses the active Python environment, the [original course code](../README.md), its completed `results/{coverage.csv,views.csv,clips.csv,inputs/}`, the standing tracks in `stupid idea/extension/stage_9/results/standing_tracks`, and the lab archive at `/Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker`. It uses CPU fitting. A matching input and code hash allows each saved fold to be reused. To regenerate only the figures, run `python plot.py` here.

1. `inputs.py` verifies AllTracker increments and timestamps against the paper archive for the measured regions in 157 evaluation views and 21 development views. It projects the paired tracks onto the same anatomical forward axis and uses common masks, background decisions, observation windows, geometry and camera weights. The model uses the patch locations from the earlier project. The shin lies 38% of the distance from ankle to knee. The pelvis and upper trunk lie 12% and 77% of the distance from hip to shoulder. The model approximates the pelvis point as the hip.
2. `test_trackers.py` checks paired data, tilt and translation signs, frequency bins, likelihood and covariance. It also compares the 10 Hz estimates and cross-time covariances to the 30 Hz calculation at observation times for both filtering and smoothing.
3. `train.py` fits 34 leave-one-participant-out folds per tracker, holding both eye conditions and every camera together. Each fold estimates camera disagreement at lags 1–15 on the 10 Hz grid, up to 1.5 s. Camera pairs need overlapping data for all three body regions. The other participants provide the motion, sensor noise, camera scale and personal sway priors. The held-out participant supplies only video for personal adaptation.
4. `score.py` applies camera updates at 10 Hz and scores the original 30 Hz lumbar IMU windows. At intervening frames the Kalman model propagates without a camera update. The error persistence for a 30 Hz transition is the cube root of the fitted 10 Hz persistence. Tilt baselines use interpolated positions. The original filters and frequency bins apply to both trackers. The forward pass uses past and present observations, but centering, personal adaptation and band scoring use complete recordings.
5. `compare.py` reconstructs the prior virtual IMU comparison from archived HDF5 outputs, route records and cached orientations. It checks the held-out identity and the saved acceleration. The lumbar accelerometer used the tilt route on every scored clip. For the sign correction it inverts the dynamic tilt relative to the mean body orientation and recomputes gravity. The frozen GVHMR → WIMUSim output is checked against the original course input. These are saved pipeline comparisons with common scoring windows. The router retains its own preprocessing. The comparison between AllTracker and paired LK holds the rest of the reconstruction pipeline fixed.
6. `plot.py` renders the ten PNG files. View checks (`views.csv`, local) include the source hashes. AllTracker scores (`results/clips.csv`, local) and matched LK scores (`matched_lk/results/clips.csv`, local) include both conditions and both sensor channels. The saved router scores (`results/dl_clips.csv`, local) cover lumbar AP acceleration. [Summary](../../../results/alltracker/comparison.csv) and [paired differences](../../../results/alltracker/paired_comparisons.csv) use `alltracker`, `lk`, `original_lk` and `dl` as source IDs. Paired differences are AllTracker minus the reference. Within AllTracker, see [RMSE and interval score differences](../../../results/alltracker/paired_bootstrap.csv).
