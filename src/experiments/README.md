# Video estimates of the lumbar IMU during quiet standing

[Workflow](../../docs/reproduction.md) · [Results](../../results/lumbar) · [Figures](../../figures/lumbar)

This directory implements Steps 1 and 2 of the [experimental workflow](../../docs/reproduction.md). The primary outcome is lumbar anteroposterior (AP) acceleration at 0.1–3.5 Hz with eyes closed. This is internal validation on recordings that already informed the project.

## Main findings

[Baseline comparison](../../figures/lumbar/step1_baselines.png) · [Ablation](../../figures/lumbar/step2_ablation.png) · [Coverage by participant](../../figures/lumbar/step2_coverage.png) · [Example recording](../../figures/lumbar/step2_example.png) · [AP bands](../../figures/lumbar/bands_acc.png) · [Pitch bands](../../figures/lumbar/bands_pitch.png) · [Axis check](../../figures/lumbar/pitch_axis.png)

**Step 1.** Corrected tilt with one training gain had the lowest median error on the primary outcome, 0.0530 m/s². Its mean paired RMSE difference from zero prediction was −0.0220 m/s² (95% participant bootstrap interval −0.0290 to −0.0155). Its median correlation was 0.81 at 0.1–1 Hz and 0.43 at 1–3.5 Hz. A positive scalar gain changes RMSE and leaves correlation unchanged. Median measured AP power below 0.1 Hz was 49.9% of the full band with eyes closed and 55.0% with eyes open.

**Step 2.** The correlated-error smoother improved on the white-noise smoother. Its median RMSE fell from 0.2733 to 0.0651 m/s² and median correlation rose from −0.175 to 0.790. Compared with calibrated tilt, however, mean participant RMSE increased by 0.0371 m/s² (95% interval 0.0076 to 0.0872). Neither the final smoother nor the forward filter beat both accuracy baselines. Their median RMSEs were 0.0771 and 0.0770 m/s² respectively.

**Decision.** No state-space model met either interval criterion. The correlated model met the 90–98% mean coverage target at 96.9%, but its mean width was 0.707 m/s² versus 0.266 for calibrated tilt. Its mean interval score was 1.522 versus 0.554, a paired difference of +0.968 (95% interval +0.312 to +2.176). Lower is better. The Butterworth baseline narrowly met the rule by point estimate at 94.7% coverage and 0.547 score. Its score difference from calibrated tilt was uncertain (−0.007, 95% interval −0.030 to +0.006). These results support a course project on limits of video-based inference. They do not establish reliable state-space uncertainty.

**Why the mean is misleading.** For the correlated model, 19 of 31 participants had 100% coverage. One recording had 17.0% coverage, and the other 30 had at least 97.6%. The low-coverage participant also had the narrowest intervals in this model and the highest RMSE. That fold estimated the AP observation noise at its lower bound. The example figure uses the recording with median final-smoother RMSE. All participants, including the large miss, contribute to the tables.

**Fit limitations.** The optimizers reported convergence across all 34 folds. Even so, the shin camera gain reached its upper bound of 5 in 33 folds, and a bend coefficient reached a bound in 32 scale fits. The white-noise model reached a lumbar noise bound in 28 folds. The scale model’s median AP correlation dropped to −0.003. The results describe this bounded fit with fixed starting values. The gains cannot be interpreted as reliable physical calibration.

## Reproduce

From this directory on the lab server, run the following with the repository environment and the original data mounts available.

```bash
WORKERS=17 ./run.sh
```

The run used Python 3.10, NumPy 1.24.4, SciPy 1.15.3, PyTorch 2.1.2, Numba 0.60.0, pandas 2.3.3 and Matplotlib 3.10.9. The numerical work uses CPU float64. The plots require Times New Roman. The parent project supplies the catalog, real and simulated HDF5 recordings, pose geometry and archived tracking outputs. No new videos or model checkpoints are needed.

- `test_course.py` checks tilt, translation, pitch direction, frequency bins, the likelihood and its gradient, and the filter and smoother against direct Gaussian calculations.
- `prepare.py` reconstructs each camera view. For Step 1 alone, run `evaluate.py --step1-only` after preparation.
- `fit.py` saves one file per held-out participant and reuses folds with matching input and code hashes. The selected worker count applies to fitting. Run only one writer at a time.
- `evaluate.py` scores both steps. `check_results.py` checks fold membership and verifies the scores from saved waveforms. `figures.py` regenerates the PNGs from the results.

## Matched recordings and signs

Five development participants supplied ten clips for the original pitch-axis and recorded-sign checks. They were excluded from all fitting and evaluation. Each of the 34 evaluation participants was held out once, with both eye conditions and every camera together. The other 33 people provided the training data. The code fits no rotation, gain or clock shift to a held-out IMU.

All methods scored the same 31 of 32 eyes-closed clips and 32 of 34 eyes-open clips. One closed clip was shorter than ten seconds. Two open clips had no usable torso tracks. The common window is the longest contiguous interval of paired, valid lumbar and frozen outputs with pelvis observations on the 30 Hz video grid. The native lumbar IMU and frozen GVHMR → WIMUSim signals receive an 8th-order 10 Hz anti-alias low-pass before interpolation. The frozen body-model prediction is an external comparator. The tilt and state-space methods share the same archived Lucas–Kanade observations, joint geometry, clocks and masking rules.

We used the original shoulder and heel-to-toe projection, foot-motion mask and 0.12 s maximum interpolation gap. Four nominal camera views had no usable samples. The new count of three-view clips is 17 closed and 21 open. Five closed and two open clips have one view. In one camera for both clips from the same person, the background reference moved by 0.20 and 0.68 m along AP. To avoid injecting that motion, background subtraction is skipped when the reference excursion exceeds both 5 cm and the observed pelvis range. This video-only rule was added after inspecting the inputs. See view decisions (`results/views.csv`, local).

Positive forward lean gives negative force, and forward acceleration gives positive force. At 0.02 rad, static lean gives −0.1961 m/s². With an upright trunk, forward acceleration of 0.30 m/s² gives +0.30 m/s². The tilt-only estimate omits translation. The low-frequency recorded acceleration agreed in sign with integrated lumbar pitch in all ten development clips. The Y gyro axis had the strongest absolute correlation with camera rate and positive sign in only **24/40 pairs**. The 80% check failed. The site counts were lumbar 8/10, sternum 5/10, thigh 8/10 and shin 3/10. Seven shin clips had |r| ≤ 0.2 on all three axes. This check cannot distinguish tracking errors from mounting differences. The original Y axis was retained throughout.

## Estimation choices

**Baselines.** Corrected tilt divides the inverse-pixel-variance weighted pelvis displacement by shin plus thigh length. It predicts −9.80665 times this angle and its positive time derivative. The calibrated version fits one nonnegative, zero-intercept least-squares gain on training AP data in the main band. Each person has equal weight after averaging their conditions. The same gain applies to acceleration and pitch rate in every band. The Butterworth comparison adds a zero-phase fourth-order 1 Hz low-pass to the calibrated tilt, using the planned low/high split as the cutoff.

**Motion and tracking.** The joint model uses the four Matérn 5/2 coordinates and lumbar observation equations of [variant B](../joint_model.py). The lumbar accelerometer and pitch gyro enter the training likelihood. Other IMUs are excluded. Each view and each tracked region has its own observation. Pairwise differences divided by the root sum of squared metres-per-pixel scales cancel common motion. We averaged lag covariances over pairs and conditions within person, then took participant medians for variance and normalized autocorrelation. The white model uses this variance with independent errors. The next model allocates the same variance between white error and independent AR(1) states, fitting the correlated fraction and persistence by least squares at lags 1–15. Single-view clips use the same training estimates.

**Fitting.** Each white and correlated fit starts at fixed constants. Bounded L-BFGS-B optimizes the joint Kalman likelihood for motion rates and sizes, bend coefficients and lumbar noise. The scale model starts from that fold’s correlated fit and adds positive gains on the three camera rows, bounded to 0.2–5. The final smoother and filter share the scale fit. Two multipliers adjust the visible coordinates’ size and speed. We fit a Gaussian prior to log multipliers estimated from each training participant’s video, then estimate the held-out multipliers by maximum a posteriori inference on that person’s video alone. No pooled full-group initialization or extra-IMU variant is used.

**Frequency bands.** We removed each track’s mean and preserved slow variation. The same orthonormal type-II cosine transform selects frequencies k × 30 / (2N) on each N-sample window. The bands are (0, 0.1), [0.1, 1), [1, 3.5] Hz. Their union is the full score. The latter two form the main band. The subbands add exactly, with no double counting of boundary bins. This scoring choice differs from the exploratory filters in the plan. The lowest band contains fewer than three cycles on these recordings. The forward Kalman pass uses frames through the current time. Participant adaptation, centering and band scoring use complete recordings, so its results describe an offline comparison.

**Intervals and statistics.** The model predicts the recorded IMU. Pointwise Gaussian intervals propagate the full cross-time error covariance and lumbar observation noise through the same band projection as the means. They condition on fitted parameters. The tilt and Butterworth intervals use the weighted 95th percentile of absolute errors from inner participant-held-out predictions within the training set, separately by condition, channel and band. Width means the entire upper-minus-lower span. The 95% interval score adds 40 times the distance outside the interval to its width. Smaller scores are better. We average within clip and then across people for coverage, width and score. Tables give median zero-lag Pearson correlation and both median and mean RMSE. Zero prediction has undefined correlation. Intervals for coverage and paired mean differences resample participants 10,000 times with seed 19.

## Saved outputs

| File | Contents |
|---|---|
| [Step 1](../../results/lumbar/step1.csv) and [Step 2](../../results/lumbar/step2.csv) | All conditions, channels and bands. Units are m/s² for AP and rad/s for pitch. Coverage is a fraction. |
| [Decisions](../../results/lumbar/decision.csv) and [paired comparisons](../../results/lumbar/paired_bootstrap.csv) | Fixed targets and bootstrap intervals for method minus reference |
| Clips (`results/clips.csv`, local), coverage (`results/coverage.csv`, local), drift (`results/drift.csv`, local) | Individual scores, windows, exclusions and AP power below 0.1 Hz |
| [Signs](../../results/lumbar/known_motion.csv), recorded direction (`results/recorded_sign.csv`, local), axes (`results/pitch_axis.csv`, local) | Known motion and development checks |
| Gains (`results/gains.csv`, local) and fit diagnostics (`results/fit_diagnostics.csv`, local) | Training gains, boundary flags and personal estimates |
| `results/folds/`, `results/settings.json`, `results/evaluation.json` | Per-fold parameters, training lists, optimizer diagnostics, hashes and settings |
| `results/inputs/` and `results/waveforms/` | Local matched inputs and estimates. Prediction arrays have time, band and channel axes. Keys ending in `_half95` hold the distance from the mean to each endpoint. |
