# AllTracker experiments on known motion and frequency limits

[Workflow](../../../../docs/reproduction.md) · [Results](../../../../results/frequency) · [Figures](../../../../figures/frequency)

These are Steps 3 and 4 of the [experimental workflow](../../../../docs/reproduction.md). The real-data analysis uses the [Step 2 AllTracker fits](../README.md). The primary outcome is forward–backward (AP) lumbar acceleration with eyes closed. These are internal checks on a dataset that also informed the design.

**Main finding.** The smoother recovered the timing of slower sway but underestimated its amplitude. The largest squared coherence gap was 0.292 with the original shared bend prior and 0.135 with an exploratory participant-specific prior. Both gave the same waveform.

[Frequency results](../../../../figures/frequency/step4_frequency.png) · [Example rendered trial](../../../../figures/frequency/step3_example.png) · [All rendered conditions](../../../../figures/frequency/step3_rendered.png) · [Numerical trials](../../../../figures/frequency/step3_simulation.png) · [Secondary results](../../../../figures/frequency/step4_secondary.png) · [Trunk bend](../../../../figures/frequency/step4_bend.png)

## Step 3. Motion with a known answer

### Numerical tests

The [simulation summary](../../../../results/frequency/simulation.csv) averages 40 independent noise draws per imposed motion and 80 draws from the fitted model. Each trial lasts 20 s. Cameras update at 10 Hz, estimation and scoring use 30 Hz, and the primary band is 0.1–3.5 Hz. Three cameras have pixel scales of 3.0, 5.8 and 6.7 mm/pixel. A fixed geometry approximates the sample medians. The first saved training fold supplies the parameters. We use its training prior and re-estimate personal sway from video for each imposed motion. The held-out person's fitted personal values are discarded for synthetic trials.

Each imposed motion uses a 0.5 Hz cosine. Pure tilt rotates the lower back by 5 mrad while the hip compensates so the lumbar position stays fixed. Translation moves it 5 mm while the trunk stays upright. The combined case adds the two motions. Hidden bend changes lumbar angle by 5 mrad while preserving mean trunk tilt and all three camera positions. The stationary and bend cases share identical camera noise, and their predictions were identical. The forced motions use physical patch displacements without the learned camera gains. They test transfer beyond the model's own assumptions.

| Motion | True RMS | Predicted RMS | RMSE | Mean correlation |
|---|---:|---:|---:|---:|
| Tilt | 0.0347 | 0.0023 | 0.0349 | −0.084 |
| Translation | 0.0349 | 0.0259 | 0.0131 | 0.949 |
| Combined | 0.0696 | 0.0257 | 0.0460 | 0.948 |
| Hidden bend | 0.0417 | 0.0014 | 0.0417 | 0.001 |
| Stationary | 0 | 0.0014 | 0.0014 | Undefined |

AP acceleration is in m/s². The intervals covered every noiseless AP sample in these small imposed motions, including the missed tilt signal. Their width explains how that can happen. For the separate model-generated trials the simulation draws the full stationary state, tracking errors and IMU noise with known fixed parameters at the training prior mean. The 95% intervals covered 94.4% of true AP samples, 94.6% of simulated AP readings and 94.7% of simulated pitch readings. This checks the uncertainty calculation under its assumptions.

Mean correlation between inferred and imposed tracking errors ranged from 0.92 to 0.98 across the five imposed cases. Fitting camera disagreement on the 40 stationary trials underestimated tracking-error variance by 20–37% across sites. Centering short tracks can remove slowly varying error. See [noise estimates](../../../../results/frequency/simulation_noise.csv) and [all trials](../../../../results/frequency/simulation_trials.csv). Position is in metres, angles in radians and pitch rate in rad/s.

### Rendered video

The earlier dressed SMPL-X renderer now rotates the body about the ankle axis, with a smooth transition to planted feet. A fixed camera views the subject from 60° off frontal. The lumbar reference follows the prescribed horizontal path exactly. Acceleration includes tangential and centripetal terms and projected gravity. Numerical derivatives independently check the analytical force and pitch rate. The decoded chest movement agreed in direction with the input in all 18 moving clips.

We rendered one stationary control and 1, 5 and 20 mm peak lumbar displacements at 0.25, 0.5, 1, 1.5, 2.5 and 3.25 Hz. Each video lasts 12 s at 30 frames/s. RTMW-L initializes patches, and the original pretrained AllTracker processes every third frame. One clip had a gap in the right shin. We used the complete left shin for every clip, matching all 63 scored recordings. The camera projection uses the known nominal image scale. We analyze the central 8 s, fit a sinusoid and a trend, and compare amplitudes and phase after applying the same band projection to truth and predictions. Coverage here uses intervals for the noiseless target.

For 5 mm at 1 Hz, the first fit gave correlation 0.957 and recovered 27.3% of AP amplitude. Across all 34 fitted models the median was 27.2% (interquartile range 27.1–27.4%). At 20 mm, median recovery dropped from 82.3% at 0.25 Hz to 44.8% at 3.25 Hz. The 1 mm trials produced very little predicted acceleration. The stationary control gave about 0.0002 m/s² RMSE. These are stress tests on one body and view. The fastest large motions exceed typical quiet standing. The folds overlap substantially and are a sensitivity check on the fitted parameters.

[First-fold scores](../../../../results/frequency/rendered.csv) · [All 646 model and scene combinations](../../../../results/frequency/rendered_folds.csv) · [Quartiles](../../../../results/frequency/rendered_quartiles.csv)

## Step 4. Frequency dependence

We reconstructed the final smoother and correlated-error smoother for every saved fold. Each reconstructed waveform matches the saved Step 2 prediction. All 31 of 32 eyes-closed and 32 of 34 eyes-open recordings retained by Step 2 were scored, from 34 people. The entire participant was held out, including both eye conditions. No rotation, timing or gain was fitted to the held-out IMU.

| Eyes closed, AP | Expected, shared | Expected, scaled | Measured | Median amplitude ratio | Phase |
|---|---:|---:|---:|---:|---:|
| 0.2–0.5 Hz | 0.186 | 0.347 | 0.478 | 0.534 | −1.8° |
| 0.5–1 Hz | 0.106 | 0.192 | 0.327 | 0.329 | −7.9° |
| 1–2 Hz | 0.082 | 0.087 | 0.041 | 0.147 | −17.1° |
| 2–3.5 Hz | 0.048 | 0.043 | 0.016 | 0.045 | −172.6° |

**Exploratory analysis.** After inspecting the shared prior results, we applied the two video-derived multipliers to the residual bend standard deviation and inverse time scale in `personal_bend`. This reuses the original folds and leaves the fitted noise parameters unchanged. The largest eyes-closed AP gap was 0.135 at 0.5–1 Hz (95% bootstrap interval 0.049–0.292). The decision flags compare point estimates with the original thresholds. They do not account for selecting the variant after evaluation.

Mean [interval coverage](../../../../results/frequency/intervals.csv) fell from 96.0% to 91.4% and the mean interval score fell from 0.598 to 0.424 m/s². Participant coverage (`results/participant_intervals.csv`, local) fell below 90% for 11 of 31 people with the scaled prior, compared with two with the shared prior. The [paper figure](../../../../figures/bmir/bayes_frequency.png) compares both priors. To repeat this analysis with the existing Step 2 fits, run `spectra.py`, `frequency.py` and `checks.py` in order.

Agreement is squared coherence, between 0 and 1. It measures consistency in timing and relative amplitude at a frequency. It differs from the waveform correlation reported in Step 2. An estimate can have high coherence while its amplitude is too small. Positive phase means a lead. Phase is poorly constrained at low coherence, particularly in the highest band.

**Frequency range.** The measured spectrum exceeded the per-frequency 95th percentile of scrambled timing through 1.6 Hz with eyes closed. For an exploratory, stricter comparison we took the maximum across 35 frequencies in each of 2,000 scrambles and used its 95th percentile. Acceleration exceeded this threshold continuously from 0.1 through 1.0 Hz with eyes closed and through 0.8 Hz with eyes open. Pitch rate reached 0.7 Hz in both conditions. This describes detectable timing information in these recordings. Amplitude recovery was already poor below those limits. The frequency grid has 0.1 Hz spacing, and 1.1 Hz was close to the eyes-closed threshold.

**Planned decision.** For the final smoother the maximum absolute gap was 0.292 for eyes-closed AP (95% participant bootstrap interval 0.137–0.454) and 0.227 for eyes-open AP. The corresponding pitch gaps were 0.308 and 0.216. All four point estimates exceeded both targets. The correlated-error smoother also failed, with a largest eyes-closed AP gap of 0.761. Neither the pass rule nor the primary four bands depend on the exploratory timing threshold.

[Four bands and main band](../../../../results/frequency/bands.csv) · [Frequency curves](../../../../results/frequency/frequency.csv) · [Timing controls](../../../../results/frequency/timing.csv) · [Decisions](../../../../results/frequency/decisions.csv) · Individual bands (`results/participant_bands.csv`, local) · Individual spectra (`results/spectra.csv`, local)

### How the agreement calculation works

For a fixed fold, let X be a Fourier coefficient of the conditional mean prediction and Y the corresponding coefficient of the recorded IMU. Under the model the prediction error Y − X is orthogonal to X. Consequently the cross-power equals the predicted power, and squared coherence equals predicted power divided by total power, or one minus posterior error power divided by prior total power. Both powers include the appropriate IMU observation noise in the recorded signal and its error. Fitted parameters are held fixed.

We apply the exact Step 2 0.1–3.5 Hz cosine projection to the signals and their full time covariances, then use 10 s Hann windows spaced evenly with at least 50% overlap. For each frequency we use the mean squared Fourier coefficient across windows. For each band we sum power and complex cross-power over bins before taking ratios. A boundary bin belongs to the higher band and 3.5 Hz is included. Frequencies below 0.2 Hz appear in the curves and full main band.

To give participants equal reference power, we normalize each person's spectral matrix by that person's IMU power for the measured estimate, and by model total power for the expected estimate. Expected agreement is the mean of one minus the error fraction. Measured agreement is the squared magnitude of the mean normalized cross-power divided by mean normalized prediction power. The amplitude ratio is the median square root of the prediction-to-IMU power ratio. For sensitivity the tables include unnormalized pooled spectra and a measure that normalizes both channels. Absolute values depend on weighting. For example, pooling raw powers gives the largest eyes-closed AP gap in the 1–2 Hz band and still fails the planned rule.

We bootstrap whole participants 10,000 times. Timing controls randomize cross-spectrum phase independently by participant and frequency, retaining the same phase shift across all windows for a given person and frequency. They preserve signal power. The [model check](../../../../results/frequency/model_check.csv) compares theory with pooled simulated moments for 80 independent realizations of one fixed model. The largest difference was 0.040 across the eight channel and band combinations.

### Does hidden bend explain the error?

The model assigns 83% of its predicted main-band AP error power on average to the independent bend state. Its estimated bend floor alone was 2.47 times the observed error power for the median participant. This suggests the fitted model allocates too much uncertainty to hidden bend.

We separately estimated bend rate using the lumbar minus sternum pitch gyroscopes. The model's fixed geometry converts bend rate to angular acceleration and tilt, and hence to the contribution to AP force. We measured how much residual power would fall if that estimate were added to the video prediction, without optimizing its gain or delay. The median reduction was 1.2% across 0.1–3.5 Hz (95% interval −4.2% to +7.3%) and 12.7% at 2–3.5 Hz (+9.5% to +16.2%). Subtracting the model's camera-predicted bend first increased main-band error by a median 54.7%. This second proxy is sensitive to the fitted bend coefficients.

Neither gyro difference isolates the independent hidden state. Both include sensor noise and possible mounting errors. The Step 1 pitch-axis check passed only 26/40 cases. The gyros were used solely to diagnose the residual, and their contribution cannot be interpreted as a causal fraction of error or an available video-only improvement.

## Reproduction and file guide

From this directory on the lab server, run `./run.sh`. The [launcher](run.sh) uses the existing course environment for estimation and tracking, and the lab GVHMR environment for PyTorch3D rendering. It requires the Step 2 AllTracker folds, input arrays, gains and waveforms, the original paired IMU files, licensed SMPL-X neutral template, RTMW-L weights and AllTracker checkpoint. The run used two TITAN RTX GPUs for rendering and tracking and ten CPU workers for estimation. The environment variables `PYTHON`, `RENDER_PYTHON`, `RENDER_GPU`, `TRACK_GPU` and `WORKERS` override the defaults. The plots require Times New Roman.

The launcher reuses completed scenes and tracking archives in `rendered/`. To repeat image synthesis after changing scene settings, move that directory aside before running. Numerical tests and scoring run each time. The repository includes the figures and summary tables. Intermediate arrays stay in the local run directory.

| Files | Purpose |
|---|---|
| [scenes.py](scenes.py), [render_ap.py](render_ap.py), [track_ap.py](track_ap.py) | Generate the analytical reference, render AP motion and run the prior tracking pipeline |
| [models.py](models.py), [numerical.py](numerical.py) | Apply frozen state-space parameters and run numerical tests |
| [render_scores.py](render_scores.py), [sensitivity.py](sensitivity.py) | Measure motion recovery and repeat the smoother with all training folds |
| [spectra.py](spectra.py), [frequency.py](frequency.py) | Compute spectral moments, measured bend, agreement, bootstrap intervals and timing controls |
| [checks.py](checks.py), verification record (`results/verification.json`, local) | Verify scoring, analytical signs, synthetic moments, completeness and hashes |
| [plot.py](plot.py) | Regenerate the six PNG figures from saved data |

The tables identify the final smoother as `personal` and the smoother before camera scaling as `correlated`. In [bands.csv](../../../../results/frequency/bands.csv), `raw_bend_reduction` uses the measured pitch difference and `bend_reduction` first subtracts the camera-predicted component. The waveform files under `results/` use SI units. The `rendered/` directory contains the videos, scene parameters, detected poses and tracked increments. No participant videos were copied into this directory.
