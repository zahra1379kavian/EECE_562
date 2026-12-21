# Bayesian virtual IMUs at 15 sites

[Workflow](../../../docs/reproduction.md) · [Results](../../../results/bmir) · [Figures](../../../figures/bmir)

Recording catalog (`results/catalog.csv`, local) · Signals (`results/virtual_imu/`, local) · [Matched standing](../../../results/bmir/sway_sites.csv) · [All tasks](../../../results/bmir/task_sites.csv) · [Comparison](../../../results/bmir/comparison.csv) · [Verification](../../../results/bmir/verified.json)

Each HDF5 file has 15 sites, each with three local specific force components in m/s² and three angular rate components in rad/s. Specific force includes gravity. The nominal sampling rate is 128 Hz. The model runs at 30 Hz. Resampling retains the recording's timestamps without adding bandwidth.

## Read a recording

Run in this directory after generating local predictions with the lab data.

```python
import h5py
import pandas as pd

catalog = pd.read_csv('results/catalog.csv')
row = catalog.query("cohort == 'evaluation' and condition == 'eyes_closed'").iloc[0]
with h5py.File(row.virtual_imu) as file:
    time_s = file['Native/timestamps'][:]
    site = file['Native/Sensors/6360']
    valid = file['Native/valid'][:].astype(bool) & site['valid'][:].astype(bool)
    force = site['Accelerometer'][:]
    angular_rate = site['Gyroscope'][:]
    orientation = site['Orientation'][:]
```

| Site | ID | Site | Left | Right |
|---|---|---|---|---|
| Forehead | 7507 | Upper arm | 7457 | 7461 |
| Sternum | 7490 | Wrist | 7468 | 7467 |
| Lumbar | 6360 | Hand | 7449 | 7445 |
| | | Thigh | 6306 | 6307 |
| | | Shank | 7450 | 7464 |
| | | Foot | 7469 | 7452 |

Orientations use scalar-first quaternions from sensor to world axes. For standing the local axes refer to the video-derived forward, left and up frame. The first-order angular rate is the posterior angular derivative. During movement angular rate follows the derivative of the fitted rotation. Numerical differences of the exported orientations can differ from these rates. The 30 Hz signals are interpolated to the paired timestamps. At the margins of matched standing, the first and last sagittal states extend to the few samples outside the scoring grid.

## Designs and splits

- The archive comprises 40 development clips from five participants and 1,000 evaluation clips from 35 other participants. The recording catalog marks each model. All 1,040 files have predictions. A TUG window with less than 2.5 s of valid support is excluded from waveform metrics.
- The 63 matched standing trials comprise 31 eyes-closed and 32 eyes-open recordings from 34 people. For each person, the existing AllTracker fit used the other 33 participants. Both eye conditions stay together. The script validates the original input and code hashes and training lists, then reruns the 30 Hz Kalman filter and smoother using only camera rows at 10 Hz. The original training parameters are reused. Training the sagittal block from scratch is a separate operation in the parent AllTracker directory.
- Six additional standing evaluation clips and the ten development standing clips have no matched sagittal posterior. They use video pitch measurements and the same kinematic tree. The four moving tasks use a translating pelvis and rotating links. Neither set enters the matched 63-trial experiment.
- Added parameters are selected among 18 configurations per regime using development IMUs only. The loss is three-axis RMSE divided by worn RMS, averaged over a person's repeated recordings, then aggregated by taking the median across sites and signals, the mean over people, and the mean over tasks. The standing development set uses the video pitch observations. The fitted sagittal likelihood uses the original paired lumbar channels. There is no joint fit to 90 worn channels.
- The earlier independent 3D smoother remains in [full_body](../full_body/README.md). Both methods use the same archived video data. The standing frame convention was set after looking at earlier evaluation results. The comparison is exploratory. The training information differs, so it cannot isolate the effects of changing the state variables alone.

## State and measurements

The standing output uses 47 generalized coordinates plus their first and second derivatives. Four sagittal coordinates control the reference leg and lumbar pitch. Separate forehead, upper-arm and thigh increments estimate forward sway and roll jointly. The matched model uses forward sway as a proxy for upper pitch and propagates its covariance with roll. This choice followed inspection of the original sign reversals and assumes coordinated sway. The pose-only fallback retains both video trunk pitches. Pose measurements supply eight roll and yaw terms, nine relative rotations and two foot rotations. The linear Gaussian likelihood factors by block. This ignores possible shared video errors across blocks. The projected increment variances are treated as fixed working weights.

The reference ankle anchors the standing tree. Position Jacobians propagate to the pelvis, the opposite leg, the head and both arms. The opposite ankle is free. A segment rotation acts on each lever by a cross product. Each force row adds translation acceleration to the first-order change of projected gravity. Each gyroscope row selects the matching rate. The two lumbar outputs and their model-based prediction intervals reproduce the original held-out waveforms on the matched clock. Other sites can inherit large errors from the trunk or limb model.

The moving model fits centered rotation matrix entries with Matérn 5/2 states. It differentiates the polar decomposition and propagates tangential and centripetal accelerations along the skeleton. Pelvic acceleration is estimated conditional on the rotations, combining a video root observation with valid displacement increments after subtracting the relative site motion. The resulting nonlinear signals use the smoothed state estimates. The standing covariance calculation does not apply to the moving model.

## Interpreting the output

- Standing waveforms (`results/sway_clips.csv.gz`, local) give direct 0.1–3.5 Hz cosine-band scores on the original grid, along with low and high subbands. The 30 Hz estimates and observation maps are in grid (`results/grid/`, local). Their arrays follow the site order in inputs.SITES and component order ax, ay, az, gx, gy, gz. The last two dimensions of H index coordinate and derivative.
- Motion uncertainty (`results/intervals/`, local) contains pointwise posterior SD for the 90 standing channels, conditional on the fitted parameters. The calculation includes all cross-time terms. Only lumbar AP force and pitch rate have estimated sensor noise and predictive intervals for worn signals. For other channels, the columns marked motion in [intervals](../../../results/bmir/intervals.csv) compare latent intervals with worn signals as a diagnostic. They do not measure predictive calibration for a noisy recording.
- [Geometry checks by condition](../../../results/bmir/geometry_check.csv) separate the gravity and translation contributions to sternum AP force. Compare `old_total_r` (upper pitch derived from the lumbar bend fit) with `total_r` (video sway) on the same clock. Weak correlations at the feet and some arm sites limit interpretation.
- Axis scores (`results/axis_scores.csv.gz`, local) contain 89,910 direct 0.1–6 Hz scores. Two supplementary left-shin vertical traces from one participant have variation below 0.000001 m/s². Double precision preserves that variation. Their correlations have little physical meaning.
- [Paired comparison](../../../results/bmir/comparison.csv) uses the two native archives with identical filtering and clocks for each method. Standing uses the same 63 windows after resampling both signals. Direct 30 Hz posterior values in the main table can differ slightly because they avoid this round trip. Each task uses the participant median across sites and clips, followed by group medians and 10,000 paired bootstrap resamples. The difference is the median of within-person differences.
- [Waveform benchmarks](../../../results/bmir/benchmark.csv) use the established rotation alignment on the opposite half for scoring. The direct scores in [task_sites](../../../results/bmir/task_sites.csv) stay in the original axes. [Feature agreement](../../../results/bmir/feature_agreement.csv) uses common valid clips for each measure. In the generated CSV files state identifies the Bayesian model.

## Reproduce

Run `./run.sh` from this directory on the lab machine. `WORKERS` defaults to ten. `PYTHON` selects the interpreter. Each stage writes a log under results. Generation and evaluation reuse files only when their fingerprints agree. The runner uses the source archive, the shared full_body video cache and independent comparison results, the existing alltracker folds, and alltracker/steps34 spectra. It checks the source files underlying the original fit. Paired timestamps, masks and source indices define the evaluation windows. Held-out worn signal values enter scoring only.

The runner writes a manuscript candidate to results/main.tex using the labeled tables in the current manuscript. It leaves the working manuscript alone. It saves the figures in figures and the file checks in results/checksums.json. The lab run also verifies each saved channel against a fresh reconstruction and compares the independent smoother with its archived traces. The numerical tests check a dense Gaussian reference, the projected covariance, angular derivatives, rigid-body propagation, hidden bend and signs.
