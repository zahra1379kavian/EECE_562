# State-space reconstruction at 15 IMU sites

[Workflow](../../../docs/reproduction.md) · [Results](../../../results/full_body) · [Figures](../../../figures/full_body)

Signal catalog (`results/catalog.csv`, local) · HDF5 files (`results/virtual_imu/`, local) · [Standing by site and axis](../../../results/full_body/sway_sites.csv) · [All tasks by site](../../../results/full_body/task_sites.csv) · [All tasks by axis](../../../results/full_body/task_axes.csv) · [Verification](../../../results/full_body/verified.json)

The archive contains 1,040 clips, 40 from five development participants and 1,000 from 35 evaluation participants. The camera and IMU timing comes from the existing paired archive. Each file contains all 15 sites, including when individual tracks were missing. Of 15,000 evaluation site–clip pairs, 268 had no valid local increment. The position model still uses the video body trajectory in these cases. The new implementation leaves the previous lumbar model and all its outputs in place.

## Reading a signal

After generating local predictions with the lab data, read one recording on its original clock from this directory.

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

Each row contains three local components in m/s² or rad/s. The accelerometer signal includes gravity. The quaternions use wxyz order and map local coordinates to world coordinates. The orientation and angle fields follow the existing virtual IMU file format. Interpolation to the nominal 128 Hz clock does not increase the camera bandwidth. The HDF5 files also include `Native/Time` in microseconds and `Native/source_sample_index`. `track_increments` counts local observations across all usable views.

| Site | ID | Site | Left | Right |
|---|---|---|---|---|
| Forehead | 7507 | Upper arm | 7457 | 7461 |
| Sternum | 7490 | Wrist | 7468 | 7467 |
| Lumbar | 6360 | Hand | 7449 | 7445 |
| | | Thigh | 6306 | 6307 |
| | | Shank | 7450 | 7464 |
| | | Foot | 7469 | 7452 |

## Model and scope

`inputs.py` reads the archived GVHMR positions, body orientations, camera geometry and AllTracker increments. It subtracts available background motion. For sway it omits zoom correction and ignores a background reference whose excursion exceeds 5 cm. For moving tasks it corrects for apparent motion from camera scale changes. A 30 Hz position trajectory predicts displacement between consecutive tracking timestamps using linear interpolation. Invalid increments are omitted. No missing site is replaced by another site's signal.

`smoother.py` solves the block-banded Gaussian smoothing equations in double precision. Standing uses a Matérn 5/2 prior for each position coordinate and for the orientation matrix entries. Moving tasks use an integrated white jerk prior with diffuse initial conditions. The variance weights depend on the video measurements and are treated as fixed during the solve. A second stage estimates orientation from body pose with a tilt contribution during sway or a neighbor correction during movement. It projects smoothed matrices onto SO(3) before computing gravity-referenced force and angular rates. Neighbor pairs from the original stage 7 model are defined in [imu_kinematics.py](../imu_kinematics.py). The procedure conditions orientation on the estimated positions and does not propagate full joint uncertainty across sites. It extends the state-space approach with a separate 3D model. The sagittal model's bend bound and posterior uncertainty only apply to the original lumbar experiment.

`fit.py` minimizes normalized waveform RMSE over 12 configurations per regime. It uses centered bandpassed signals, with no fitted axis rotation. The loss is averaged over clips for each subject, site, task and modality, then takes the median across sites and modalities, the mean across subjects and the mean across tasks. Development IDs and candidate settings are in [settings.json](../../../results/full_body/parameters.json). Both selected solutions lie on grid boundaries. The grid was a finite comparison and does not establish optimality. Held-out IMU amplitudes never enter reconstruction. The archived synchronization and paired time windows still depend on the recordings.

The first pass exposed a discrepancy between nominal virtual mount axes and the gravity-aligned worn axes. Standing rotations now use a fixed transformation per site computed from its mean video rotation, the horizontal direction between the thighs and world vertical. This correction was made after inspecting evaluation results. Treat results as exploratory. The original pass is summarized in `nominal_frame.csv` with its development scores and settings. The same candidates won under both conventions. The earlier pass can be reproduced by omitting the final constant right multiplication in `orientations` in a separate copy of the analysis. Agreement is weak at several sites, particularly during quiet standing. These outputs do not establish interchangeability with worn sensors.

## Scoring

- [Standing](../../../results/full_body/sway_sites.csv) uses the original 31 eyes-closed and 32 eyes-open trials. Every reference and prediction passes through the existing 10 Hz low-pass, 30 Hz resampling and 0.1–3.5 Hz cosine projection. The `ax` and `gy` fields are the two original target axes. `acc` and `gyro` pool all three centered axes. RMSE is per component. Correlation is signed at zero lag. The [spectral comparisons](../../../results/full_body/sway_bands.csv) reproduce the earlier lumbar control before computing all 90 channels.
- [Intervals](../../../results/full_body/intervals.csv) use pointwise absolute errors of the other participants in the same eye condition, site and axis. Each person receives equal weight. These empirical 95% intervals assess the matched standing signals only. Their coverage is not a guarantee for new participants.
- [Full archive](../../../results/full_body/task_sites.csv) covers 999 evaluation clips with at least 2.5 seconds of paired signals. The TUG clip that failed the duration requirement still has a saved prediction. `rmse` and `r` use unaligned axes in the 0.1–6 Hz band with angular rates in rad/s. `state`, `body` and `routed` use the paper's opposite-half proper rotations for scoring only and angular rates in degrees/s. [Benchmark](../../../results/full_body/benchmark.csv) includes the separate 220-window comparison. [Router comparison](../../../results/full_body/loss_by_task.csv) uses the archived 28,500 eligible site–signal units and its ridge scoring rule.
- [Feature agreement](../../../results/full_body/feature_agreement.csv) uses common valid clips within each participant. [Generator agreement](../../../results/full_body/generator_agreement.csv) recomputes every comparator on shared windows, so some sample counts and results differ from the earlier paper. [Paired changes](../../../results/full_body/paired_features.csv) compare the 15-site smoother with the body-only model. These are distinct from the 63 matched standing trials. Multiple feature and axis comparisons are exploratory.

## Reproduction

Run `./run.sh` on the lab server from this directory. It uses the active Python environment, the existing `stupid idea/extension_corrected/method1_fixed/paper` pipeline, its frozen simulation and camera archives on `/Data`, the paired recording mount, and the prior AllTracker course outputs. `WORKERS` controls the CPU process count. A lock prevents duplicate pipeline writers. The runner writes only below this directory. It does not edit the manuscript. Large signals, local caches, per-clip scores and logs remain on disk. Input hashes, signal checksums and run settings are in inputs.csv (`results/inputs.csv`, local), catalog.csv (`results/catalog.csv`, local), run.json (`results/run.json`, local) and checksums.json (`results/checksums.json`, local).

`test_smoother.py` checks a dense Gaussian conditional solution, gravity, rotation direction, missing tracks and distinct synthetic accelerations. `generate.py` verifies values against the saved files. `verify.py` independently checks file hashes, sample alignment, quaternion-derived rates and the identity between axis and pooled squared errors. The manuscript's `ssm_*.png` figures were copied from [figures](../../../figures/full_body). The [manuscript](../../../manuscript) includes the comparison with BMIR.
