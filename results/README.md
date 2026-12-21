# Results

The primary experiment measures anteroposterior (AP) specific force at the lumbar site during eyes-closed standing. The tables below separate the matched standing experiment from comparisons across five mobility tasks.

| Question | Data | Implementation |
|---|---|---|
| How accurately does BMIR recover known motion? | [Five prescribed motions](known_motion/simulated_sites.csv) · [19 rendered videos](known_motion/rendered_sites.csv) | [Known motion](../src/experiments/analysis/known_motion/) |
| How well does it reproduce lumbar sway? | [RMS and power](bmir/ap_agreement.csv) · [Waveform differences](bmir/sway_paired.csv) · [Frequency response](bmir/lumbar_frequency.csv) | [BMIR](../src/experiments/biomechanical/) |
| How do estimates vary by site and axis? | [Standing](bmir/sway_sites.csv) · [All tasks](bmir/task_sites.csv) · [Axes](bmir/task_axes.csv) · [Intervals](bmir/intervals.csv) | [Kinematic model](../src/experiments/biomechanical/skeleton.py) |
| How does an independent 3D smoother compare? | [Paired comparison](bmir/comparison.csv) · [Independent estimates](full_body/) | [Full-body model](../src/experiments/full_body/) |
| What changes with the point tracker? | [AllTracker](alltracker/) · [Matched Lucas–Kanade](matched_lk/) · [Original lumbar study](lumbar/) | [Tracker comparison](../src/experiments/alltracker/) |
| Where does frequency limit recovery? | [Band scores](frequency/bands.csv) · [Synthetic benchmarks](frequency/simulation.csv) · [Timing controls](frequency/timing.csv) | [Frequency analysis](../src/experiments/alltracker/steps34/) |
| What motivated the model? | [Pilot](pilot/) · [Joint estimation](joint/) · [Bend predictability](bend/) | [Study notes](../docs/notes/) |

## Reading the tables

- In the BMIR tables, `state` means BMIR and `gain` denotes calibrated pelvis lean. In the independent smoother tables, `state` refers to that smoother. Sensor `6360` is lumbar, `ax` is AP force and `gy` is pitch rate. See the [sensor map](../src/experiments/biomechanical/#read-a-recording).
- The matched standing analysis uses 31 eyes-closed and 32 eyes-open trials from 34 people. Both conditions for each person were held out together. The broader [evaluation](bmir/verified.json) scored 999 of 1,000 evaluation clips. One timed up-and-go window had less than 2.5 seconds of valid support. The 40 development clips were used separately.
- The known-motion tables average 40 trials per prescribed condition and take the median of 34 overlapping training folds per rendered clip. The folds share the same rendered body and camera. Missing correlations or gains indicate a constant reference.
- `geometry_check.csv` contains condition medians. `parameters.json` gives candidate and selected settings. The fold columns in the synthetic video files use numbers in place of participant codes. Participant-level recordings and scores are kept locally.

[![Recovered AP force amplitude and correlation by sensor, frequency and displacement](../manuscript/figures/bmir_rendered_sites.png)](../manuscript/figures/bmir_rendered_sites.png)

Each cell shows recovered amplitude as a percentage of the reference. Color shows correlation. The feet are stationary and contribute to RMSE only. Rebuild this figure with `make figure`.
