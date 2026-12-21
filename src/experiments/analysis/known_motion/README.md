# BMIR on known motion

[Workflow](../../../../docs/reproduction.md) · [Results](../../../../results/known_motion)

Table I compares all 15 sites for combined tilt and translation and for the 5 mm, 1 Hz video. Figure 16 shows AP amplitude recovery and correlation for the 13 moving sites. Both stationary feet contribute to RMSE. An empty correlation or gain means that the reference was constant.

- [Numerical results](../../../../results/known_motion/simulated_sites.csv) contain 75 rows, one per condition and site. Each value is the mean of 40 trials. The same random draws are paired across the five conditions.
- [Rendered results](../../../../results/known_motion/rendered_sites.csv) contain 285 rows, one per clip and site. Each value is the median over 34 overlapping training folds applied to one rendered body and camera. The folds measure sensitivity to training data.
- The columns beginning with `force` and `rate` summarize all three axes. The columns beginning with `ap` and `pitch` summarize forward force and pitch rate. The suffixes `true` and `predicted` denote RMS, `rmse` denotes root-mean-square error, and `r` denotes signed zero-lag correlation after centering each axis. Force is in m/s² and rate in rad/s. The suffix `gain` denotes the ratio of predicted to reference sinusoidal amplitude. Multiply by 100 for the figure.

The prescribed motion follows the original 0.5 Hz lumbar drives. Both legs move symmetrically, the feet stay fixed, and the arms and head move with the upper trunk. Added measurements use the standing model's noise settings. The videos use the original AllTracker trajectories and newly estimated GVHMR poses. The references use the renderer's geometry and prescribed rotation, including the 18 cm transition above the ankles. These results concern sagittal sway on the stated geometry. The separate 80-trial interval check still concerns the two lumbar channels with fitted sensor noise.

## Reproduction

From the repository root, run `make results-check` to recompute the site summaries from the supplied scores and compare the rounded rows with the manuscript. Run `make figure` to render the heatmap in `build/figures/`. The original figure uses Times New Roman.

For a new pose recovery, see the [lab workflow](../../../../docs/reproduction.md#full-lab-workflow). Run `./run.sh` in this directory after completing the AllTracker and BMIR stages. It writes fresh site tables here and caches poses and fold scores under `../../biomechanical/results/known_motion/`. Its checks cover 200 imposed trials, 646 lumbar video scores and a comparison with the production estimator on all 19 videos.

The table and plotting scripts default to the committed summary tables. From this directory, run `BMIR_TABLES="$PWD" python table_rows.py --check` to compare a fresh run. Set `BMIR_PAPER_DIR` to use a separate manuscript directory.
