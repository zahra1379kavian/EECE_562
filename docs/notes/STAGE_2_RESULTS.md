# Stage 2 pilot · Forward–backward lumbar sway

The expectation was that a bend term learned with sternum, thigh and shin IMUs might modestly improve camera-only lumbar AP predictions. The three variants compared no relative trunk bend (A), a bend fitted with lumbar acceleration and pitch rate (B), and a bend fitted with the same lumbar channels plus the three auxiliary pitch gyroscopes (C). At prediction time all three used the same camera-derived shin, pelvis and upper-trunk motion and training-fold coefficients. Each fold withheld the participant’s two eye conditions. The five development participants were evaluated separately from the main cohort.

The pilot uses nine Matérn 5/2 angle states with fixed time scale and noise settings, followed by a separate two-coefficient regularized fit. For C, the training-only leg gyroscopes help estimate the leg states and the sternum pitch rate contributes to the fit. The residual bend is set to zero for prediction. The [planned joint model](PLAN.md#the-model) adds three residual-bend states and fits the camera and IMU observation equations together through the Kalman likelihood. The results below apply to the pilot.

Run from `src/` on the lab server.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_stage_2.py --workers 4
```

## Primary result

The main eyes-closed comparison scored 31 of 32 clips. One clip lacked a continuous ten-second interval of valid lumbar samples. The table shows signed, zero-lag correlation and RMSE after the same 3.5 Hz low-pass and centering on each matched clip.

| Method | Median correlation | Median RMSE (m/s²) |
| --- | ---: | ---: |
| Frozen virtual IMU | 0.207 | 0.129 |
| A, no bend | 0.394 | 0.104 |
| B, lumbar-only bend | 0.512 | 0.085 |
| C, extra IMUs during training | 0.453 | 0.088 |

Relative to A, B increased mean correlation by 0.163 and reduced mean RMSE by 0.0115 m/s². Relative to B, C **reduced** mean correlation by 0.052 (paired 95% CI −0.098 to −0.020) and **increased** mean RMSE by 0.0032 m/s² (CI +0.0014 to +0.0053). C improved on the frozen virtual IMU. The same ordering held on the 34 eyes-open clips.

The estimated bend rate still had a negative median error reduction relative to a zero-bend predictor, −0.54 for C with eyes closed. The AP waveform improved when the model allowed a bend term, while the measured lumbar–sternum rate difference remained unexplained. Randomizing the phase reduced eyes-closed median correlation from 0.453 to 0.065, consistent with the original trace containing some useful timing information.

| Output | Contents |
| --- | --- |
| [`summary.csv`](../../results/pilot/summary.csv) | Waveform scores by method, cohort and eye condition |
| [`bootstrap.csv`](../../results/pilot/bootstrap.csv) | Paired participant-level comparisons with 95% intervals |
| [`ap_feature_agreement.csv`](../../results/pilot/ap_feature_agreement.csv) | Frozen AP RMS and sway-power feature agreement |
| `coverage.csv` (local) | Scored intervals, visible leg and training channel coverage |
| `waveforms/` (local) | Recorded, frozen and predicted AP and pitch traces on identical timestamps |
