# Research plan for reconstructing lumbar sway from video

**Research question.** Can recordings from the sternum, thigh and shin help a model predict a new person’s lumbar IMU from video more accurately than training with the lumbar IMU alone? The first experiment targets forward–backward (anteroposterior, AP) sway. It predicts the lumbar accelerometer’s forward reading in m/s² and the gyroscope’s pitch rate in rad/s. Eyes-closed standing is the primary test. Eyes-open standing tests whether the result carries across conditions.

Consider two postures with the same pelvis and shoulder positions. In one, the lower trunk leans farther forward and the upper trunk bends back. The camera landmarks can look identical. Yet a change of just 0.3° in lumbar tilt near upright changes the forward gravity contribution by about 0.051 m/s². The lumbar and sternum gyroscopes tell us when the two segments rotate differently during training. Can visible leg and trunk motion predict any of that difference in a new video?

## Why test this on the existing recordings?

In the eyes-closed recordings, measured lumbar AP acceleration had an RMS of **0.057 m/s²** in the 0.1–6 Hz band. The current reconstruction error was **0.072 m/s²**. In a separate decomposition, the tilt component alone gave an absolute-agreement intraclass correlation, ICC(A,1), of **0.49** for AP sway power. Translation alone gave **0.10** and the complete virtual sensor gave **0.50**. This makes local lumbar tilt a plausible source of improvement. These feature scores leave the direction and timing of the waveform untested. Project signal and tilt analysis (lab archive)

The archived tracker experiment measured the shin, pelvis and upper trunk but forced all three to rotate through one angle about the ankle. On the same 33 eyes-closed participants, adding the other two regions to the pelvis reduced horizontal RMS agreement from **0.627 to 0.490 ICC** and raised mean absolute error from **0.03972 to 0.04781 m/s²**. The settings were selected on that cohort. The proposed experiment allows the segments to move differently and uses the recorded sensors to learn their relationship. Archived tracking method (lab archive) · Matched comparison (lab archive)

Creath and colleagues measured legs and trunk moving together at some frequencies and in opposite directions at others during stance. Foulger and colleagues used back, thigh and shank sensors to estimate whole-body centre-of-mass sway across stance widths. CROMOSim demonstrated that video-derived body trajectories can predict wearable IMU signals. The proposed contribution is to quantify how much *local lumbar bending* visible coordination can predict, and whether training with the extra sensors improves waveform direction and timing in unseen people. [Creath et al., 2005, *A unified view of quiet and perturbed stance*](https://doi.org/10.1016/j.neulet.2004.11.071) · [Foulger et al., 2025, *Estimating whole-body centre of mass sway during quiet standing with inertial measurement units*](https://doi.org/10.1371/journal.pone.0315851) · [Hao et al., 2024, *CROMOSim*](https://experts.mcmaster.ca/scholarly-works/3258270)

## The model

Use a **linear Gaussian state-space model** for small departures from quiet upright standing. The body axes are X forward, Y left and Z up. Forward lean and forward pitch rotation about Y are positive. With fixed geometry and fitted coefficients, the state equation and both lumbar outputs are weighted sums of state values. The full matrices appear in the [equation image](../../figures/postural_sway_state_space_equations.png).

| Quantity | Definition |
| --- | --- |
| Shin tilt and thigh tilt | Absolute forward lean of each segment relative to its quiet reference, in radians. The visible shin identifies which leg is modeled. |
| Mean trunk tilt, **m** | The length-weighted mean of lower- and upper-trunk tilt. The forward displacement of the upper trunk relative to the pelvis measures this quantity. |
| Unexplained bend, **e** | The part of lower-minus-upper trunk tilt left over after accounting for the two visible angle differences below. It has zero mean and varies smoothly over time. |

**State equation.** Each of these four quantities has an angle `q`, angular velocity `v` and angular acceleration `a`, giving 12 state values at each time. Each coordinate follows the same three equations with a positive inverse time scale `λ`.

~~~text
rate of change of q = v
rate of change of v = a
rate of change of a = −λ³ q − 3λ² v − 3λ a + random input
~~~

The random input is Gaussian white noise. This Matérn 5/2 smoothness model estimates angles and their derivatives together, avoiding second differences of noisy pixels. Its time scale describes how quickly a coordinate changes near quiet stance. [Hartikainen and Särkkä, 2010, *Kalman filtering and smoothing solutions to temporal Gaussian process regression models*](https://users.aalto.fi/~ssarkka/pub/gp-ts-kfrts.pdf)

**What the camera measures.** With the foot planted, shin-patch displacement is its height above the ankle times shin tilt. Pelvis displacement adds the contributions of shin and thigh tilt, each multiplied by its segment length. Upper-trunk displacement adds trunk length times **m** to pelvis displacement. These are signed AP displacements in metres. This geometry lets the three tracks distinguish leg motion from overall trunk lean.

**What the sensor array teaches.** Let **d** be lower-trunk tilt minus upper-trunk tilt. Two coefficients, βh and βk, describe how visible trunk–thigh and thigh–shin motion predicts this bend. Fit one pair of coefficients across training participants and eye conditions.

~~~text
d = βh × (mean trunk tilt − thigh tilt) + βk × (thigh tilt − shin tilt) + e
lumbar tilt = m + (1 − w) × d
~~~

`w` is the lower segment’s fraction of total trunk length. During training, the difference between lumbar and sternum pitch rates measures how fast **d** changes. The thigh and shin gyroscopes measure the two leg rates. Fit each original channel once. The camera equation contains no **e** term. Model **e** as independent of the three visible coordinates. Its best estimate from video is then zero, and its fitted variability contributes to the prediction interval. Using extra measurements during training follows the principle of learning with privileged information. [Vapnik and Vashist, 2009](https://doi.org/10.1016/j.neunet.2009.06.042)

**Output equation.** Let `h` be the sensor height above the hip. The two predicted channels follow from lumbar position and tilt. The recorded channels also contain sensor noise.

~~~text
lumbar forward position = pelvis forward position + h × lumbar tilt
lumbar AP specific force = lumbar forward acceleration − 9.81 × lumbar tilt
lumbar pitch rate = rate of change of lumbar tilt
~~~

Lumbar forward acceleration is the second time derivative of the first line. Angles are in radians. The gravity term matters because the project scores accelerometer readings in a fixed quiet-reference frame. For a new person, the model takes the camera-estimated state and applies these equations to produce the two lumbar traces alongside the existing GVHMR–WIMUSim output. Project simulator and sensor placements (lab archive) · [Oishi et al., 2025, *WIMUSim*](https://doi.org/10.3389/fcomp.2025.1514933)

## Experimental plan

1. **Build the paired standing dataset.** Use the five development participants (ten sway clips) to check axes, timing and whether lumbar–sternum pitch-rate differences exceed noise in the quiet reference. The main catalog contains 34 eyes-open and 32 eyes-closed paired clips. Join each clip to its recorded native HDF5 file, timestamps, validity flags and corrected channels. The target is lumbar **6360**. The auxiliary pitch gyros are sternum **7490** and the visible leg’s thigh/shin pair, **6306/7450** on the left or **6307/7464** on the right. Use the same leg across views of each clip. Cohort protocol (lab archive) · Standing coverage (lab archive) · Paired file catalog (lab archive) · IMU axes and units (lab archive)

2. **Fix the camera measurements before fitting.** Use the archived Lucas–Kanade shin, pelvis and upper-trunk tracks at their decoded frame times (about 30 Hz). Convert pixels to signed AP motion using the shoulder and heel-to-toe directions. Set segment lengths from the neutral GVHMR skeleton, split the hip-to-shoulder trunk at `SPINE2`, and take lumbar height from the nominal placement at `SPINE1`. Check stationary background points for camera motion. Mask occlusions, foot movement and views where forward and sideways motion project in nearly the same direction. Room calibration is unavailable, so compare estimates across views and repeat scoring at the bounds of the archived clock uncertainty. Verify signs using known motions. A static forward tilt gives negative AP force. Forward acceleration with an upright trunk gives positive AP force. Camera inventory (lab archive) · Existing anatomical projection (lab archive)

3. **Fit on people, predict from video.** For each training set, maximize the joint likelihood of the observed tracks and permitted IMU channels using a Kalman filter. Estimate the two bend coefficients, pooled time scales and noise levels. Use the transition for each actual time gap and skip missing observations. On a held-out participant, smooth the video tracks using earlier and later frames, then predict the two lumbar channels on the recorded time grid (about 128 Hz). Values between video frames are interpolated estimates. Withhold all of that person’s IMUs until scoring. Keep the original clock offsets and anatomical signs fixed.

4. **Run matched comparisons.** Freeze the analysis after the five-person feasibility check. In the main group, hold out one participant at a time, including both eye conditions and all camera views. Fit on the remaining main-group participants. Use identical tracks, training intervals and held-out scoring intervals for the three proposed model variants. Prior tracking experiments explored this cohort, so these estimates provide retrospective internal validation. Confirmation requires participants whose results have not informed the design. Archived selection history (lab archive)

| Comparison | Question it answers |
| --- | --- |
| A. Train with the lumbar channels and fix `d = 0`. The legs can move separately. | How well does the camera predict the lumbar IMU when the lower and upper trunk must move together? |
| B. Learn bend using only lumbar AP acceleration and pitch rate | Can video–lumbar pairs teach a useful correction? |
| C. Use the same model as B and add sternum, thigh and shin pitch rates during training | Does the extra supervision improve video-only prediction? **C versus B is the primary comparison.** |
| Frozen GVHMR → WIMUSim | Does the proposed method improve the waveform the current pipeline supplies? |

## How to decide whether it worked

**Primary outcome.** On each eyes-closed clip, compare predicted and recorded lumbar AP acceleration. Use the same clock-aligned, video-defined standing interval, valid reference samples, 3.5 Hz low-pass and window centering for every method. Signed, zero-lag Pearson correlation measures whether the forward and backward changes occur at the right times. Root-mean-square error (RMSE) measures error in m/s².

**Decision rule.** Evidence for the array requires **C to raise correlation and lower RMSE versus B** on the same participants. Resample participants as pairs and require both 95% bootstrap intervals for the differences to lie on the improving side of zero. Report coverage out of 32 and flag flat predictions or missing outputs. Apply the same rule against the frozen pipeline to judge practical improvement.

**Secondary checks**

- **Did the model learn bending?** After freezing each participant’s video-only predictions, compare the predicted bend rate with their measured lumbar minus sternum pitch rate. Report the fraction of squared error removed relative to predicting zero bend rate. A negative fraction means the visible motion was a worse predictor than zero. Refit C with each of the two angle differences omitted in turn to see which one contributed. If the predictors move almost identically, report their joint value and the uncertainty in the individual coefficients.
- **Does the gain hold for other outcomes?** Repeat the waveform test for lumbar pitch rate and for eyes-open standing. Using the frozen AP feature definitions, report mean absolute error and ICC(A,1) for acceleration RMS and AP sway power. Power requires at least 10 seconds. Report how many participants supply each measure. Frozen sway feature definitions (lab archive) · [Mancini et al., 2012, *ISway*](https://doi.org/10.1186/1743-0003-9-59)
- **Can the scores detect wrong timing and hidden motion?** Randomize the phases of each predicted trace. This control preserves its power spectrum while destroying the original timing. Check that signed correlation drops, and measure how often the actual IMU readings fall inside the model’s 95% prediction intervals.

**Interpretation.** B versus A tests whether allowing relative trunk bend helps. C versus B tests what the extra sensors contribute. If C improves the lumbar signal but fails the bend-rate check, attribute the gain to the array and leave its mechanism open. If the array gives no held-out gain, report the unexplained bending and sensitivity to camera scale, timing and missing views. A gain in sway power alone supports a claim about magnitude. Reconstructing when a person swayed forward or backward requires signed waveform agreement.

## Equation sheet

![State equation, camera observations, relative trunk bend and lumbar IMU output for forward–backward quiet standing](../../figures/postural_sway_state_space_equations.png)
