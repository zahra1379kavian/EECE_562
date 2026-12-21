# Bend predictability test · Can clean leg angles predict trunk bend?

**Question.** Variant C needs the camera to predict how the lower trunk bends relative to the upper trunk. Before trusting any camera version, this test gives the idea its best chance. It uses the **IMU-measured** thigh and shin motion, which has no camera noise, plus the camera's mean trunk tilt. The target is the measured bend: lumbar minus sternum pitch rate, and its integral.

**Rule, fixed before the run.** Bend counts as predictable if the best model's held-out R² on eyes-closed clips is at least **0.10** and the lower end of its 95% participant-bootstrap interval is above 0. Every model is fitted on the other participants of the main group and scored on the held-out participant.

## Result: bend is not predictable

Eyes closed, 31 clips from 31 participants. R² is the share of bend variance explained; 0 means no better than predicting zero bend.

| Model | Predictors | Held-out R² (95% CI) | Within one clip R² (median) |
| --- | --- | ---: | ---: |
| PLAN.md bend equation, rates | ṁ − θ̇t, θ̇t − θ̇s | 0.015 (−0.090 to 0.089) | 0.12 |
| PLAN.md bend equation, angles | m − θt, θt − θs | 0.007 (−0.138 to 0.080) | 0.18 |
| Clean legs only | θ̇s, θ̇t | −0.055 (−0.147 to 0.004) | 0.04 |
| Clean legs only, ±0.5 s lags | 22 | −0.037 (−0.097 to 0.016) | 0.23 |
| Camera trunk tilt only, ±0.5 s lags | 11 | **0.054** (−0.071 to 0.131) | 0.34 |
| Legs + camera trunk, ±0.5 s lags | 33 | −0.012 (−0.122 to 0.090) | 0.50 |
| Legs + camera trunk angles, ±0.5 s lags | 33 | 0.015 (−0.186 to 0.115) | 0.57 |

The best model explains 5% of the bend in new people, and its interval includes zero. Eyes open gives the same answer, with a best of 0.077 (−0.025 to 0.157). Clean leg motion alone explains nothing.

**Why it fails.** Inside a single clip the bend equation explains 12–18%, so each person has some relationship. It does not carry over because the coefficients differ between people. The per-person knee coefficient is positive in 44% of people and negative in 56%. The hip coefficient is negative in 71%, but its middle half spans −0.55 to +0.01. A single pooled coefficient pair cannot fit everyone. The lagged within-clip values (0.23–0.57) are in-sample fits with many predictors, so read them only as an optimistic ceiling.

**What it means.** Even perfect leg measurements do not tell us how a new person's trunk bends. A camera, which measures the legs less well, cannot do better. The extra-sensor idea (variant C) should stop.

## Files

| File | Contents |
| --- | --- |
| [`bend_predictability_test.py`](../../src/bend_predictability_test.py) | The test, with the rule in its docstring |
| `bend_test_results/summary.csv` | Pooled held-out R², intervals and within-clip R², by condition and model |
| `bend_test_results/per_clip.csv` | Per-clip scores and each person's own coefficients |
| `bend_test_results/verdict.json` | Rule, best model, verdict |

Run after `run_joint_model.py prepare` (it reads `joint_results/prepared.pkl`):

```bash
OMP_NUM_THREADS=1 python bend_predictability_test.py
```
