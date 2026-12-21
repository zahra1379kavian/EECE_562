# Models and experiments

The [BMIR implementation](experiments/biomechanical/) combines a sagittal standing model with a 15-site kinematic tree. For moving tasks it uses a translating pelvis and rotating links.

| Stage | Where to start |
|---|---|
| Motion prior and observation equations | [joint_model.py](joint_model.py) |
| Participant-held-out fitting | [fit.py](experiments/fit.py) · [likelihood.py](experiments/likelihood.py) |
| Kalman filtering, smoothing and uncertainty | [predict.py](experiments/predict.py) · [uncertainty.py](experiments/biomechanical/uncertainty.py) |
| Tracking and frequency analysis | [AllTracker](experiments/alltracker/) · [Controlled motion and frequency](experiments/alltracker/steps34/) |
| Standing and moving kinematics | [skeleton.py](experiments/biomechanical/skeleton.py) · [motion_model.py](experiments/biomechanical/motion_model.py) · [Shared conventions](experiments/imu_kinematics.py) |
| Independent 3D comparison | [Full-body smoother](experiments/full_body/) |
| Known-motion validation | [Simulations and rendered videos](experiments/analysis/known_motion/) |
| Manuscript tables | [BMIR](experiments/biomechanical/tables.py) · [Known motion](experiments/analysis/known_motion/table_rows.py) |

Run `make check` at the repository root for tests that use synthetic inputs and the committed results. The [full workflow](../docs/reproduction.md) describes the lab inputs, stage order and output locations.
