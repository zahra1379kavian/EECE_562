"""Shared sensor order and kinematics used by both 15-site estimators."""
import numpy as np

FS = 30.
SITES = ['6360','7490','7507','6306','6307','7450','7464','7469','7452','7457','7461','7468','7467','7449','7445']
NEIGHBORS = {'6360':'7490','7490':'6360','7507':'7490','6306':'7450','6307':'7464','7450':'7469','7464':'7452','7469':'7450','7452':'7464','7457':'7468','7461':'7467','7468':'7449','7467':'7445','7449':'7468','7445':'7467'}


def interp(target, times, values):
    shape = values.shape
    cols = values.reshape(len(values), -1).T
    return np.column_stack([np.interp(target, times, x) for x in cols]).reshape(len(target), *shape[1:])


def kinematics_values(rot, acceleration, dt):
    rates = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt[:, None]
    gyro = np.vstack([rates[0], .5 * (rates[:-1] + rates[1:]), rates[-1]])
    euler = rot.as_euler('ZYX', degrees=True)
    yaw, pitch, roll = euler.T
    tilt = np.degrees(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1, 1)))
    angles = np.column_stack([pitch, -roll, np.degrees(np.unwrap(np.radians(yaw - yaw[0]))), tilt])
    return dict(Accelerometer=acceleration, Gyroscope=gyro, Angles=angles, Orientation=rot.as_quat()[:, [3, 0, 1, 2]])
