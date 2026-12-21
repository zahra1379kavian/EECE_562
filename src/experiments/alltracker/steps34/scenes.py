"""Common AP drives and paths for the rendering and tracking environments."""

import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get('FALL_PROJECT', Path.home() / 'fall_project')).expanduser().resolve()
ANALYSIS = PROJECT / 'reconstruct_sensors_by_camera/stupid idea/extension_corrected/method1_fixed/analysis'
WORK = ROOT / 'rendered'
RESULTS = ROOT / 'results'
FPS = 30
SECONDS = 12
TIMES = np.arange(FPS * SECONDS) / FPS
ANGLES = 60.
AMPS = [1, 5, 20]
FREQS = [.25, .5, 1., 1.5, 2.5, 3.25]
CASES = [(WORK / f'ap{a}_f{f:g}', a, f) for a, f in [(0, 0)] + [(a, f) for a in AMPS for f in FREQS]]


def setup():
    os.environ.update(FALL_PROJECT=str(PROJECT), SWAY_WORK=str(WORK))
    sys.path.insert(0, str(ANALYSIS))
    import conditions
    np.testing.assert_array_equal(conditions.TIMES, TIMES)
    conditions.CASES = CASES


def lean(x, h, z):
    return np.arcsin((x + z) / np.hypot(h, z)) - np.arctan2(z, h)


def truth(t, scene):
    w = 2 * np.pi * scene['hz']
    h, z = scene['lever'], scene['lumbar_z']
    x = .001 * scene['mm'] * np.sin(w * t)
    q = lean(x, h, z)
    vertical = h * np.cos(q) - z * np.sin(q)
    dq = .001 * scene['mm'] * w * np.cos(w * t) / vertical
    ddq = (-w ** 2 * x + (x + z) * dq ** 2) / vertical
    ap = h * ddq - z * dq ** 2 - 9.80665 * np.sin(q)
    return x, q, ap, dq
