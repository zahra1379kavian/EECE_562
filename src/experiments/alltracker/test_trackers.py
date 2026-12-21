"""Verify matched inputs, the motion equations and 10-to-30 Hz uncertainty propagation."""

import numpy as np
import pandas as pd
import torch

from inputs import FS, OUTPUT, ORIGINAL, STRIDE
from score import grid_fits
from train import TRAIN_HZ, load
import fit
import predict
import test_course


def test_matched_inputs():
    pairs = list(zip(load('alltracker'), load('lk'), strict=True))
    assert len(pairs) == 63
    for a, b in pairs:
        assert a['clip_id'] == b['clip_id']
        for key in ('time', 'pixel', 'geometry', 'actual', 'frozen'):
            np.testing.assert_array_equal(a[key], b[key])
        with np.load(ORIGINAL / 'inputs' / (a['clip_id'] + '.npz')) as original:
            for key in ('time', 'actual', 'frozen'):
                np.testing.assert_array_equal(a[key], original[key])
            np.testing.assert_allclose(a['pixel'], original['pixel'], rtol=1e-10)
        np.testing.assert_array_equal(np.isfinite(a['video']), np.isfinite(b['video']))
        assert np.isfinite(a['video']).any(1)[:, 1].all()
        assert not np.allclose(a['video'], b['video'], equal_nan=True)


def test_timebase():
    clip = load('alltracker')[0]
    y = clip['video'].reshape(len(clip['video']), -1).copy()
    y[np.arange(len(y)) % STRIDE != 0] = np.nan
    noise = dict(variance=[.04, .1, .2], fraction=[.7, .9, .8], rho=[.9, .94, .96])
    theta = torch.tensor(fit.START)
    geometry, pixel = torch.tensor(clip['geometry'][None]), torch.tensor(clip['pixel'][None])
    for correlated in [False, True]:
        estimates = []
        for hz, data in [(TRAIN_HZ, noise), (FS, grid_fits(dict(noise=noise))['noise'])]:
            fit.FS = hz
            a, q, p, h, v = [x.numpy() for x in fit.matrices(theta, geometry, pixel, data, correlated)]
            observations = y[::STRIDE] if hz == TRAIN_HZ else y
            estimates.append(predict.kalman(observations, a, q, p, h[0, :-2], v[0, :-2]))
        for native, expanded in zip(*estimates):
            for first, second in zip(native[:2], expanded[:2]):
                np.testing.assert_allclose(first, second[::STRIDE], rtol=1e-7, atol=1e-10)
            for sensor in (-2, -1):
                row, variance = h[0, sensor], v[0, sensor]
                forward = native is estimates[0][0]
                low = predict.error_covariance(native[1], native[2], row, variance, forward)
                high = predict.error_covariance(expanded[1], expanded[2], row, variance, forward)
                np.testing.assert_allclose(low, high[::STRIDE, ::STRIDE], rtol=1e-7, atol=1e-10)


if __name__ == '__main__':
    test_matched_inputs()
    test_timebase()
    test_course.test_bands()
    test_course.test_gaussian()
    pd.DataFrame(test_course.known_motion()).to_csv(OUTPUT['alltracker'] / 'known_motion.csv', index=False)
    print('Passed paired input, timebase, covariance, band, likelihood and sign checks.')
