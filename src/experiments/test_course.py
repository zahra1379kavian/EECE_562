"""Motion signs, likelihood gradients, and prediction uncertainty against dense Gaussian algebra."""

import numpy as np
import pandas as pd
from scipy.fft import idct
from scipy.stats import multivariate_normal
import torch

from fit import FS, RESULTS, START, jm, matrices
from likelihood import likelihood
from predict import G, band_bins, band_sd, bands, error_covariance, kalman, tilted_imu


def known_motion():
    geometry = np.array([.4, .38, .2, .31, .2, .65])
    h = jm.observation_matrix(torch.tensor([-.8, .4]), geometry[None], True)[0].numpy()
    tests = []
    for angle, acceleration in [(.02, 0.), (-.02, 0.), (0., .3), (0., -.3), (.02, .3)]:
        state = np.zeros(12)
        state[[0, 3, 6]] = angle
        state[[2, 5, 8]] = acceleration / (sum(geometry[:2]) + geometry[4])
        expected = acceleration - G * angle
        observed = h @ state
        lean = np.full(5, observed[1] / sum(geometry[:2]))
        tilt = tilted_imu(lean)[2, 0]
        np.testing.assert_allclose([observed[3], tilt, tilted_imu(lean, acceleration)[2, 0]], [expected, -G * angle, expected], atol=1e-12)
        tests.append(dict(tilt_rad=angle, translation_m_s2=acceleration, expected_ap=expected, model_ap=observed[3], tilt_only_ap=tilt))
    t = np.arange(10) / FS
    np.testing.assert_allclose(tilted_imu(.08 * t)[:, 1], .08)
    return tests


def test_signs():
    known_motion()


def test_bands():
    n = 900
    t = (np.arange(n) + .5) / FS
    tones = np.cos(2 * np.pi * t[:, None] * np.array([.05, .1, .5, 1., 3.5, 4.]))
    main, low, high, drift, full = bands(tones.sum(1) + 12.).T
    np.testing.assert_allclose([drift, low, high], [tones[:, 0], tones[:, 1:3].sum(1), tones[:, 3:5].sum(1)], atol=1e-12)
    np.testing.assert_allclose([main, full], [low + high, drift + main], atol=1e-12)


def test_gaussian():
    rng = np.random.default_rng(44)
    noise = dict(variance=[.04, .1, .2], fraction=[.7, .9, .8], rho=[.9, .94, .96])
    geometry = torch.tensor([[.4, .38, .2, .31, .2, .65]])
    pixel = torch.tensor([[.004, .006]])
    theta = torch.tensor(START)
    theta[10:15] = torch.tensor([-.8, .4, .2, .3, -.1])
    n = 18
    for correlated in (False, True):
        a, q, p, h, v = [x.numpy() for x in matrices(theta, geometry, pixel, noise, correlated)]
        h, v = h[0], v[0]
        assert np.all(h[:-2, 9:12] == 0)
        m = len(v) - 2
        y = rng.normal(0., .003, size=(n, m))
        y[6:8, :3] = np.nan
        y[3] = np.nan
        args = [a, q, p, h[:m], v[:m]]
        ll, *grads = likelihood(y, *args)
        # Joint covariance of all timed observations and AP outputs before conditioning.
        powers = [np.linalg.matrix_power(a, t) @ p for t in range(n)]
        blocks = [h @ block @ h.T for block in powers]
        joint = np.block([[blocks[i-j] if i >= j else blocks[j-i].T for j in range(n)] for i in range(n)])
        joint += np.diag(np.tile(v, n))
        ids = np.arange(len(joint)).reshape(n, -1)
        valid = np.isfinite(y)
        cameras, target = ids[:, :m][valid], ids[:, m]
        yy = joint[np.ix_(cameras, cameras)]
        fy = joint[np.ix_(target, cameras)]
        ff = joint[np.ix_(target, target)]
        np.testing.assert_allclose(ll, multivariate_normal.logpdf(y[valid], cov=yy), rtol=1e-9)
        for k, param in enumerate(args):
            delta = rng.normal(size=param.shape) * 1e-8
            if k == 4:
                delta *= .001
            if k in (1, 2):
                delta = .001 * (delta + delta.T)
            def value(sign):
                trial = args.copy()
                trial[k] = param + sign * delta
                return likelihood(y, *trial)[0]
            np.testing.assert_allclose((value(1) - value(-1)) / 2, (delta * grads[k]).sum(), rtol=1e-4, atol=1e-10)
        for forward, (mean, cov, gains) in zip([True, False], kalman(y, *args)):
            weight = np.zeros_like(fy)
            for t in range(n):
                end = valid[:t + 1].sum() if forward else len(yy)
                weight[t, :end] = np.linalg.solve(yy[:end, :end], fy[t, :end])
            np.testing.assert_allclose(mean @ h[m], weight @ y[valid], atol=1e-11)
            expected = ff - weight @ fy.T - fy @ weight.T + weight @ yy @ weight.T
            actual = error_covariance(cov, gains, h[m], v[m], forward)
            np.testing.assert_allclose(actual, expected, atol=1e-11)
            basis = idct(np.eye(n), axis=0, norm='ortho')
            projected = band_sd(actual, basis)
            for j, use in enumerate(band_bins(n)):
                projector = basis[:, use] @ basis[:, use].T
                np.testing.assert_allclose(projected[:, j] ** 2, np.diag(projector @ expected @ projector.T), atol=1e-11)


if __name__ == '__main__':
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(known_motion()).to_csv(RESULTS / 'known_motion.csv', index=False)
    test_bands()
    test_gaussian()
    print('Passed motion signs, band separation, likelihood, derivatives, filter, smoother and filtered uncertainty.')
