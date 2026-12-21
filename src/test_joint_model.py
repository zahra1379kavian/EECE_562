"""Checks of the joint state-space model against brute-force Gaussian algebra and the PLAN.md sign rules."""

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.stats import multivariate_normal
import torch

import joint_model as jm

GEOMETRY = np.array([.40, .38, .20, .30, .21, .65])


def example(seed=3, length=25, clips=2):
    rng = np.random.default_rng(seed)
    theta = jm.START.copy()
    theta[16:18] = [-.8, .4]
    theta[8:16] = np.log([.002, .002, .002, .05, .004, .006, .004, .004])
    data = []
    for _ in range(clips):
        Y = rng.normal(scale=.004, size=(length, 8))
        Y[:, 3] *= 10
        Y[rng.random(Y.shape) < .25] = np.nan
        scale2 = np.where(np.arange(8) < 3, rng.uniform(.5, 2., size=(length, 8)), 1.)
        data.append(dict(Y=Y, scale2=scale2, geometry=GEOMETRY + rng.normal(scale=.01, size=6)))
    return theta, data


def dense(theta, clip, variant, rate=30.):
    """Joint Gaussian of all states and observations of one clip, built without recursion."""
    spec = jm.VARIANTS[variant]
    p = jm.unpack(torch.tensor(theta))
    A, _, P0 = [m.numpy() for m in jm.prior(p, 1 / rate)]
    H = jm.observation_matrix(p['beta'], clip['geometry'][None], spec['bend'])[0].numpy()
    n = len(clip['Y'])
    states = np.zeros((n * 12, n * 12))
    power = [np.eye(12)]
    for _ in range(n):
        power.append(A @ power[-1])
    for t in range(n):
        for s in range(n):
            states[t * 12:(t + 1) * 12, s * 12:(s + 1) * 12] = power[t - s] @ P0 if t >= s else P0 @ power[s - t].T
    rows, values, noise = [], [], p['noise'].numpy() ** 2
    for t in range(n):
        for k in spec['channels']:
            if np.isfinite(clip['Y'][t, k]):
                row = np.zeros(n * 12)
                row[t * 12:(t + 1) * 12] = H[k]
                rows.append((row, noise[k] * clip['scale2'][t, k]))
                values.append(clip['Y'][t, k])
    O = np.array([r for r, _ in rows])
    R = np.diag([v for _, v in rows])
    return states, O, R, np.array(values)


def test_matern_stationary_covariance():
    for rate, sd in [(2., .01), (6., .004)]:
        transition, process, stationary = [m.numpy() for m in jm.matern(torch.tensor(rate), torch.tensor(sd), 1 / 30)]
        F = np.array([[0, 1, 0], [0, 0, 1], [-rate ** 3, -3 * rate ** 2, -3 * rate]])
        q = 16 / 3 * sd ** 2 * rate ** 5
        np.testing.assert_allclose(stationary, solve_continuous_lyapunov(F, -np.diag([0, 0, q])), rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(transition, expm(F / 30), rtol=1e-10)
        np.testing.assert_allclose(process, stationary - transition @ stationary @ transition.T, rtol=1e-10, atol=1e-18)


def test_kalman_likelihood_matches_dense_gaussian():
    theta, clips = example()
    for variant in ['A', 'B', 'C']:
        data = jm.batch(clips)
        recursive = float(jm.log_likelihood(torch.tensor(theta), data, variant))
        direct = 0.
        for clip in clips:
            states, O, R, y = dense(theta, clip, variant)
            direct += multivariate_normal(np.zeros(len(y)), O @ states @ O.T + R).logpdf(y)
        np.testing.assert_allclose(recursive, direct, rtol=1e-8)


def test_smoother_matches_dense_posterior():
    theta, clips = example(seed=5, length=20, clips=1)
    clip = clips[0]
    for variant, channels in [('C', jm.CAMERA), ('B', jm.ALL)]:
        mean, covariance = jm.smooth(theta, clip, variant, channels)
        used = dict(clip, Y=np.where(np.isin(np.arange(8), [c for c in channels if c in jm.VARIANTS[variant]['channels']]), clip['Y'], np.nan))
        states, O, R, y = dense(theta, used, variant)
        gain = states @ O.T @ np.linalg.inv(O @ states @ O.T + R)
        np.testing.assert_allclose(mean.ravel(), gain @ y, rtol=1e-6, atol=1e-12)
        posterior = states - gain @ O @ states
        np.testing.assert_allclose(covariance.ravel(), np.concatenate([posterior[t * 12:(t + 1) * 12, t * 12:(t + 1) * 12].ravel() for t in range(len(clip['Y']))]), rtol=1e-6, atol=1e-14)


def test_bend_is_invisible_to_camera():
    H = jm.observation_matrix(torch.tensor([-.8, .4]), GEOMETRY[None], True)[0].numpy()
    bend = [jm.index(3, k) for k in range(3)]
    assert np.all(H[list(jm.CAMERA)][:, bend] == 0)
    assert np.any(H[3:6][:, bend] != 0)


def test_sign_rules_from_plan():
    for beta in [(0., 0.), (-.8, .4)]:
        H = jm.observation_matrix(torch.tensor(beta), GEOMETRY[None], True)[0].numpy()
        tilt = np.zeros(12)
        tilt[[jm.index(c, 0) for c in range(3)]] = .01  # static forward lean of the whole body, no bend
        np.testing.assert_allclose(H[3] @ tilt, -jm.GRAVITY * .01)
    H = jm.observation_matrix(torch.tensor([0., 0.]), GEOMETRY[None], True)[0].numpy()
    push = np.zeros(12)
    push[jm.index(0, 2)] = .05  # upright body, shin rotating forward with increasing speed: hip accelerates forward
    assert H[3] @ push > 0
    np.testing.assert_allclose(H[3] @ push, GEOMETRY[0] * .05)


def test_lumbar_and_sternum_rates_define_bend():
    beta = torch.tensor([-.8, .4])
    lumbar, upper, d = jm.bend_rows(beta, torch.tensor([.65]), True)
    np.testing.assert_allclose((lumbar - upper)[0].numpy(), d.numpy())
    np.testing.assert_allclose((.65 * lumbar + .35 * upper)[0].numpy(), [0, 0, 1, 0], atol=1e-12)


def test_fit_recovers_bend_coefficients_on_simulated_data():
    rng = np.random.default_rng(11)
    theta = jm.START.copy()
    theta[16:18] = [-.7, .3]
    theta[4:8] = np.log([.006, .006, .006, .003])
    theta[8:16] = np.log([.3, .3, .3, .02, .002, .003, .002, .002])
    clips = []
    p = jm.unpack(torch.tensor(theta))
    A, Q, P0 = [m.numpy() for m in jm.prior(p, 1 / 30)]
    for _ in range(6):
        geometry = GEOMETRY + rng.normal(scale=.01, size=6)
        H = jm.observation_matrix(p['beta'], geometry[None], True)[0].numpy()
        x = rng.multivariate_normal(np.zeros(12), P0)
        Y, scale2 = [], np.where(np.arange(8) < 3, (.002 / .3) ** 2, 1.) * np.ones((300, 8))
        for t in range(300):
            if t:
                x = A @ x + rng.multivariate_normal(np.zeros(12), Q)
            Y.append(H @ x + rng.normal(size=8) * np.exp(theta[8:16]) * np.sqrt(scale2[t]))
        clips.append(dict(Y=np.array(Y), scale2=scale2, geometry=geometry))
    estimate, info = jm.fit(jm.batch(clips), 'C', max_iter=150)
    assert abs(estimate[16] + .7) < .2 and abs(estimate[17] - .3) < .2, (estimate[16:18], info)


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('passed', name)
