"""Video-only predictions and exact time covariance for band-limited 95% intervals."""

import numpy as np
from scipy.fft import dct, dctn, idct
from scipy.signal import butter, sosfiltfilt
import torch

from fit import FS, jm, matrices

G = jm.GRAVITY

BANDS = ('0.1–3.5', '0.1–1', '1–3.5', '<0.1', 'full')
CHANNELS = ('acc', 'pitch')
Z95 = 1.959963984540054


def band_bins(n):
    freq = np.arange(n) * FS / (2 * n)
    start, split = np.searchsorted(freq, [.1, 1.])
    end = np.searchsorted(freq, 3.5, side='right')
    return [slice(start, end), slice(start, split), slice(split, end), slice(1, start), slice(1, end)]


def bands(x):
    """Disjoint cosine bins on the same finite window for every signal. Remove DC."""
    spectral = dct(x, axis=0, norm='ortho')
    out = []
    for use in band_bins(len(x)):
        selected = np.zeros_like(spectral)
        selected[use] = spectral[use]
        out.append(idct(selected, axis=0, norm='ortho'))
    return np.stack(out, axis=1)


def tilted_imu(lean, translation=0.):
    return np.column_stack((translation - G * lean, np.gradient(lean, 1 / FS, edge_order=2)))


def baselines(clip):
    pelvis = clip['video'][:, :, 1]
    weights = np.isfinite(pelvis) / clip['pixel'] ** 2
    position = np.nansum(pelvis * weights, axis=1) / weights.sum(1)
    lean = position / sum(clip['geometry'][:2])
    low = sosfiltfilt(butter(4, 1., fs=FS, output='sos'), lean)
    return dict(actual=bands(clip['actual']), frozen=bands(clip['frozen']), tilt=bands(tilted_imu(lean)), butter=bands(tilted_imu(low)))


def kalman(y, a, q, p, h, v):
    """Return filtered and smoothed means, marginal covariances and error transitions."""
    n, d = len(y), len(a)
    means = np.zeros((n, d))
    cov = np.zeros((n, d, d))
    gains = np.zeros_like(cov)
    prior = np.zeros_like(cov)
    x = np.zeros(d)
    for t, obs in enumerate(y):
        if t:
            x, p = a @ x, a @ p @ a.T + q
        prior[t] = p
        valid = np.isfinite(obs)
        ht = h[valid]
        hp = ht @ p
        k = np.linalg.solve(hp @ ht.T + np.diag(v[valid]), hp).T
        x = x + k @ (obs[valid] - ht @ x)
        p = p - k @ hp
        p = (p + p.T) / 2
        means[t], cov[t] = x, p
        gains[t] = (np.eye(d) - k @ ht) @ a
    filtered = means.copy(), cov.copy(), gains.copy()
    for t in range(n - 2, -1, -1):
        j = np.linalg.solve(prior[t + 1], a @ cov[t]).T
        means[t] += j @ (means[t + 1] - a @ means[t])
        cov[t] += j @ (cov[t + 1] - prior[t + 1]) @ j.T
        gains[t] = j
    return filtered, (means, cov, gains)


def error_covariance(cov, gains, row, variance, forward):
    """Propagate Cov(error_t, error_s) in the filter's forward or the RTS backward direction."""
    if not forward:
        cov, gains = cov[::-1], gains[::-1]
    n, d = cov.shape[:2]
    cross = np.zeros((d, n))
    result = np.empty((n, n))
    for t in range(n):
        cross[:, :t] = gains[t] @ cross[:, :t]
        cross[:, t] = cov[t] @ row
        result[t, :t + 1] = row @ cross[:, :t + 1]
        result[:t, t] = result[t, :t]
    result.flat[::n + 1] += variance
    return result if forward else result[::-1, ::-1]


def band_sd(covariance, basis):
    """Diagonal of B (B' C B) B' for each band basis B, including cross-time covariances."""
    spectral = dctn(covariance, norm='ortho')
    columns = []
    for use in band_bins(len(covariance)):
        b = basis[:, use]
        columns.append(np.sum((b @ spectral[use, use]) * b, axis=1))
    return np.sqrt(np.maximum(np.column_stack(columns), 0.))


def predict(video, pixel, geometry, fits):
    n = len(video)
    stop = band_bins(n)[-1].stop
    basis = idct(np.eye(n, stop), axis=0, norm='ortho')
    signals = video.reshape(n, -1)
    for variant in ['white', 'correlated', 'scale', 'personal']:
        base = fits['scale' if variant == 'personal' else variant]
        personal = torch.tensor(fits['personal']['theta']) if variant == 'personal' else None
        args = torch.tensor(base['theta']), torch.tensor(geometry[None]), torch.tensor(pixel[None])
        tensors = matrices(*args, fits['noise'], variant != 'white', personal)
        a, q, p, h, v = [x.numpy() for x in tensors]
        h, v = h[0], v[0]
        filtered, smoothed = kalman(signals, a, q, p, h[:-2], v[:-2])
        cases = [(variant, smoothed)]
        if variant == 'personal':
            cases.append(('forward', filtered))
        for label, (mean, cov, gains) in cases:
            output = bands(mean @ h[-2:].T)
            width = np.empty_like(output)
            for i in range(2):
                errors = error_covariance(cov, gains, h[i - 2], v[i - 2], label == 'forward')
                width[:, :, i] = Z95 * band_sd(errors, basis)
            yield label, output, width
