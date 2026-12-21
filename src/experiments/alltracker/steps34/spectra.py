"""Step 4. Project prior and posterior covariance and held-out signals through the same spectral windows."""

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd
from scipy.fft import dctn, dst, idct
from scipy.linalg import toeplitz
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import hann

from models import FS, G, RESULTS, SOURCE, estimate, fold_for, matrices, old, pilot, predict
from evaluate import score
from train import load

METHODS = ('personal', 'personal_bend', 'correlated')
LENGTH = int(10 * FS)
HZ = np.arange(1, 36) / 10
BANDS = [('0.2–0.5', 2, 5), ('0.5–1', 5, 10), ('1–2', 10, 20), ('2–3.5', 20, 36)]
WINDOW = hann(LENGTH, sym=False)
FOURIER = np.exp(-2j * np.pi * HZ[:, None] * np.arange(LENGTH) / FS) * WINDOW
FOURIER *= np.sqrt(2 / (LENGTH * (WINDOW @ WINDOW)))


def spectral_basis(n):
    # Equally spaced ten-second windows including both edges, at least 50% overlap.
    count = 1 + int(np.ceil((n - LENGTH) / (LENGTH / 2)))
    starts = np.rint(np.linspace(0, n - LENGTH, count)).astype(int)
    use = predict.band_bins(n)[0]
    basis = idct(np.eye(n, use.stop), axis=0, norm='ortho')
    transform = np.stack([FOURIER @ basis[t:t + LENGTH, use] for t in starts])
    return use, basis, transform


def spectral_power(covariance, use, transform):
    spec = dctn(covariance, norm='ortho')[use, use]
    values = (transform @ spec * transform.conj()).real.sum(2).mean(0)
    assert values.min() > -1e-12
    return values


def stationary(n, a, p, row, noise):
    state = p @ row
    lags = np.empty(n)
    for index in range(n):
        lags[index] = row @ state
        state = a @ state
    lags[0] += noise
    return toeplitz(lags)


def measured_bend(clip, catalog):
    real, _ = pilot.load_pair(catalog)
    t, fs = real['video_t'], real['fs']
    gyro = []
    for site in [pilot.LUMBAR, pilot.CHEST]:
        sensor = real['sensors'][site]
        raw = sensor['values']['Gyroscope'][:, 1]
        valid = real['valid'] & sensor['valid'] & np.isfinite(raw)
        sl = pilot.longest(valid)
        times = t[sl]
        if times[0] > clip['time'][0] + 1e-7 or times[-1] < clip['time'][-1] - 1e-7:
            return None
        filtered = sosfiltfilt(butter(8, 10., fs=fs, output='sos'), raw[sl])
        gyro.append(np.interp(clip['time'], times, filtered))
    # Reuse the exact lumbar samples from Step 2, which share the frozen output's validity mask.
    return clip['actual'][:, 1] - (gyro[1] - gyro[1].mean())


def bend_output(rate, shape):
    # For a sine coefficient u of bend rate, the angle coefficient is -u/w and acceleration is w*u.
    n = len(rate)
    use = predict.band_bins(n)[0]
    w = np.pi * FS * np.arange(1, n) / n
    coeff = dst(rate - rate.mean(), type=2, norm='ortho')[:-1]
    acc = np.zeros(n)
    acc[1:] = (shape[4] * w + G / w) * coeff
    out = np.zeros(n)
    out[use] = acc[use]
    return (1 - shape[5]) * np.column_stack([idct(out, norm='ortho'), predict.bands(rate)[:, 0]])


def spectra(task):
    clip, catalog = task
    fold = fold_for(clip['subject'])
    n = len(clip['time'])
    use, basis, transform = spectral_basis(n)
    operator = transform @ basis[:, use].T
    shape = clip['geometry']
    measured = measured_bend(clip, catalog)
    with np.load(SOURCE / 'waveforms' / (clip['clip_id'] + '.npz')) as saved:
        np.testing.assert_array_equal(saved['time'], clip['time'])
        np.testing.assert_allclose(saved['actual'][:, 0], predict.bands(clip['actual'])[:, 0], atol=1e-10)
        actual = saved['actual']
        signals = {key: saved[key] for key in ['personal', 'correlated']}
    rows, intervals = [], []
    for method in METHODS:
        params = matrices(clip, fold, method)
        a, q, p, h, v = params
        mean, cov, gains = estimate(clip, params)
        output = mean @ h[-2:].T
        original = 'personal' if method == 'personal_bend' else method
        prediction = predict.bands(output)
        np.testing.assert_allclose(prediction, signals[original], atol=1e-9)
        half = np.empty_like(prediction)
        if measured is not None:
            hip, knee = fold['scale' if original == 'personal' else original]['theta'][10:12]
            visible = hip * (mean[:, 7] - mean[:, 4]) + knee * (mean[:, 4] - mean[:, 1])
            residual = bend_output(measured - visible, shape)
            raw = bend_output(measured, shape)
        for k, channel in enumerate(predict.CHANNELS):
            row, variance = h[k - 2], v[k - 2]
            prior = stationary(n, a, p, row, variance)
            post = predict.error_covariance(cov, gains, row, variance, False)
            half[:, :, k] = predict.Z95 * predict.band_sd(post, basis)
            hidden = stationary(n, a[9:12, 9:12], p[9:12, 9:12], row[9:12], 0.)
            total, remaining, bend = [spectral_power(c, use, transform) for c in (prior, post, hidden)]
            assert (total >= remaining - 1e-10).all() and (remaining >= bend - 1e-10).all()
            x = operator @ output[:, k]
            y = operator @ clip['actual'][:, k]
            cross = (x * y.conj()).mean(0)
            power = lambda z: (abs(z) ** 2).mean(0)
            meta = dict(subject=clip['subject'], condition=clip['condition'], channel=channel, method=method, windows=len(transform))
            values = dict(hz=HZ, prior=total, posterior=remaining, hidden_floor=bend, pred=power(x), imu=power(y), error=power(y - x), real=cross.real, imag=cross.imag)
            if measured is not None:
                for label, signal in [('bend', residual), ('raw_bend', raw)]:
                    z = operator @ signal[:, k]
                    values[label + '_power'] = power(z)
                    values[label + '_error'] = power(y - x - z)
            rows.append(pd.DataFrame(meta | values))
        intervals.extend(score(clip | dict(base=dict(actual=actual)), method, prediction, half))
    return pd.concat(rows, ignore_index=True), intervals


def main():
    catalog = {j[0]['clip_id']: j[0] for j in old.jobs()}
    tasks = [(clip, catalog[clip['clip_id']]) for clip in load('alltracker')]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 10))) as pool:
        pieces = list(pool.map(spectra, tasks))
    data = pd.concat([d for d, _ in pieces], ignore_index=True)
    assert len(data) == 63 * len(METHODS) * 2 * len(HZ)
    data.to_csv(RESULTS / 'spectra.csv', index=False)
    intervals = pd.DataFrame([row for _, scores in pieces for row in scores])
    intervals.to_csv(RESULTS / 'participant_intervals.csv', index=False)
    metrics = ['coverage', 'width', 'interval_score']
    summary = intervals.groupby(['condition', 'channel', 'band', 'method'])[metrics].mean()
    summary.to_csv(RESULTS / 'intervals.csv')
    print(data.query("method=='personal' and channel=='acc' and hz==1").groupby('condition')[['prior', 'bend_power']].count())


if __name__ == '__main__':
    main()
