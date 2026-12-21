"""Reproduce the forward Kalman filter diagnostics in the BMIR appendix.

Run from src/experiments with the original project environment:
    python analysis/kalman_consistency.py
Pass the path to src/experiments as an argument for a different checkout.
The original AllTracker inputs, fits and saved predictions are required.
"""
import os
from pathlib import Path
import sys

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from scipy.fft import idct
from scipy.stats import chi2, kurtosis, shapiro

project = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / 'alltracker' / 'steps34'))
import models as m
import numerical as sim
from train import fingerprint


def filter_trial(video, params, q_scale=1., r_scale=1.):
    """Recover pre-update innovations from the project's forward pass."""
    a, q, p, h, v = params
    q = q_scale * q
    h, r = h[:-2], r_scale * v[:-2]  # camera rows only
    y = video.reshape(len(video), -1).copy()
    y[np.arange(len(y)) % m.STRIDE != 0] = np.nan
    filtered, _ = m.predict.kalman(y, a, q, p, h, r)
    means, cov, _ = filtered
    z = np.full_like(y[::m.STRIDE], np.nan)
    for j, obs in enumerate(y[::m.STRIDE]):
        k = j * m.STRIDE
        valid = np.isfinite(obs)
        if not valid.any():
            continue
        x_prior = a @ means[k - 1] if k else np.zeros(len(a))
        p_prior = a @ cov[k - 1] @ a.T + q if k else p
        rows = h[valid]
        nu = obs[valid] - rows @ x_prior
        s = rows @ p_prior @ rows.T + np.diag(r[valid])
        z[j, valid] = np.linalg.solve(np.linalg.cholesky(s), nu)
    return filtered, z


def channel_stats(z):
    # Keep the original camera clock. Never join lags across gaps or clips.
    n = len(z)
    lags = np.arange(1, 11)
    for channel in z.T:
        if np.isfinite(channel).all():
            x = channel - channel.mean()
            acf = np.array([x[:-lag] @ x[lag:] for lag in lags]) / (x @ x)
            lb = n * (n + 2) * np.sum(acf**2 / (n - lags))
            yield dict(lag1=acf[0], lb=chi2.sf(lb, len(lags)) < .05,
                       sw=shapiro(channel).pvalue < .05, excess=kurtosis(channel, bias=False))


def nis_stats(z):
    dof = np.isfinite(z).sum(axis=1)
    nis = np.nansum(z**2, axis=1)
    use = dof > 0
    low, high = chi2.interval(.95, dof[use])
    return dict(nis=nis.sum() / dof.sum(), df=dof.sum(),
                in95=np.mean((low <= nis[use]) & (nis[use] <= high)))


def ap_prediction(filtered, params):
    """AP prediction and pointwise SD after the 0.1–3.5 Hz projection."""
    means, cov, gains = filtered
    h, v = params[-2:]
    n = len(means)
    basis = idct(np.eye(n, m.predict.band_bins(n)[0].stop), axis=0, norm='ortho')
    error = m.predict.error_covariance(cov, gains, h[-2], v[-2], forward=True)
    return m.predict.bands(means @ h[-2])[:, 0], m.predict.band_sd(error, basis)[:, 0]


def model_trials():
    fold = m.fold_for()
    fold['personal'] = dict(theta=fold['prior']['mean'])
    params = m.matrices(sim.BASE, fold)
    a, q, p, h, v = params
    with np.load(m.RESULTS / 'model_draws.npz') as archive:
        draws = archive['samples']
    assert len(draws) == 80 and len(a) == 21
    rows, channels = [], []
    for i, draw in enumerate(draws):
        # Match numerical.simulate(('model', i)), retaining the latent trajectory.
        rng = np.random.default_rng([m.SEED, i, 1])
        x = np.empty((sim.N, len(a)))
        x[0] = np.linalg.cholesky(p) @ rng.normal(size=len(a))
        w = rng.normal(size=x.shape) @ np.linalg.cholesky(q).T
        for t in range(1, sim.N):
            x[t] = a @ x[t - 1] + w[t]
        y = x @ h.T + rng.normal(size=(sim.N, len(v))) * np.sqrt(v)
        np.testing.assert_allclose(m.predict.bands(y[:, -2:])[:, 0].T, draw[[1, 3]], atol=1e-10)
        filtered, z = filter_trial(y[:, :-2], params)
        means, cov, _ = filtered
        k = (len(x) - 1) // m.STRIDE * m.STRIDE  # final camera update
        err = x[k] - means[k]
        nees = err @ np.linalg.solve(cov[k], err)
        channels.extend(channel_stats(z))
        rows.append(dict(**nis_stats(z), nees=nees))
    table = pd.DataFrame(rows)
    assert table.df.nunique() == 1  # same number of observations in each draw
    df = table.df.sum()
    print('Simulated trials', len(table))
    print('NIS per observation', table.nis.mean(), '95% range', np.array(chi2.interval(.95, df)) / df)
    print('NIS within limits', table.in95.mean())
    limits = np.array(chi2.interval(.95, len(a) * len(table))) / len(table)
    print('Mean final NEES', table.nees.mean(), '95% range', limits)
    report_channels(channels)


def report_channels(channels):
    table = pd.DataFrame(channels)
    print('Complete series', len(table), 'median lag 1', table.lag1.median(),
          'median excess kurtosis', table.excess.median())
    print('Nominal rejections, Ljung-Box', table.lb.sum(), 'Shapiro-Wilk', table.sw.sum())


def recordings():
    assert fingerprint('alltracker')[0] == m.fold_for()['stamp']
    trials = pd.read_csv(m.SOURCE / 'coverage.csv')
    trials = trials.query("condition == 'eyes_closed' and status == 'scored'")
    assert len(trials) == trials.subject.nunique() == 31
    rows, channels = [], []
    for trial in trials.itertuples():
        filename = trial.clip_id + '.npz'
        fold = m.fold_for(trial.subject)
        np.testing.assert_allclose(fold['noise']['fraction'], .999)
        with np.load(m.SOURCE / 'inputs' / filename) as clip:
            params = m.matrices(clip, fold)
            video = clip['video']
            target = m.predict.bands(clip['actual'])[:, 0, 0]
        for qs, rs in [(1, 1), (.5, 1), (2, 1), (1, .5), (1, 2)]:
            filtered, z = filter_trial(video, params, qs, rs)
            pred, sd = ap_prediction(filtered, params)
            if qs == rs == 1:
                with np.load(m.SOURCE / 'waveforms' / filename) as ref:
                    np.testing.assert_allclose(pred, ref['forward'][:, 0, 0], atol=1e-10)
                    np.testing.assert_allclose(sd * m.predict.Z95, ref['forward_half95'][:, 0, 0], atol=1e-10)
                    np.testing.assert_allclose(target, ref['actual'][:, 0, 0], atol=1e-10)
                channels.extend(channel_stats(z))
            rows.append(dict(Q=qs, R=rs, **nis_stats(z), rmse=m.rmse(pred - target),
                             predicted_rms=m.rmse(sd)))
    table = pd.DataFrame(rows)
    columns = ['nis', 'in95', 'rmse', 'predicted_rms']
    print('Eyes closed, medians\n', table.groupby(['Q', 'R'], sort=False)[columns].median())
    main = table.query('Q == 1 and R == 1')
    print('Predicted RMS above RMSE', (main.rmse < main.predicted_rms).sum(), 'of', len(main))
    report_channels(channels)


if __name__ == '__main__':
    model_trials()
    recordings()
