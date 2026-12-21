"""Step 3. Test forced motion and exact stochastic simulations with independent camera errors."""

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd

from models import FS, G, RESULTS, SEED, STRIDE, adapt, corr, estimate, fit, fold_for, matrices, predict, rmse, score_band
from train import disagreement

N = int(20 * FS)
T = (np.arange(N) + .5) / FS
PIXEL = np.array([.003, .0058, .0067])
SHAPE = np.array([.392, .365, .38 * .392, .313, .20, .866])
BASE = dict(pixel=PIXEL, geometry=SHAPE)
DRIVES = ['tilt', 'translation', 'combined', 'bend', 'still']
REPEATS = 40


def forced(case):
    """Independent small-angle kinematics. Compensate at the hip to isolate lumbar tilt."""
    w = np.pi
    wave = .005 * np.column_stack([np.cos(w * T), -w * np.sin(w * T), -w ** 2 * np.cos(w * T)])
    shin, thigh, patch, span, height, share = SHAPE
    angle = wave * (case in ['tilt', 'combined', 'bend'])
    position = wave * (case in ['translation', 'combined'])
    hip = position - height * angle
    mean = angle.copy()
    if case == 'bend':
        hip[:] = 0.
        mean[:] = 0.
        position = height * angle
    leg = hip / (shin + thigh)
    camera = np.column_stack([patch * leg[:, 0], hip[:, 0], hip[:, 0] + span * mean[:, 0]])
    signals = np.column_stack([position[:, 2] - G * angle[:, 0], angle[:, 1], position[:, 0], angle[:, 0]])
    return np.tile(camera, (1, len(PIXEL))), signals


def rows_for_motion(h):
    # The velocity coefficients of the pitch row also map angles to lumbar tilt.
    angle = np.roll(h[-1], -1)
    position = np.roll(h[-2] + G * angle, -2)
    return np.stack([h[-2], h[-1], position, angle])


def simulate(task):
    case, trial = task
    matched = case == 'model'
    rng = np.random.default_rng([SEED, trial, int(matched)])
    fold = fold_for()
    fold['personal'] = dict(theta=fold['prior']['mean'])
    a, q, p, h, v = matrices(BASE, fold)
    x = np.empty((N, len(a)))
    x[0] = np.linalg.cholesky(p) @ rng.normal(size=len(a))
    innovations = rng.normal(size=x.shape) @ np.linalg.cholesky(q).T
    for i in range(1, N):
        x[i] = a @ x[i - 1] + innovations[i]
    colored = x[:, 12:] @ h[:-2, 12:].T
    noise = rng.normal(size=(N, len(v))) * np.sqrt(v)
    camera_error = colored + noise[:, :-2]
    if matched:
        camera = x[:, :12] @ h[:-2, :12].T
        actual = x @ rows_for_motion(h).T
    else:
        camera, actual = forced(case)
    readings = actual[:, :2] + noise[:, -2:]
    video = camera + camera_error
    if not matched:
        video -= video[::STRIDE].mean(0)
    clip = BASE | dict(video=video.reshape(N, len(PIXEL), 3))
    if not matched:
        fold = adapt(clip, fold)
    params = matrices(clip, fold)
    mean, cov, gains = estimate(clip, params)
    result = dict(case=case, trial=trial, size=np.exp(fold['personal']['theta'][0]), speed=np.exp(fold['personal']['theta'][1]))
    truth = predict.bands(actual)[:, 0]
    measured = predict.bands(readings)[:, 0]
    waves = dict(time=T, truth=truth)
    for j, key in enumerate(['acc', 'pitch', 'position', 'angle']):
        row = rows_for_motion(h)[j]
        target = truth[:, j]
        if j < 2:
            prediction, latent, observed = score_band(mean, cov, gains, row, v[j - 2])
            result[key + '_latent_coverage'] = np.mean(abs(prediction - target) <= latent)
            result[key + '_coverage'] = np.mean(abs(prediction - measured[:, j]) <= observed)
            result[key + '_width'] = 2 * observed.mean()
            waves[key + '_half'] = latent
        else:
            prediction = predict.bands(mean @ row)[:, 0]
        waves[key] = prediction
        result[key + '_rmse'] = rmse(prediction - target)
        result[key + '_true_rms'] = rmse(target)
        result[key + '_pred_rms'] = rmse(prediction)
        result[key + '_r'] = corr(prediction, target)
    predicted_error = video - mean[:, :12] @ h[:-2, :12].T
    predicted_bias = mean[:, 12:] @ h[:-2, 12:].T
    for key, est, true in [('tracking', predicted_error, camera_error), ('bias', predicted_bias, colored)]:
        true, est = true[::STRIDE].copy(), est[::STRIDE].copy()
        true -= true.mean(0)
        est -= est.mean(0)
        result[key + '_rmse_mm'] = 1000 * rmse(est - true)
        result[key + '_rms_mm'] = 1000 * rmse(true)
        result[key + '_r'] = corr(est, true)
    if not trial:
        np.savez_compressed(RESULTS / ('simulation_' + case + '.npz'), **waves)
    if matched:
        waves = np.stack([waves['acc'], measured[:, 0], waves['pitch'], measured[:, 1]])
    else:
        waves = None
    return result, disagreement(clip['video'][::STRIDE], PIXEL), waves


def main():
    tasks = [(case, i) for case in DRIVES + ['model'] for i in range(REPEATS * (2 if case == 'model' else 1))]
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 10))) as pool:
        records = list(pool.map(simulate, tasks))
    table = pd.DataFrame([record for record, _, _ in records])
    samples = np.stack([waves for _, _, waves in records if waves is not None])
    np.savez_compressed(RESULTS / 'model_draws.npz', samples=samples)
    table.to_csv(RESULTS / 'simulation_trials.csv', index=False)
    summary = table.drop(columns='trial').groupby('case', sort=False).mean()
    summary.insert(0, 'trials', table.groupby('case').size())
    summary.to_csv(RESULTS / 'simulation.csv')
    # Use one member of each shared noise draw to avoid duplicate noise estimates.
    training = [dict(subject=row['trial'], disagreement=ac) for row, ac, _ in records if row['case'] == 'still']
    recovered = fit.camera_noise(training)
    noise = fold_for()['noise']
    checks = pd.DataFrame(dict(region=['shin', 'pelvis', 'upper']))
    for key in ['variance', 'fraction', 'rho']:
        checks[key + '_true'] = noise[key]
        checks[key + '_estimated'] = recovered[key]
    checks.to_csv(RESULTS / 'simulation_noise.csv', index=False)
    print(summary[['trials', 'acc_true_rms', 'acc_rmse', 'acc_r', 'acc_latent_coverage', 'acc_coverage', 'tracking_r']].round(4).to_string())
    print(checks.round(4).to_string(index=False))
    np.testing.assert_array_equal(forced('still')[0], forced('bend')[0])
    np.testing.assert_allclose(table.query("case=='still'").acc_pred_rms, table.query("case=='bend'").acc_pred_rms, atol=1e-13)
    assert abs(summary.loc['model', 'acc_coverage'] - .95) < .025
    assert abs(summary.loc['model', 'pitch_coverage'] - .95) < .025


if __name__ == '__main__':
    main()
