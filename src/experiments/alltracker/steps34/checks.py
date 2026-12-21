"""Independent physical, spectral, coverage and completeness checks for Steps 3 and 4."""

from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess

import numpy as np
import pandas as pd
import torch

from scenes import ANALYSIS, CASES, ROOT, WORK
from models import FS, G, RESULTS, SEED, SOURCE, estimate, fold_for, matrices, predict
from numerical import BASE, N, REPEATS, SHAPE, T, forced
from spectra import BANDS, FOURIER, LENGTH, METHODS, bend_output, spectral_basis, spectral_power, stationary
from frequency import BOOT, SCRAMBLES


def check_physics():
    np.testing.assert_array_equal(forced('still')[0], forced('bend')[0])
    tilt = forced('tilt')[1]
    translation = forced('translation')[1]
    np.testing.assert_allclose(tilt + translation, forced('combined')[1], atol=1e-12)
    np.testing.assert_allclose(tilt[:, 0], -G * tilt[:, 3])
    np.testing.assert_allclose(translation[:, 0], -np.pi ** 2 * translation[:, 2])
    w = 2 * np.pi
    proxy = bend_output(-w * np.sin(w * T), SHAPE)
    np.testing.assert_allclose(proxy[:, 0], -(1 - SHAPE[5]) * (G + SHAPE[4] * w ** 2) * np.cos(w * T), atol=1e-11)
    t = np.arange(LENGTH) / FS
    z = FOURIER @ np.column_stack([np.cos(w * t), .4 * np.cos(w * t + .3)])
    np.testing.assert_allclose(z[9, 1] / z[9, 0], .4 * np.exp(.3j), atol=1e-11)


def check_power():
    samples = np.load(RESULTS / 'model_draws.npz')['samples']
    assert samples.shape == (REPEATS * 2, 4, N)
    fold = fold_for()
    fold['personal'] = dict(theta=fold['prior']['mean'])
    params = matrices(BASE, fold)
    a, q, p, h, v = params
    np.testing.assert_allclose(a @ p @ a.T + q, p, atol=1e-10)
    # Stationary angle variance scales with size squared, rate variance
    # with size squared times speed squared. Neither changes the camera rows.
    size, speed = np.exp(fold['personal']['theta'])
    ar, qr, pr, hr, vr = matrices(BASE, fold, 'personal_bend')
    np.testing.assert_allclose(ar @ pr @ ar.T + qr, pr, atol=1e-10)
    np.testing.assert_allclose(pr[9, 9], p[9, 9] * size**2)
    np.testing.assert_allclose(pr[10, 10], p[10, 10] * (size * speed)**2)
    np.testing.assert_array_equal(hr, h)
    np.testing.assert_array_equal(vr, v)
    clip = BASE | dict(video=np.zeros((N, 3, 3)))
    mean, cov, gains = estimate(clip, params)
    use, basis, transform = spectral_basis(N)
    op = transform @ basis[:, use].T
    rows = []
    for i, key in enumerate(predict.CHANNELS):
        row, var = h[i - 2], v[i - 2]
        prior = stationary(N, a, p, row, var)
        post = predict.error_covariance(cov, gains, row, var, False)
        full = spectral_power(prior, use, transform)
        remaining = spectral_power(post, use, transform)
        dense = (op @ post * op.conj()).real.sum(2).mean(0)
        np.testing.assert_allclose(dense, remaining, rtol=1e-8)
        x, y = [np.einsum('wfn,tn->twf', op, samples[:, j], optimize=True) for j in [2 * i, 2 * i + 1]]
        for band, first, stop in BANDS:
            s = slice(first - 1, stop - 1)
            xs, ys = x[:, :, s], y[:, :, s]
            expected = 1 - remaining[s].sum() / full[s].sum()
            actual = abs((xs * ys.conj()).sum()) ** 2 / ((abs(xs) ** 2).sum() * (abs(ys) ** 2).sum())
            error_ratio = (abs(ys - xs) ** 2).sum(2).mean() / remaining[s].sum()
            rows.append(dict(channel=key, band=band, expected=expected, empirical=actual, gap=abs(actual - expected), error_to_theory=error_ratio))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / 'model_check.csv', index=False)
    print(table.round(4).to_string(index=False))
    assert table.gap.max() < .10
    assert table.error_to_theory.between(.7, 1.3).all()


def audit():
    assert len(pd.read_csv(RESULTS / 'simulation_trials.csv')) == 7 * REPEATS
    for folder, mm, hz in CASES:
        assert (folder / 'input.mp4').stat().st_size > 0
        with np.load(WORK / 'alltracker' / (folder.name + '.npz')) as track:
            assert track['alltracker'].shape == (120, 15, 2)
    assert len(pd.read_csv(RESULTS / 'rendered_folds.csv')) == 34 * len(CASES)
    assert len(pd.read_csv(RESULTS / 'rendered.csv')) == 12 * len(CASES)
    data = pd.read_csv(RESULTS / 'spectra.csv')
    np.testing.assert_allclose(data.error, data.pred + data.imu - 2 * data.real, atol=1e-12)
    # The unobserved block adds the same power to prior and posterior.
    pairs = data.set_index(['method', 'subject', 'condition', 'channel', 'hz'], verify_integrity=True).sort_index()
    original, revised = pairs.loc['personal'], pairs.loc['personal_bend']
    assert original.index.equals(revised.index)
    for field in ['prior', 'posterior']:
        np.testing.assert_allclose(original[field] - original.hidden_floor,
                                   revised[field] - revised.hidden_floor, atol=1e-12)
    for field in ['pred', 'imu', 'real', 'imag', 'error']:
        np.testing.assert_allclose(original[field], revised[field], atol=1e-12)
    keys = ['method', 'clip_id', 'channel', 'band']
    intervals = pd.read_csv(RESULTS / 'participant_intervals.csv').set_index(keys, verify_integrity=True)
    saved = pd.read_csv(SOURCE / 'clips.csv').set_index(keys)
    for method in METHODS:
        ref = 'personal' if method == 'personal_bend' else method
        fields = ['rmse', 'correlation']
        if method == ref:
            fields += ['coverage', 'width', 'interval_score']
        pd.testing.assert_frame_equal(intervals.loc[method, fields].sort_index(),
                                      saved.loc[ref, fields].sort_index(), atol=1e-10)
    for path, count in [('bands', 5), ('frequency', 35)]:
        rows = pd.read_csv(RESULTS / (path + '.csv'))
        assert set(rows.method) == set(METHODS)
        assert len(rows) == len(METHODS) * 4 * count and rows.n.sum() == len(METHODS) * 2 * 63 * count
        for k in ['expected', 'actual', 'chance95', 'gap']:
            assert rows[k].between(0., 1.).all()
    scores = pd.read_csv(RESULTS / 'participant_bands.csv')
    assert not scores.duplicated(['method', 'channel', 'band', 'condition', 'subject']).any()
    assert len(scores) == 63 * len(METHODS) * 2 * 5
    files = list(ROOT.glob('*.py')) + list(ROOT.glob('*.sh')) + list(ROOT.parent.glob('*.py')) + list(ROOT.parents[1].glob('*.py'))
    files += [ROOT.parents[2] / 'joint_model.py', SOURCE / 'evaluation.json', SOURCE / 'settings.json', SOURCE / 'gains.csv']
    files += [ANALYSIS / name for name in ['render_sway.py', 'conditions.py', 'landmarks.py', 'track_sway.py']]
    files += list((SOURCE / 'folds').glob('*.json')) + list((WORK / 'alltracker').glob('*.npz'))
    files += list(WORK.glob('*/input.mp4')) + list(WORK.glob('*/scene.json')) + list(RESULTS.glob('*.csv'))
    files += [Path(os.getenv('ALLTRACKER_CHECKPOINT', '/Data/zkavian/reconstruct_sensors_by_camera/upstream/checkpoints/alltracker.pth'))]
    hashes = {os.path.relpath(f, ROOT): sha256(f.read_bytes()).hexdigest() for f in files}
    info = dict(host=socket.gethostname(), git=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), cuda=torch.cuda.get_device_name(0), cpu_workers=int(os.environ.get('WORKERS', 10)))
    info.update(numpy=np.__version__, torch=torch.__version__, hz=FS, bootstrap=BOOT, scrambles=SCRAMBLES, seed=SEED, sha256=hashes)
    (RESULTS / 'verification.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Verified simulations, rendered stimuli, spectral projections and all matched recordings.')


if __name__ == '__main__':
    check_physics()
    check_power()
    audit()
