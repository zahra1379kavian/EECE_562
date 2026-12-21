"""Recompute the original sagittal posterior, without loading any held-out IMU samples."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np
import pandas as pd
import torch

from inputs import COURSE, HERE, OUT, WORKERS, digest

sys.path.insert(0, str(HERE.parent))
from fit import matrices
from predict import kalman

FIT = json.loads((COURSE / 'settings.json').read_text())
ROWS = pd.read_csv(COURSE / 'coverage.csv').query("status=='scored'")


def solve(row):
    name, subject = row['clip_id'], row['subject']
    source = COURSE / 'folds' / (subject + '.json')
    fold = json.loads(source.read_text())
    assert fold['subject'] == subject and fold['stamp'] == FIT['stamp']
    assert set(fold['training']) == set(ROWS.subject) - {subject}
    with np.load(COURSE / 'inputs' / (name + '.npz')) as f:
        time, geo, pixel, video = [f[k] for k in ('time', 'geometry', 'pixel', 'video')]
    video[np.arange(len(time)) % 3 != 0] = np.nan
    theta = torch.tensor(fold['scale']['theta'])
    personal = torch.tensor(fold['personal']['theta'])
    noise = fold['noise'].copy()
    noise['rho'] = (np.array(noise['rho']) ** (1 / 3)).tolist()
    model = matrices(theta, torch.tensor(geo[None]), torch.tensor(pixel[None]), noise, True, personal)
    a, q, p0, h, v = [x.numpy() for x in model]
    y = video.reshape(len(time), -1)
    _, (mu, cov, gains) = kalman(y, a, q, p0, h[0, :-2], v[0, :-2])
    np.testing.assert_allclose(mu[:, 9:12], 0, atol=1e-12)
    export = dict(grid=time, geometry=geo, side=row['side'], beta=theta[10:12].numpy(), means=mu[:, :12], rows=h[0, -2:, :12], noise=v[0, -2:])
    np.savez(OUT / 'core' / (name + '.npz'), **export)
    np.savez(OUT / 'covariance' / (name + '.npz'), cov=cov, gains=gains)
    return dict(clip_id=name, subject=subject, training=len(fold['training']), fold=digest(source), frames=len(time), camera_updates=np.isfinite(y).any(1).sum())


if __name__ == '__main__':
    torch.set_num_threads(1)
    assert all(digest(COURSE.parent / k) == v for k, v in FIT['sha256'].items())
    assert len(ROWS) == 63 and ROWS.subject.nunique() == 34
    for folder in ['core', 'covariance']:
        (OUT / folder).mkdir(exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame(pool.map(solve, ROWS.to_dict('records')))
    table.to_csv(OUT / 'folds.csv', index=False)
    print(table.shape, table[['training','frames','camera_updates']].describe())
