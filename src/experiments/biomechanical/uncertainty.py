"""Exact conditional variances on the matched standing clock including cross-time covariances."""
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
import pandas as pd
from scipy.fft import dctn, idct
from scipy.linalg import solveh_banded

Z = 1.959963984540054


def projected_block(ab, basis, dim):
    """Project all derivative and axis pairs, preserving joint sway/roll covariance."""
    n, m = basis.shape
    stride = 3 * dim
    index = stride * np.arange(1, n + 1)[:, None] + np.arange(stride)
    rhs = np.zeros((ab.shape[1], stride * m))
    for j in range(stride):
        rhs[index[:, j], j*m:(j+1)*m] = basis
    sol = solveh_banded(ab, rhs, lower=True)
    result = np.empty((n, stride, stride))
    for i, j in np.ndindex(stride, stride):
        cross = basis.T @ sol[index[:, i], j*m:(j+1)*m]
        result[:, i, j] = np.sum((basis @ cross) * basis, axis=1)
    return result


def ap_variance(cov, gains, rows, basis):
    """Apply the RTS cross-time recursion before projection. The tracking-bias states remain in it."""
    n, d = cov.shape[:2]
    stop = len(basis.T)
    freq = np.arange(n) * 15 / n
    mask = (freq >= .1) & (freq <= 3.5)
    assert mask.sum() == stop
    values = np.zeros((n, len(rows)))
    for j, row in enumerate(rows):
        if not row.any():
            continue
        v = np.pad(row, (0, d - len(row)))
        state = np.zeros((d, n))
        kernel = np.empty((n, n))
        for t in range(n-1, -1, -1):
            state[:, t+1:] = gains[t] @ state[:, t+1:]
            state[:, t] = cov[t] @ v
            kernel[t, t:] = v @ state[:, t:]
            kernel[t:, t] = kernel[t, t:]
        block = dctn(kernel, norm='ortho')[np.ix_(mask, mask)]
        values[:, j] = np.sum((basis @ block) * basis, axis=1)
    return values


def estimate(name):
    from inputs import OUT, COURSE, SITES, p
    from evaluate import CHANNELS, MATCHED

    path = OUT / 'intervals' / (name + '.npz')
    with np.load(OUT / 'grid' / (name + '.npz')) as f:
        h, n, v = f['H'].reshape(90, 47, 3), len(f['time']), f['noise']
        freq = np.arange(n) * 15 / n
        basis = idct(np.eye(n)[:, (freq >= .1) & (freq <= 3.5)], axis=0, norm='ortho')
        sway = projected_block(f['lateral'], basis, 2)
        pose = projected_block(f['pose'], basis, 1)
    rows, inverse = np.unique(h[:, :4].reshape(90, 12), axis=0, return_inverse=True)
    with np.load(OUT / 'covariance' / (name + '.npz')) as f:
        ap = ap_variance(f['cov'], f['gains'], rows, basis)[:, inverse.ravel()]
    gram = np.einsum('sci,scj->sij', h[:, 6:], h[:, 6:])
    sway_rows = h[:, 4:6].transpose(0, 2, 1).reshape(90, 6)
    variance = ap + np.einsum('tij,sij->ts', pose, gram) + np.einsum('tij,si,sj->ts', sway, sway_rows, sway_rows)
    assert np.isfinite(variance).all() and variance.min() > 0
    measured = variance[:, [0, 4]] + np.sum(basis**2, axis=1)[:, None] * v
    half = Z * np.sqrt(measured)
    with np.load(COURSE / 'waveforms' / (name + '.npz')) as f:
        np.testing.assert_allclose(half, f['personal_half95'][:, 0], atol=1e-9, rtol=0)
    np.savez_compressed(path, motion_sd=np.sqrt(variance.reshape(n, 15, 6)), lumbar_half95=half)
    row = MATCHED.loc[name]
    traces = p.read(OUT / 'scores' / (name + '.pkl'))['traces']
    results = []
    for i, site in enumerate(SITES):
        error = abs(traces[site][:, 2] - traces[site][:, 0])
        for j, channel in enumerate(CHANNELS):
            var = variance[:, 6*i+j]
            known = i == 0 and j in (0, 4)
            limit = half[:, j//4] if known else Z * np.sqrt(var)
            penalty = 2 * limit + 40 * np.maximum(error[:, j] - limit, 0)
            result = dict(subject=row.subject, condition=row.condition, sensor=site, channel=channel, interval='predictive' if known else 'motion')
            results.append(result | dict(motion_sd=np.sqrt(var.mean()), rmse=np.sqrt(np.mean(error[:, j]**2)), width=2*limit.mean(), coverage=np.mean(error[:, j] <= limit), score=penalty.mean()))
    return results


def main():
    from inputs import OUT, WORKERS
    from evaluate import MATCHED

    (OUT / 'intervals').mkdir(exist_ok=True)
    start = time.monotonic()
    records = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for batch in pool.map(estimate, MATCHED.index):
            records.extend(batch)
            print(len(records)//90, round(time.monotonic()-start, 1), flush=True)
    df = pd.DataFrame(records)
    assert len(df) == 63*90
    df.to_csv(OUT / 'intervals_by_person.csv.gz', index=False)
    table = df.groupby(['condition', 'sensor', 'channel', 'interval'])[['motion_sd','rmse','coverage','width','score']].mean()
    table.to_csv(OUT / 'intervals.csv')
    print(table.xs(("6360","ax"),level=("sensor","channel")))


if __name__ == '__main__':
    main()
