"""Score stored 15-site predictions against paired worn signals and existing matched benchmarks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from scipy.fft import dct, idct
from scipy.signal import butter, sosfiltfilt

from report_layout import TASKS
from inputs import OUT, WORKERS, HERE, SITES, archive, catalog, p, digest
from stage_0.evaluation import held_half_share
import followup as benchmark
from standing_calibration import align

COURSE = HERE.parent / 'alltracker/results'
CHANNELS = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
SELECTION = archive.OUT.parent / 'paper_selection_20261212'
FULL = pd.read_csv(benchmark.WORK / 'benchmark_coverage.csv').set_index('clip_id')
MATCHED = pd.read_csv(COURSE / 'coverage.csv').query("status=='scored'").set_index('clip_id')
VERSION = digest(__file__) + digest(benchmark.__file__) + digest(COURSE / 'coverage.csv')


def metrics(x, y):
    a, b = x - x.mean(0), y - y.mean(0)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    r = (a * b).sum() / denom if denom > 1e-14 else np.nan
    return dict(rmse=np.sqrt(np.mean((x - y)**2)), r=r, rms=np.sqrt(np.mean(y**2)), estimated_rms=np.sqrt(np.mean(x**2)))


def waveforms(meta, trials, span, scope):
    real, body, new = trials
    rows = []
    for s in SITES:
        if s not in real['sensors']:
            continue
        sites = [item['sensors'][s] for item in trials]
        support = np.logical_and.reduce([trial['valid'] & sensor['valid'] for trial, sensor in zip(trials, sites)])
        for signal in archive.SIGNALS:
            values = np.stack([site['values'][signal] for site in sites], 1)
            valid = support & np.isfinite(values).all((1, 2))
            sl = p.longest(valid[span])
            if sl.stop - sl.start < 2.5 * real['fs']:
                continue
            y, base, pred = p.band(values[span][sl], real['fs'], .1, 6.).transpose(1, 0, 2)
            info = meta | dict(scope=scope, sensor=s, signal=signal, seconds=len(y) / real['fs'])
            aligned = align(pred, y)
            scores = metrics(pred, y)
            factor = 180 / np.pi if signal == 'Gyroscope' else 1.
            loss = np.clip(1 - held_half_share(pred, y), 0, 2)
            check = np.clip(1 - held_half_share(base, y), 0, 2)
            cross = np.corrcoef(aligned.ravel(), y.ravel())[0, 1]
            rows.append(info | scores | dict(loss=loss, body_loss=check, aligned_r=cross, state=factor * benchmark.rmse(pred, y), body_check=factor * benchmark.rmse(base, y)))
    return rows


def matched_sway(meta, trials):
    name = meta['clip_id']
    real, body, new = trials
    t, fs = real['video_t'], real['fs']
    with np.load(COURSE / 'inputs' / (name + '.npz')) as f:
        grid, ref = f['time'], f['actual']
    with np.load(OUT / 'grid' / (name + '.npz')) as f:
        np.testing.assert_array_equal(f['time'], grid)
        posterior = f['signals']
    sos = butter(8, 10., fs=fs, output='sos')
    rows, traces = [], {}
    for s in SITES:
        if s not in real['sensors']:
            continue
        sites = [item['sensors'][s] for item in trials]
        valid = np.logical_and.reduce([trial['valid'] & site['valid'] for trial, site in zip(trials, sites)])
        x = np.stack([np.column_stack([site['values'][key] for key in archive.SIGNALS]) for site in sites], 1)
        sl = p.longest(valid & np.isfinite(x).all((1, 2)))
        if sl.stop <= sl.start or t[sl][0] > grid[0] + 1e-7 or t[sl][-1] < grid[-1] - 1e-7:
            continue
        waves = p.interp(grid, t[sl], sosfiltfilt(sos, x[sl], axis=0))
        # The matched experiment scores the posterior directly on its original 30 Hz clock.
        waves[:, 2] = posterior[:, SITES.index(s)]
        waves -= waves.mean(0)
        if s == '6360':
            np.testing.assert_allclose(waves[:, 0][:, [0, 4]], ref, atol=1e-8)
        hz = np.arange(len(grid)) * 30 / (2 * len(grid))
        spectrum = dct(waves, axis=0, norm='ortho')
        for band, mask in [('main', (hz >= .1) & (hz <= 3.5)), ('low', (hz >= .1) & (hz < 1)), ('high', (hz >= 1) & (hz <= 3.5))]:
            filtered = idct(spectrum * mask[:, None, None], axis=0, norm='ortho')
            if band == 'main':
                traces[s] = filtered
            for index, kind in enumerate(['body', 'state'], 1):
                x, y = filtered[:, index], filtered[:, 0]
                for channel, col in [*enumerate(CHANNELS), (slice(0, 3), 'acc'), (slice(3, 6), 'gyro')]:
                    score = metrics(x[:, channel], y[:, channel])
                    rows.append(meta | dict(sensor=s, method=kind, channel=col, band=band) | score)
    with np.load(COURSE / 'waveforms' / (name + '.npz')) as ref:
        np.testing.assert_allclose(traces['6360'][:, 2][:, [0, 4]], ref['personal'][:, 0], atol=1e-10, rtol=0)
    return rows, traces


def evaluate(row):
    name = row['clip_id']
    dest = OUT / 'scores' / (name + '.pkl')
    assert row['cohort'] == 'evaluation' and digest(row['prediction']) == row['sha256']
    version = VERSION + row['sha256'] + str(row['real_sha256'])
    if dest.exists() and p.read(dest)['version'] == version:
        return name
    new = p.load_paired_clip(row, row['prediction'])
    real, body = p.original(row, 'real'), p.original(row)
    np.testing.assert_array_equal(new['time_us'], real['time_us'])
    np.testing.assert_array_equal(new['source_index'], real['source_index'])
    np.testing.assert_allclose(new['video_t'], real['video_t'], atol=1e-7, rtol=0)
    row['trial_id'] = real['alignment'].get('id', real['clean_path'].stem)
    meta = {key:row[key] for key in benchmark.CLIP}
    trials = real, body, new
    waves = waveforms(meta, trials, slice(None), 'expanded')
    with TemporaryDirectory() as tmp:
        values, _ = archive.movement_features(new, row, Path(tmp))
    features = p.feature_rows(values, meta, 'state')
    outside = []
    if FULL.loc[name, 'matched_seconds'] > 0:
        saved = benchmark.outside(row, real)
        assert set(saved) == set(benchmark.OUTSIDE)
        span = slice(max(item[0] for item in saved.values()), min(item[1] for item in saved.values()))
        np.testing.assert_allclose((span.stop - span.start) / real['fs'], FULL.loc[name, 'matched_seconds'])
        waves.extend(waveforms(meta, trials, span, 'generators'))
        values = benchmark.features(benchmark.ranged(new, span), row)
        outside = [meta | dict(measure=k, state=v) for k, v in values.items()]
    sway, traces = matched_sway(meta, trials) if name in MATCHED.index else ([], {})
    p.dump(dest, dict(version=version, waves=waves, features=features, outside=outside, sway=sway, traces=traces))
    return name


def main():
    (OUT / 'scores').mkdir(exist_ok=True)
    predictions = pd.read_csv(OUT / 'catalog.csv').rename(columns={'virtual_imu':'prediction'})
    table = catalog().query("cohort=='evaluation'").merge(predictions[['clip_id', 'prediction', 'sha256']], validate='one_to_one')
    assert len(table) == 1000 and set(table.clip_id) == set(FULL.index)
    start = time.monotonic()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, name in enumerate(pool.map(evaluate, table.to_dict('records')), 1):
            if i % 25 == 0:
                print(i, round(time.monotonic() - start, 1), name, flush=True)


if __name__ == '__main__':
    main()
