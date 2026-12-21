"""Compare saved DL virtual IMUs, matched trackers and the original course results."""

import pickle

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from inputs import G, ORIGINAL, OUTPUT, PAPER, pilot
from train import load
from evaluate import GROUP, SEED, STEP2, participant_ci
from predict import BANDS, bands

RESULTS = OUTPUT['alltracker']


def paper_acceleration(clip, record):
    name = clip['clip_id']
    with h5py.File(record.virtual_imu, 'r') as src:
        native = src['Native']
        sensor = native['Sensors/' + pilot.LUMBAR]
        assert sensor.attrs['accelerometer_pathway'] == 'tilt'
        times = native['timestamps'][:]
        acc = sensor['Accelerometer'][:]
        valid = native['valid'][:].astype(bool) & sensor['valid'][:].astype(bool)
    # The archived gyro can have a different route. Use the tilt candidate's own rotations.
    with (PAPER / 'work' / (name + '.pkl')).open('rb') as f:
        signals = pickle.load(f)[0]
    base = signals['body'][pilot.LUMBAR]
    tilt = signals['tilt'][pilot.LUMBAR]
    np.testing.assert_array_equal(acc, tilt['Accelerometer'])
    neutral = Rotation.from_quat(base['Orientation'][:, [1, 2, 3, 0]]).mean()
    rotated = Rotation.from_quat(tilt['Orientation'][:, [1, 2, 3, 0]])
    perturbation = neutral.inv() * rotated
    np.testing.assert_allclose(perturbation.as_rotvec()[:, 2], 0., atol=1e-10)
    np.testing.assert_allclose(rotated.inv().apply([0., 0., G]), acc, atol=1e-8)
    corrected = (neutral * perturbation.inv()).inv().apply([0., 0., G])[:, 0]
    sl = pilot.longest(valid)
    values = np.column_stack([base['Accelerometer'][:, 0], acc[:, 0], corrected])
    lowpass = butter(8, 10., fs=record.sampling_rate_hz, output='sos')
    filtered = sosfiltfilt(lowpass, values[sl], axis=0)
    prediction = np.column_stack([np.interp(clip['time'], times[sl], x) for x in filtered.T])
    prediction -= prediction.mean(0)
    np.testing.assert_allclose(prediction[:, 0], clip['frozen'][:, 0], atol=1e-9)
    return bands(prediction[:, 1:])


def score_paper():
    catalog = pd.read_csv(PAPER / 'virtual_imu_catalog.csv').set_index('clip_id', verify_integrity=True)
    routes = pd.read_csv(PAPER / 'routes.csv.gz', dtype={'sensor': str})
    routes = routes[(routes.sensor == pilot.LUMBAR) & (routes.signal == 'Accelerometer')].set_index('clip_id')
    rows = []
    for clip in load('alltracker'):
        name = clip['clip_id']
        route = routes.loc[name]
        assert route.pathway == 'tilt' and clip['subject'] not in route.training_subjects.split(',')
        predictions = paper_acceleration(clip, catalog.loc[name])
        actual = bands(clip['actual'][:, 0])
        for b, band in enumerate(BANDS):
            for i, method in enumerate(['router', 'router_corrected']):
                x, y = predictions[:, b, i], actual[:, b]
                row = dict(subject=clip['subject'], condition=clip['condition'], clip_id=name, samples=len(y), channel='acc', band=band, method=method)
                rows.append(row | dict(rmse=np.sqrt(np.mean((x - y) ** 2)), correlation=np.corrcoef(x, y)[0, 1]))
    return pd.DataFrame(rows)


def score_sensitivity(clips):
    """Omit each participant from the summary in turn, keeping every prediction fixed."""
    primary = clips.query("channel == 'acc' and condition == 'eyes_closed' and band == '0.1–3.5'")
    scores = primary.pivot(index='subject', columns='method', values='interval_score')[STEP2]
    changes = scores.subtract(scores.gain, axis=0)
    remaining = (changes.sum() - changes) / (len(changes) - 1)
    remaining.rename_axis('omitted_subject').to_csv(RESULTS / 'score_sensitivity.csv')


def compare():
    paper = score_paper()
    paper.to_csv(RESULTS / 'dl_clips.csv', index=False)
    tables = {key: pd.read_csv(path / 'clips.csv') for key, path in OUTPUT.items()}
    score_sensitivity(tables['alltracker'])
    tables.update(original_lk=pd.read_csv(ORIGINAL / 'clips.csv'), dl=paper)
    data = pd.concat([t.assign(source=key) for key, t in tables.items()], ignore_index=True)
    assert not data.duplicated(['source', 'clip_id', 'method', 'band', 'channel']).any()
    summary, paired = [], []
    rng = np.random.default_rng(SEED)
    for group, subset in data.groupby(GROUP, sort=False):
        meta = dict(zip(GROUP, group))
        samples = subset.groupby('subject').samples.nunique()
        assert samples.eq(1).all()
        by_method = {}
        for (source, method), rows in subset.groupby(['source', 'method'], sort=False):
            assert len(rows) == len(samples)
            by_method[source, method] = rows.set_index('subject').sort_index()
            r = rows.correlation.median() if method != 'zero' else np.nan
            metrics = dict(median_rmse=rows.rmse.median(), mean_rmse=rows.rmse.mean(), median_r=r)
            metrics.update(coverage=rows.coverage.mean(), width=rows.width.mean(), interval_score=rows.interval_score.mean())
            summary.append(meta | dict(source=source, method=method, n=len(rows)) | metrics)
        for method in ['tilt'] + STEP2:
            at = by_method['alltracker', method]
            refs = [('lk', method), ('original_lk', method), ('alltracker', 'frozen')]
            if method != 'gain':
                refs.append(('alltracker', 'gain'))
            if meta['channel'] == 'acc':
                refs += [('dl', 'router'), ('dl', 'router_corrected')]
            for source, reference in refs:
                other = by_method[source, reference]
                assert at.index.equals(other.index)
                for metric in ['rmse', 'correlation', 'coverage', 'width', 'interval_score']:
                    if source == 'alltracker' and reference == 'gain' and metric in ['rmse', 'interval_score']:
                        continue  # Already saved in paired_bootstrap.csv by the original course evaluator.
                    if at[metric].isna().all() or other[metric].isna().all():
                        continue
                    delta = at[metric] - other[metric]
                    assert delta.notna().all()
                    lo, hi = participant_ci(delta, rng)
                    ref = dict(method=method, reference_source=source, reference_method=reference, metric=metric)
                    paired.append(meta | ref | dict(n=len(delta), mean_difference=delta.mean(), lower=lo, upper=hi))
    table = pd.DataFrame(summary)
    table.to_csv(RESULTS / 'comparison.csv', index=False)
    pd.DataFrame(paired).to_csv(RESULTS / 'paired_comparisons.csv', index=False)
    print(table.query("condition=='eyes_closed' and channel=='acc' and band=='0.1–3.5'").round(4).to_string(index=False))


if __name__ == '__main__':
    compare()
