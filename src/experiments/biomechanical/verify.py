"""Recompute every channel from video, check every file and score each component separately."""
from concurrent.futures import ProcessPoolExecutor
import json

import h5py
import numpy as np
import pandas as pd

from evaluate import CHANNELS, COURSE, MATCHED, metrics
from inputs import OUT, WORKERS, HERE, SITES, archive, catalog, digest, p, load_video
from motion_model import reconstruct

SETTINGS = json.loads((OUT / 'settings.json').read_text())['selected']


def check(row):
    filename = row['prediction']
    assert digest(filename) == row['sha256']
    with h5py.File(filename) as h:
        assert h.attrs['clip_id'] == row['clip_id']
        assert h.attrs['reconstruction'] == '15-site Bayesian kinematics'
        assert set(h['Native/Sensors']) == set(SITES)
        assert len(h['Native/Time']) == row['samples']
        assert np.all(np.diff(h['Native/Time'][:]) > 0)
        for s in SITES:
            assert h['Native/Sensors/' + s].attrs['track_increments'] == row[s]
    data = load_video(row)
    settings = SETTINGS['sway' if row['task'] == 'sway' else 'moving']
    regenerated, details = reconstruct(data, settings)
    if row['clip_id'] in MATCHED.index:
        with np.load(OUT / 'grid' / (row['clip_id'] + '.npz')) as f:
            for key, x in details.items():
                np.testing.assert_array_equal(f[key], x)
    trial = p.load_paired_clip(row, filename)
    evaluation = row['cohort'] == 'evaluation'
    if evaluation:
        real = p.original(row, 'real')
        np.testing.assert_array_equal(trial['time_us'], real['time_us'])
    scores = []
    for s in SITES:
        site = trial['sensors'][s]
        v = site['values']
        assert (site['valid'] & trial['valid']).any()
        assert all(np.isfinite(v[k]).all() for k in [*archive.SIGNALS, 'Orientation'])
        for key in [*archive.SIGNALS, 'Orientation', 'Angles']:
            np.testing.assert_array_equal(v[key], regenerated[s][key])
        np.testing.assert_allclose(np.linalg.norm(v['Orientation'], axis=1), 1, atol=1e-6)
        if not evaluation:
            continue
        ref = real['sensors'][s]
        vals = np.stack([np.column_stack([x[k] for k in archive.SIGNALS]) for x in [v, ref['values']]], 1)
        valid = real['valid'] & ref['valid'] & trial['valid'] & site['valid']
        sl = p.longest(valid & np.isfinite(vals).all((1, 2)))
        if sl.stop - sl.start < 2.5 * real['fs']:
            continue
        x, y = p.band(vals[sl], real['fs'], .1, 6.).transpose(1, 0, 2)
        meta = {k:row[k] for k in p.CLIP_KEYS}
        for j, channel in enumerate(CHANNELS):
            scores.append(meta | dict(sensor=s, channel=channel) | metrics(x[:, j], y[:, j]))
    return scores


def main():
    manifest = pd.read_csv(OUT / 'catalog.csv').rename(columns={'virtual_imu':'prediction'})
    table = catalog().merge(manifest[['clip_id', 'prediction', 'sha256', 'input_hash']], on='clip_id', validate='one_to_one')
    inputs = pd.read_csv(OUT / 'inputs.csv')
    table = table.merge(inputs[['clip_id', 'stamp', *SITES]], on='clip_id', validate='one_to_one')
    assert len(table) == 1040 and table.stamp.equals(table.input_hash)
    assert table.prediction.is_unique and manifest.sites.eq(15).all()
    assert set(manifest.query("cohort=='development'").subject).isdisjoint(manifest.query("cohort=='evaluation'").subject)
    with ProcessPoolExecutor(WORKERS) as pool:
        scores = pd.DataFrame([value for batch in pool.map(check, table.to_dict('records')) for value in batch])
    assert scores.groupby('clip_id').size().eq(90).all() and scores.clip_id.nunique() == 999
    assert np.isfinite(scores[['rmse','estimated_rms','rms']]).all().all()
    undefined = scores[scores.r.isna()]
    print('Undefined axis correlations', len(undefined), flush=True)
    undefined.to_csv(OUT / 'undefined_correlations.csv', index=False)
    assert (undefined.rms * undefined.estimated_rms < 1e-12).all()
    scores.to_csv(OUT / 'axis_scores.csv.gz', index=False)
    groups = ['condition', 'sensor', 'channel']
    person = scores.groupby([*groups, 'subject'])[['rmse', 'r', 'rms', 'estimated_rms']].median()
    means = person.groupby(level=groups).median()
    means['n'] = person.groupby(level=groups).size()
    means.to_csv(OUT / 'task_axes.csv')
    waves = pd.read_csv(OUT / 'waveforms.csv.gz', dtype={'sensor':str}).query("scope=='expanded'")
    scores['signal'] = np.where(scores.channel.str.startswith('a'), 'Accelerometer', 'Gyroscope')
    keys = ['clip_id', 'sensor', 'signal']
    norm = np.sqrt(scores.assign(square=scores.rmse**2).groupby(keys).square.mean())
    np.testing.assert_allclose(norm, waves.set_index(keys).loc[norm.index, 'rmse'], atol=1e-8)
    prior = pd.read_csv(COURSE / 'clips.csv').query("method=='frozen' and band=='0.1–3.5' and channel=='acc'")
    current = pd.read_csv(OUT / 'sway_clips.csv.gz').query("method=='body' and band=='main' and channel=='ax' and sensor==6360")
    assert set(prior.clip_id) == set(MATCHED.index) == set(current.clip_id)
    np.testing.assert_allclose(current.set_index('clip_id').loc[prior.clip_id, 'rmse'], prior.rmse, atol=1e-8)
    result = dict(files=len(table), time_samples=int(table.samples.sum()), site_clips=len(table)*15, unsupported=int((inputs[SITES]==0).sum().sum()), evaluation_clips=scores.clip_id.nunique(), axis_scores=len(scores), undefined_r=len(undefined), matched_standing=len(MATCHED))
    print(result)
    (OUT / 'verified.json').write_text(json.dumps(result, indent=2) + '\n')
    files = [*HERE.glob('*.py'), HERE / 'run.sh', *OUT.glob('*.csv*'), *OUT.glob('*.npz'), *OUT.glob('*.json'), *HERE.glob('figures/*.png')]
    checks = {str(x.relative_to(HERE)):digest(x) for x in files if x.name != 'checksums.json'}
    (OUT / 'checksums.json').write_text(json.dumps(checks, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
