"""Participant-level scores on matched windows, with the original baseline checks."""
import json

import numpy as np
import pandas as pd

from evaluate import COURSE, FULL, MATCHED, CHANNELS, SELECTION, VERSION, benchmark, metrics
from inputs import HERE, OUT, SITES, archive, catalog, digest, p
from results import KEY, MEASURES, FIG, icc

LUMBAR = ['sway_acceleration_rms_AP', 'sway_acceleration_rms_ML', 'sway_jerk_cost', 'sway_acceleration_ellipse_95_area', 'sway_extended_lumbar_acceleration_spectral_30_planar']
KEYS = ['clip_id', 'sensor', 'signal']
GROUP = ['condition', 'sensor', 'channel']


def uncertainty(records):
    """Cross-fitted pointwise absolute error quantiles with equal participant weights."""
    scores = []
    for cond, table in MATCHED.groupby('condition'):
        assert table.subject.is_unique
        for s in SITES:
            waves = [records[name]['traces'][s] for name in table.index]
            error = [np.abs(w[:, 2] - w[:, 0]) for w in waves]
            sizes = list(map(len, error))
            residual = np.concatenate(error)
            order = residual.argsort(axis=0)
            sorted_error = np.take_along_axis(residual, order, axis=0)
            person = np.repeat(np.arange(len(error)), sizes)[order]
            weights = 1 / np.array(sizes)[person]
            for i, x in enumerate(error):
                cum = np.cumsum(weights * (person != i), axis=0)
                index = (cum >= .95 * (len(error) - 1)).argmax(axis=0)
                limit = sorted_error[index, np.arange(6)]
                penalty = 2 * limit + 40 * np.maximum(x - limit, 0)
                for j, key in enumerate(CHANNELS):
                    scores.append(dict(subject=table.subject.iloc[i], condition=cond, sensor=s, channel=key, width=2*limit[j], coverage=np.mean(x[:, j] <= limit[j]), score=penalty[:, j].mean()))
    df = pd.DataFrame(scores)
    df.to_csv(OUT / 'intervals_by_person.csv.gz', index=False)
    df.groupby(GROUP)[['coverage', 'width', 'score']].mean().to_csv(OUT / 'intervals.csv')


def standing(records):
    df = pd.DataFrame([r for entry in records.values() for r in entry['sway']])
    assert df.groupby('clip_id').size().eq(15 * 8 * 3 * 2).all() and set(df.clip_id) == set(MATCHED.index)
    df.to_csv(OUT / 'sway_clips.csv.gz', index=False)
    table = df.groupby([*GROUP, 'method', 'band']).agg(n=('subject', 'nunique'), rmse=('rmse', 'median'), r=('r', 'median'), measured=('rms', 'median'), predicted=('estimated_rms', 'median'))
    table.to_csv(OUT / 'sway_sites.csv')
    main = df.query("band=='main' and sensor=='6360' and method=='state' and channel in ['ax','gy']")
    baseline = pd.read_csv(COURSE / 'clips.csv').query("band=='0.1–3.5' and method in ['personal','gain','frozen']")
    baseline.channel = baseline.channel.map(dict(acc='ax', pitch='gy'))
    matches = main.merge(baseline, on=['clip_id', 'condition', 'channel', 'subject'], suffixes=('', '_ref'), validate='one_to_many')
    assert len(matches) == 6 * len(MATCHED)
    rows = []
    for (cond, channel, ref), g in matches.groupby(['condition', 'channel', 'method_ref']):
        delta = (g.rmse - g.rmse_ref).to_numpy()
        draws = np.random.default_rng(19).choice(delta, (10000, len(delta))).mean(1)
        lo, hi = np.quantile(draws, [.025, .975])
        rows.append(dict(condition=cond, channel=channel, reference=ref, n=len(delta), change=delta.mean(), lower=lo, upper=hi))
    pd.DataFrame(rows).to_csv(OUT / 'sway_paired.csv', index=False)
    uncertainty(records)
    name = MATCHED.query("subject=='Sub017' and condition=='eyes_closed'").index[0]
    with np.load(COURSE / 'waveforms' / (name + '.npz')) as original:
        waves = records[name]['traces']
        np.testing.assert_allclose(waves['6360'][:, 0, 0], original['actual'][:, 0, 0], atol=1e-8)
        np.savez_compressed(OUT / 'traces.npz', time=original['time'], lumbar=original['personal'][:, 0, 0], half=original['personal_half95'][:, 0, 0], **waves)


def benchmarks(df):
    ref = pd.read_csv(benchmark.WORK / 'waveform_units.csv.gz', dtype={'sensor':str})
    keys = ['scope', *benchmark.CLIP, 'sensor', 'signal']
    full = df.merge(ref, on=keys, validate='one_to_one', suffixes=('', '_old'))
    assert len(full) == len(ref) == len(df), (len(full), len(ref), len(df))
    np.testing.assert_allclose(full.body, full.body_check, atol=1e-8)
    np.testing.assert_allclose(full.seconds, full.seconds_old, atol=1e-6)
    full.to_csv(OUT / 'waveforms.csv.gz', index=False)
    stats = []
    for key, g in full.groupby(['scope', 'condition', 'signal']):
        methods = ['flat', 'body', 'routed', 'state'] + (['pose2imu'] if key[0] == 'generators' else [])
        people = g.groupby('subject')[methods].median()
        idx = np.random.default_rng(benchmark.SEED).integers(len(people), size=(2000, len(people)))
        for method in methods:
            a = people[method].to_numpy()
            lo, hi = np.quantile(np.median(a[idx], axis=1), [.025, .975])
            stats.append(dict(scope=key[0], condition=key[1], signal=key[2], method=method, people=len(people), clips=g.clip_id.nunique(), median=np.median(a), lower=lo, upper=hi))
    result = pd.DataFrame(stats)
    old = pd.read_csv(benchmark.WORK / 'waveform_benchmark.csv')
    same = result.merge(old, on=['scope', 'condition', 'signal', 'method'])
    np.testing.assert_allclose(same['median'], same.rmse, atol=1e-8)
    result.to_csv(OUT / 'benchmark.csv', index=False)
    main = full.query("scope=='expanded'")
    metrics = ['rmse', 'r', 'rms', 'estimated_rms', 'state', 'body', 'routed']
    units = main.groupby(['condition', 'signal', 'sensor', 'subject'])[metrics].median().reset_index()
    by_site = units.groupby(['condition', 'signal', 'sensor'])
    by_site[metrics].median().assign(n=by_site.size()).to_csv(OUT / 'task_sites.csv')
    loss = pd.read_csv(SELECTION / 'losses.csv.gz', dtype={'sensor':str})
    paired = loss.merge(main[[*KEYS, 'body_loss', 'loss']], on=KEYS, validate='one_to_one')
    assert len(paired) == len(loss)
    np.testing.assert_allclose(paired.body, paired.body_loss, atol=1e-8)
    groups = paired.groupby(['task', 'condition', 'signal', 'subject'])[['loss', 'body', 'routed']].mean()
    tasks = groups.groupby(level=[0, 1, 2]).mean()
    tasks.to_csv(OUT / 'loss_by_task.csv')
    moving = tasks.drop('sway').groupby('signal').mean()
    print('Moving tasks', moving, 'Standing', tasks.loc['sway'], sep='\n')
    lumbar = main.query("task=='sway' and signal=='Accelerometer' and sensor=='6360'").copy()
    lumbar['error'] = abs(lumbar.estimated_rms - lumbar.rms)
    means = lumbar.groupby(['subject', 'condition'])[['aligned_r', 'error', 'rms']].mean().groupby('subject').mean().mean()
    pd.DataFrame([dict(r=means.aligned_r, amplitude_error_pct=100 * means.error / means.rms)]).to_csv(OUT / 'lumbar_amplitude.csv', index=False)


def generator_features(rows):
    ref = pd.read_csv(benchmark.WORK / 'generator_clip_features.csv')
    joint = ref.merge(pd.DataFrame(rows), on=[*benchmark.CLIP, 'measure'], how='left', validate='one_to_one')
    assert joint.clip_id.nunique() == 220
    result = []
    for i, (name, *_) in enumerate(MEASURES):
        sources = ['body', 'routed', 'vsmp', 'state'] + (['pose2imu'] if i < 5 or i >= 11 else [])
        selected = joint[joint.measure == name]
        scores = benchmark.named_metrics(selected, sources, 'common')
        result.append(scores[scores.measure == name])
    pd.concat(result).to_csv(OUT / 'generator_agreement.csv', index=False)


def features(records):
    names = ['worn', 'body', 'routed', 'tilt', 'state']
    frames = []
    for key, entry in records.items():
        old, _ = p.read(archive.OUT / 'clips' / (key + '.pkl'))
        old = old[old.method.isin(names)]
        frames.append(pd.concat([old, entry['features']], ignore_index=True)[['subject', 'clip_id', *KEY, 'method', 'value']])
    data = pd.concat(frames, ignore_index=True)
    data = archive.normalize_feature_ids(data)
    data[data.method == 'state'].to_csv(OUT / 'clip_features.csv.gz', index=False)
    atlas = p.csv(FIG / 'paper_alltracker/fig3_feature_coverage.csv').query("figure3_status=='included'")
    target = data.merge(atlas[[*KEY, 'family']], on=KEY, validate='many_to_one')
    pivot = target.pivot_table(index=['subject', 'clip_id', *KEY, 'family'], columns='method', values='value')
    paired = pivot.dropna(subset=['worn', 'body', 'routed', 'state']).groupby(level=['subject', *KEY, 'family']).mean()
    rows = []
    for group, g in paired.groupby(level=[*KEY, 'family']):
        row = dict(zip([*KEY, 'family'], group)) | dict(n=len(g))
        for method in ['body', 'routed', 'state']:
            row[method] = icc(g.worn, g[method])
            row[method + '_r'] = g.worn.corr(g[method]) if min(g.worn.std(), g[method].std()) > 0 else np.nan
        rows.append(row)
    score = pd.DataFrame(rows)
    score.to_csv(OUT / 'feature_agreement.csv', index=False)
    sway = score[score.family == 'Sway magnitude']
    original = p.csv(SELECTION / 'sway_icc.csv')
    verified = sway.merge(original, on=KEY, suffixes=('', '_old'), validate='one_to_one')
    assert len(verified) == 134
    np.testing.assert_array_equal(verified.n, verified.people)
    np.testing.assert_allclose(verified.body, verified.body_old, atol=1e-8)
    print('Sway magnitude ICC', sway.groupby('condition')[['body', 'routed', 'state']].median())
    cols = ['feature', 'condition', 'subject', 'clip_id']
    subset = data[data.feature.isin(LUMBAR)].pivot_table(index=cols, columns='method', values='value')
    pairs = subset.dropna(subset=names).groupby(level=cols[:3])[names].mean()
    pairs.to_csv(OUT / 'lumbar_pairs.csv')
    scores = []
    for (feature, condition), g in pairs.groupby(level=cols[:2]):
        scores.append(dict(feature=feature, condition=condition, n=len(g)) | {m:icc(g.worn, g[m]) for m in names[1:]})
    pd.DataFrame(scores).to_csv(OUT / 'lumbar_features.csv', index=False)


def main():
    files = pd.read_csv(OUT / 'catalog.csv').query("cohort=='evaluation'").set_index('clip_id')
    originals = catalog().set_index('clip_id')
    records = {}
    for name, row in files.iterrows():
        record = p.read(OUT / 'scores' / (name + '.pkl'))
        assert record['version'] == VERSION + row.sha256 + str(originals.at[name, 'real_sha256'])
        records[name] = record
    assert set(records) == set(FULL.index)
    standing(records)
    benchmarks(pd.DataFrame([w for item in records.values() for w in item['waves']]))
    generator_features([r for item in records.values() for r in item['outside']])
    features(records)
    receipt = {file.name:digest(file) for file in [*HERE.glob('*.py'), *OUT.glob('*.csv'), *OUT.glob('*.csv.gz')]}
    (OUT / 'checksums.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
