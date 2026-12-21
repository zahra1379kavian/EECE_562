"""Feature changes, participant-level agreement and tracking coverage for the appendix."""
import numpy as np
import pandas as pd

from evaluate import COURSE, MATCHED, benchmark
from inputs import OUT, SITES, p
from results import MEASURES, icc


def task_changes():
    subsets = []
    data = pd.read_csv(OUT / 'clip_features.csv.gz', keep_default_na=False)
    for label, task, condition, feature, side in MEASURES:
        frame = data[(data.task == task) & (data.condition == condition) & (data.feature == feature) & (data.side == side)]
        if feature in ('stride_time', 'gait_speed'):
            frame = frame[frame.measure == 'mean']
        block = frame.groupby('clip_id').value.mean().rename('state').reset_index()
        subsets.append(block.assign(measure=label))
    ref = pd.read_csv(benchmark.WORK / 'ablation_clip_features.csv')
    pairs = ref.merge(pd.concat(subsets), on=['clip_id', 'measure'], validate='one_to_one')
    result = benchmark.named_metrics(pairs, ['body', 'state'], 'common')
    result.to_csv(OUT / 'paired_features.csv', index=False)


def ap_agreement():
    rows = []
    for name, item in MATCHED.iterrows():
        with np.load(COURSE / 'waveforms' / (name + '.npz')) as f:
            series = {k:f[k][:, 0, 0] for k in ['actual', 'gain', 'personal']}
        series['state'] = p.read(OUT / 'scores' / (name + '.pkl'))['traces']['6360'][:, 2, 0]
        power = {k:np.mean(x**2) for k, x in series.items()}
        for metric in ['RMS', 'Power']:
            values = power if metric == 'Power' else {k:np.sqrt(v) for k, v in power.items()}
            rows.append(dict(subject=item.subject, condition=item.condition, metric=metric) | values)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'ap_values.csv', index=False)
    scores = []
    for (cond, metric), g in frame.groupby(['condition', 'metric']):
        for key in ['gain', 'personal', 'state']:
            error = g[key] - g.actual
            scores.append(dict(condition=cond, metric=metric, method=key, n=len(g), icc=icc(g.actual, g[key]), mae=abs(error).mean(), bias=error.mean(), sd=error.std()))
    pd.DataFrame(scores).to_csv(OUT / 'ap_agreement.csv', index=False)


def coverage():
    data = pd.read_csv(OUT / 'inputs.csv')
    main = data[data.cohort == 'evaluation'].copy()
    main['unsupported'] = main[SITES].eq(0).sum(1)
    by_task = main.groupby('condition').agg(people=('subject', 'nunique'), clips=('clip_id', 'nunique'), views=('views', 'sum'), usable=('projections', 'sum'), unsupported=('unsupported', 'sum'))
    by_task['development'] = data.query("cohort=='development'").groupby('condition').subject.nunique()
    scores = pd.read_csv(OUT / 'waveforms.csv.gz').query("scope=='expanded'")
    by_task['scored'] = scores.groupby('condition').clip_id.nunique()
    by_task.to_csv(OUT / 'coverage.csv')
    assert by_task.clips.sum() == 1000 and by_task.scored.sum() == 999


if __name__ == '__main__':
    task_changes()
    ap_agreement()
    coverage()
