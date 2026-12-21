"""Freeze two sets of smoother hyperparameters using only the five development participants."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json

import numpy as np
import pandas as pd

from inputs import OUT, WORKERS, SITES, archive, catalog, p, load_video
from motion_model import reconstruct

SWAY = [dict(rate=r, pixels=pixel, noise=sd) for r, pixel, sd in product([1.5, 3., 5.], [.12, .5], [.007, .03, .12])]
MOVING = [dict(rate=r, root_rate=root, pixels=pixel) for r, root, pixel in product([3., 6., 10.], [2., 4., 7.], [3., 12.])]
OPTIONS = dict(sway=SWAY, moving=MOVING)


def regime(task):
    return 'sway' if task == 'sway' else 'moving'


def dev_scores(row):
    assert row['cohort'] == 'development'
    data = load_video(row)
    worn = p.original(row, 'real')
    np.testing.assert_allclose(data['t'], worn['video_t'], atol=1e-7, rtol=0)
    group = regime(row['task'])
    scores = []
    for index, settings in enumerate(OPTIONS[group]):
        sensors, details = reconstruct(data, settings)
        assert not details
        for s in SITES:
            if s not in worn['sensors']:
                continue
            ref = worn['sensors'][s]
            for channel in archive.SIGNALS:
                x = np.stack([ref['values'][channel], sensors[s][channel]], 1)
                sl = p.longest(worn['valid'] & ref['valid'] & np.isfinite(x).all((1, 2)))
                if sl.stop - sl.start < 2.5 * worn['fs']:
                    continue
                y, z = p.band(x[sl], worn['fs'], .1, 3.5 if group == 'sway' else 6.).transpose(1, 0, 2)
                loss = np.sqrt(np.mean((z - y)**2) / max(np.mean(y**2), 1e-12))
                scores.append(dict(regime=group, task=row['task'], subject=row['subject'], clip_id=row['clip_id'], sensor=s, channel=channel, option=index, loss=loss))
    return scores


def main():
    rows = catalog().query("cohort=='development'")
    assert rows.subject.nunique() == 5 and len(rows) == 40
    with ProcessPoolExecutor(WORKERS) as pool:
        df = pd.DataFrame([item for batch in pool.map(dev_scores, rows.to_dict('records')) for item in batch])
    assert np.isfinite(df.loss).all()
    df.to_csv(OUT / 'development.csv.gz', index=False)
    people = df.groupby(['regime', 'option', 'task', 'subject', 'sensor', 'channel']).loss.mean()
    task = people.groupby(level=['regime', 'option', 'task', 'subject']).median().groupby(level=['regime', 'option', 'task']).mean()
    loss = task.groupby(level=['regime', 'option']).mean()
    loss.to_csv(OUT / 'candidates.csv')
    best = {group:options[int(loss[group].idxmin())] for group, options in OPTIONS.items()}
    results = dict(development=sorted(rows.subject.unique()), candidates=OPTIONS, selected=best)
    (OUT / 'settings.json').write_text(json.dumps(results, indent=2) + '\n')
    print(loss, best)


if __name__ == '__main__':
    main()
