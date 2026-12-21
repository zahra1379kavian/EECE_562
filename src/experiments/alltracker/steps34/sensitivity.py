"""Repeat the AP renderer self-test using every saved training fold as a fixed model."""

from concurrent.futures import ProcessPoolExecutor
import json
import os

import numpy as np
import pandas as pd

from scenes import CASES
from models import RESULTS, SOURCE, adapt, estimate, fold_for, matrices, rmse, score_band
from render_scores import harmonic


def evaluate_fold(person):
    fold = fold_for(person)
    rows = []
    for folder, mm, hz in CASES:
        scene = json.loads((folder / 'scene.json').read_text())
        with np.load(RESULTS / (folder.name + '.npz')) as data:
            keep, video = data['keep'], data['tracks']
            target = data['target'][keep, 0]
            t = data['time'][keep]
        clip = dict(video=video[:, None], geometry=np.array(scene['geometry']), pixel=np.array([scene['metres_per_pixel']]))
        params = matrices(clip, adapt(clip, fold))
        state = estimate(clip, params)
        prediction, half, _ = score_band(*state, params[3][-2], params[4][-2])
        gain = abs(harmonic(t, prediction[keep], hz) / harmonic(t, target, hz)) if mm else np.nan
        error = prediction[keep] - target
        rows.append(dict(scene=folder.name, fold=person, mm=mm, hz=hz, gain=gain, rmse=rmse(error), coverage=np.mean(abs(error) <= half[keep])))
    return rows


def main():
    people = sorted(p.stem for p in (SOURCE / 'folds').glob('*.json'))
    assert len(people) == 34
    with ProcessPoolExecutor(int(os.environ.get('WORKERS', 10))) as pool:
        table = pd.DataFrame([row for group in pool.map(evaluate_fold, people) for row in group])
    table.to_csv(RESULTS / 'rendered_folds.csv', index=False)
    ref = pd.read_csv(RESULTS / 'rendered.csv').query("method=='personal' and channel=='acc'")
    fields = ['gain', 'rmse', 'coverage']
    np.testing.assert_allclose(table.query("fold=='Sub001'")[fields], ref[fields], atol=1e-9)
    stats = table.groupby(['mm', 'hz'])[fields].quantile([.25, .5, .75])
    stats.index.names = ['mm', 'hz', 'quantile']
    stats.to_csv(RESULTS / 'rendered_quartiles.csv')
    print(stats.xs(.50, level='quantile').round(4).to_string())


if __name__ == '__main__':
    main()
