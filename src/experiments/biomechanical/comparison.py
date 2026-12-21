"""Score both archived methods on identical time windows, with no axis or lag fitting."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.fft import dct, idct
from scipy.signal import butter, sosfiltfilt

from evaluate import MATCHED, COURSE, metrics
from inputs import OUT, SHARED, WORKERS, SITES, archive, catalog, p, digest


def matched(row):
    name = row['clip_id']
    trials = [p.original(row, 'real')]
    for key in ['bayes', 'independent']:
        assert digest(row[key]) == row[key + '_hash']
        trial = p.load_paired_clip(row, row[key])
        np.testing.assert_array_equal(trial['time_us'], trials[0]['time_us'])
        trials.append(trial)
    t, fs = trials[0]['video_t'], trials[0]['fs']
    with np.load(COURSE / 'inputs' / (name + '.npz')) as f:
        grid = f['time']
    old = p.read(SHARED / 'scores' / (name + '.pkl'))['traces']
    sos = butter(8, 10., fs=fs, output='sos')
    f = np.arange(len(grid)) * 15 / len(grid)
    use = (f >= .1) & (f <= 3.5)
    rows = []
    for s in SITES:
        sites = [x['sensors'][s] for x in trials]
        values = np.stack([np.column_stack([site['values'][signal] for signal in archive.SIGNALS]) for site in sites], 1).astype(float)
        valid = np.logical_and.reduce([x['valid'] & site['valid'] for x, site in zip(trials, sites)])
        sl = p.longest(valid & np.isfinite(values).all((1, 2)))
        assert t[sl][0] <= grid[0] and t[sl][-1] >= grid[-1]
        waves = p.interp(grid, t[sl], sosfiltfilt(sos, values[sl], axis=0))
        waves -= waves.mean(0)
        filtered = idct(dct(waves, axis=0, norm='ortho') * use[:, None, None], axis=0, norm='ortho')
        np.testing.assert_allclose(filtered[:, [0, 2]], old[s][:, [0, 2]], atol=1e-8, rtol=0)
        for c, cols in [('Accelerometer', slice(3)), ('Gyroscope', slice(3, 6)), ('Lumbar AP', 0)]:
            if c == 'Lumbar AP' and s != '6360':
                continue
            y, x, z = filtered[:, :, cols].swapaxes(0, 1)
            rows.append(dict(clip_id=name, subject=row['subject'], condition=row['condition'], sensor=s, signal=c, bayes=metrics(x, y)['rmse'], independent=metrics(z, y)['rmse']))
    return rows


def main():
    meta = catalog().query("clip_id in @MATCHED.index")
    for key, root in [('bayes', OUT), ('independent', SHARED)]:
        df = pd.read_csv(root / 'catalog.csv')
        cols = df[['clip_id','virtual_imu','sha256']].rename(columns={'virtual_imu':key,'sha256':key + '_hash'})
        meta = meta.merge(cols, on='clip_id', validate='one_to_one')
    assert len(meta) == 63
    with ProcessPoolExecutor(WORKERS) as pool:
        standing = pd.DataFrame([item for batch in pool.map(matched, meta.to_dict('records')) for item in batch])
    assert len(standing) == 63 * 31
    keys = ['clip_id','subject','condition','sensor','signal']
    def read(root):
        df = pd.read_csv(root / 'waveforms.csv.gz', dtype={'sensor':str}).query("scope=='expanded' and task!='sway'")
        return df[keys + ['seconds','rmse','rms','body_check']]
    both = read(OUT).merge(read(SHARED), on=keys, suffixes=('', '_other'), validate='one_to_one')
    assert len(both) == 930 * 30
    for col in ['seconds','rms','body_check']:
        np.testing.assert_allclose(both[col], both[col + '_other'], rtol=0, atol=1e-8)
    moving = both[keys].assign(bayes=both.rmse, independent=both.rmse_other)
    df = pd.concat([standing, moving], ignore_index=True)
    df.to_csv(OUT / 'comparison_clips.csv.gz', index=False)
    unit = df.groupby(['condition','signal','subject'])[['bayes','independent']].median()
    unit.to_csv(OUT / 'comparison_people.csv')
    results = []
    for (cond, signal), g in unit.groupby(level=[0, 1]):
        delta = (g.bayes - g.independent).to_numpy()
        draws = np.random.default_rng(4112).choice(delta, size=(10000, len(g)))
        lo, hi = np.quantile(np.median(draws, axis=1), [.025, .975])
        results.append(dict(condition=cond, signal=signal, people=len(g), bayes=g.bayes.median(), independent=g.independent.median(), change=np.median(delta), lower=lo, upper=hi))
    table = pd.DataFrame(results)
    table.to_csv(OUT / 'comparison.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
