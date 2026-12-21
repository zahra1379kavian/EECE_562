"""Summarize predicted and measured agreement with paired bootstrap and randomized timing controls."""

import numpy as np
import pandas as pd

from models import RESULTS, SEED
from spectra import BANDS, HZ

BOOT = 10000
SCRAMBLES = 2000
KEYS = ['condition', 'channel', 'method']


def summarize(power, randomized, weights):
    # Normalize each person's spectra by their own IMU power before pooling across people.
    c = (power['real'] + 1j * power['imag']) / power['imu']
    ratio = power['pred'] / power['imu']
    expected = 1 - power['posterior'] / power['prior']
    actual = abs(c.mean()) ** 2 / ratio.mean()
    chance = abs((randomized / power['imu']).mean(1)) ** 2 / ratio.mean()
    obs_draw = abs(weights @ c) ** 2 / (weights @ ratio)
    exp_draw = weights @ expected
    stats = dict(n=len(c), expected=expected.mean(), actual=actual, gap=abs(expected.mean() - actual), signed_gap=expected.mean() - actual)
    stats.update(phase_deg=np.angle(c.mean(), deg=True), amplitude_ratio=np.median(np.sqrt(ratio)), chance=chance.mean(), chance95=np.quantile(chance, .95))
    stats.update(pooled_actual=abs((c * power['imu']).sum()) ** 2 / (power['pred'].sum() * power['imu'].sum()), pooled_expected=1 - power['posterior'].sum() / power['prior'].sum())
    stats.update(error_efficiency=1 - (power['error'] / power['imu']).mean(), equal_coherency=abs((c / np.sqrt(ratio)).mean()) ** 2)
    for key, draw in [('expected', exp_draw), ('actual', obs_draw), ('signed_gap', exp_draw - obs_draw)]:
        stats[key + '_lo'], stats[key + '_hi'] = np.quantile(draw, [.025, .975])
    stats['floor_of_posterior'] = np.mean(power['hidden_floor'] / power['posterior'])
    stats['floor_of_error'] = np.median(power['hidden_floor'] / power['error'])
    for label in ['bend', 'raw_bend']:
        fraction = 1 - power[label + '_error'] / power['error']
        stats[label + '_share'] = np.median(power[label + '_power'] / power['error'])
        stats[label + '_reduction'] = np.median(fraction)
        stats[label + '_improved'] = np.mean(fraction > 0)
        stats[label + '_pooled_reduction'] = 1 - power[label + '_error'].sum() / power['error'].sum()
    return stats, exp_draw - obs_draw


def analyze(data):
    frequencies, bands, people, decisions, timing = [], [], [], [], []
    for group, table in data.groupby(KEYS, sort=True):
        meta = dict(zip(KEYS, group))
        n = table.subject.nunique()
        assert n == (31 if meta['condition'] == 'eyes_closed' else 32)
        rng = np.random.default_rng(SEED + n)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOT) / n
        table = table.sort_values(['subject', 'hz'])
        np.testing.assert_allclose(table.hz, np.tile(HZ, n))
        columns = table.columns[table.columns.get_loc('prior'):]
        powers = {col: table[col].to_numpy().reshape(n, -1) for col in columns}
        assert np.isfinite(table[columns]).all().all()
        # One phase per participant and frequency, shared by every window in a recording.
        phases = rng.uniform(-np.pi, np.pi, (SCRAMBLES, n, len(HZ)))
        randomized = np.exp(1j * phases) * (powers['real'] + 1j * powers['imag'])
        null = abs((randomized / powers['imu']).mean(1)) ** 2 / (powers['pred'] / powers['imu']).mean(0)
        threshold = np.quantile(null.max(1), .95)
        passed = []
        for j, hz in enumerate(HZ):
            block = {col: values[:, j] for col, values in powers.items()}
            stats, _ = summarize(block, randomized[:, :, j], weights)
            passed.append(stats['actual'] > threshold)
            frequencies.append(meta | dict(hz=hz, max_chance95=threshold, above_max_control=passed[-1]) | stats)
        run = int(np.cumprod(passed).sum())
        limit = HZ[run - 1] if run else np.nan
        timing.append(meta | dict(max_chance95=threshold, initial_run_end_hz=limit, other_bins_above=sum(passed) - run))
        diffs, bootdiffs = [], []
        for name, start, stop in BANDS + [('0.1–3.5', 1, 36)]:
            use = slice(start - 1, stop - 1)
            block = {col: values[:, use].sum(1) for col, values in powers.items()}
            stats, boot = summarize(block, randomized[:, :, use].sum(2), weights)
            part = pd.DataFrame(meta | dict(band=name, subject=table.subject.unique()) | block)
            part['expected'] = 1 - part.posterior / part.prior
            part['model_bend_share'] = part.hidden_floor / part.posterior
            part['imu_bend_share'] = part.bend_power / part.error
            part['bend_reduction'] = 1 - part.bend_error / part.error
            part['raw_bend_reduction'] = 1 - part.raw_bend_error / part.error
            people.append(part)
            if name != '0.1–3.5':
                diffs.append(stats['gap'])
                bootdiffs.append(abs(boot))
            draws = rng.integers(n, size=(BOOT, n))
            for key in ['imu_bend_share', 'bend_reduction', 'raw_bend_reduction']:
                values = np.median(part[key].to_numpy()[draws], axis=1)
                stats[key + '_lo'], stats[key + '_hi'] = np.quantile(values, [.025, .975])
            bands.append(meta | dict(band=name) | stats)
        largest = max(diffs)
        lo, hi = np.quantile(np.max(bootdiffs, axis=0), [.025, .975])
        decisions.append(meta | dict(largest_gap=largest, band=BANDS[np.argmax(diffs)][0], lower=lo, upper=hi, main=largest <= .15, acceptable=largest <= .20))
    pd.DataFrame(frequencies).to_csv(RESULTS / 'frequency.csv', index=False)
    pd.DataFrame(bands).to_csv(RESULTS / 'bands.csv', index=False)
    pd.concat(people).to_csv(RESULTS / 'participant_bands.csv', index=False)
    pd.DataFrame(decisions).to_csv(RESULTS / 'decisions.csv', index=False)
    pd.DataFrame(timing).to_csv(RESULTS / 'timing.csv', index=False)
    print(pd.DataFrame(decisions).round(4).to_string(index=False))
    primary = pd.DataFrame(bands).query("condition=='eyes_closed' and channel=='acc' and method!='correlated'")
    print(primary.set_index(['method', 'band']).drop(columns=['condition', 'channel']).round(4).T.to_string())


if __name__ == '__main__':
    analyze(pd.read_csv(RESULTS / 'spectra.csv'))
