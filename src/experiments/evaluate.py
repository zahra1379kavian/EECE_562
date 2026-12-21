"""Score both steps on matched participants, windows and bands, with participant-level resampling."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from fit import fingerprint, load_clips
from predict import BANDS, CHANNELS, baselines, predict
from prepare import HERE, RESULTS

STEP1 = ['zero', 'frozen', 'tilt', 'gain']
STEP2 = ['gain', 'butter', 'white', 'correlated', 'scale', 'personal', 'forward']
GROUP = ['condition', 'channel', 'band']
DATA = []
SEED = 19


def gain_stats(clips):
    stats = {}
    for c in clips:
        x = c['base']['tilt'][:, 0, 0]
        y = c['base']['actual'][:, 0, 0]
        stats.setdefault(c['subject'], []).append([np.mean(x * y), np.mean(x * x)])
    return {person: np.mean(values, axis=0) for person, values in stats.items()}


def calibration(training):
    stats = gain_stats(training)
    xy, xx = np.sum(list(stats.values()), axis=0)
    gain = max(0., xy / xx)
    widths = {}
    # Cross-fit the rival inside the outer fold. Give each person equal weight in the quantile.
    for condition in sorted({c['condition'] for c in training}):
        train = [c for c in training if c['condition'] == condition]
        weights = np.concatenate([np.full(len(c['time']), 1 / len(c['time'])) for c in train])
        for method in ('gain', 'butter'):
            errors = []
            for c in train:
                a, b = stats[c['subject']]
                g = max(0., (xy - a) / (xx - b))
                prediction = c['base']['tilt' if method == 'gain' else 'butter'] * g
                errors.append(abs(c['base']['actual'] - prediction))
            absolute = np.concatenate(errors)
            order = absolute.argsort(axis=0)
            cumulative = weights[order].cumsum(axis=0)
            index = (cumulative >= .95 * len(train)).argmax(axis=0)
            sorted_errors = np.take_along_axis(absolute, order, axis=0)
            widths[condition, method] = np.take_along_axis(sorted_errors, index[None], axis=0)[0]
    return gain, widths


def score(clip, method, estimate, half=None):
    actual = clip['base']['actual']
    assert np.isfinite(estimate).all() and np.isfinite(actual).all()
    if half is not None:
        half = np.broadcast_to(half, actual.shape)
        assert np.isfinite(half).all() and (half > 0).all()
    rows = []
    for b, band in enumerate(BANDS):
        for i, channel in enumerate(CHANNELS):
            y, x = actual[:, b, i], estimate[:, b, i]
            error = abs(y - x)
            r = np.corrcoef(y, x)[0, 1] if x.std() > 1e-12 and y.std() > 1e-12 else np.nan
            row = {k: clip[k] for k in ['subject', 'condition', 'clip_id', 'samples']}
            row.update(method=method, channel=channel, band=band, rmse=np.sqrt(np.mean(error ** 2)), correlation=r)
            if half is not None:
                w = half[:, b, i]
                row.update(coverage=np.mean(error <= w), width=2 * w.mean(), interval_score=np.mean(2 * w + 40 * np.maximum(error - w, 0.)))
            rows.append(row)
    return rows


def score_subject(job):
    subject, fits = job
    training = [c for c in DATA if c['subject'] != subject]
    assert fits is None or set(fits['training']) == {c['subject'] for c in training}
    gain, widths = calibration(training)
    scores = []
    for clip in DATA:
        if clip['subject'] != subject:
            continue
        base = clip['base']
        waves = dict(time=clip['time'], actual=base['actual'], frozen=base['frozen'], tilt=base['tilt'])
        estimates = dict(zero=np.zeros_like(base['actual']), frozen=base['frozen'], tilt=base['tilt'], gain=gain * base['tilt'], butter=gain * base['butter'])
        for method, estimate in estimates.items():
            half = widths.get((clip['condition'], method))
            scores.extend(score(clip, method, estimate, half))
            if half is not None:
                waves[method], waves[method + '_half95'] = estimate, np.broadcast_to(half, estimate.shape)
        if fits is None:
            continue
        for method, estimate, half in predict(clip['video'], clip['pixel'], clip['geometry'], fits):
            scores.extend(score(clip, method, estimate, half))
            waves[method], waves[method + '_half95'] = estimate, half
        np.savez_compressed(RESULTS / 'waveforms' / (clip['clip_id'] + '.npz'), bands=BANDS, channels=CHANNELS, **waves)
    return scores, dict(subject=subject, gain=gain, training_people=len({c['subject'] for c in training}))


def participant_ci(values, rng):
    samples = np.asarray(values)
    boot = rng.choice(samples, (10000, len(samples)), replace=True).mean(axis=1)
    return np.quantile(boot, [.025, .975])


def summarize(table, step1_only):
    rng = np.random.default_rng(SEED)
    methods = set(STEP1 + ['butter'] if step1_only else STEP1 + STEP2)
    counts = pd.read_csv(RESULTS / 'coverage.csv').groupby('condition').size()
    summary, changes = [], []
    for key, subset in table.groupby(GROUP, sort=False):
        meta = dict(zip(GROUP, key))
        pivot = subset.pivot(index='subject', columns='method', values='rmse')
        scores = subset.pivot(index='subject', columns='method', values='interval_score')
        assert pivot.notna().all().all() and set(pivot) == methods
        for method, data in subset.groupby('method', sort=False):
            row = meta | dict(method=method, scored=len(data), eligible=counts[key[0]], median_rmse=data.rmse.median(), mean_rmse=data.rmse.mean())
            row.update(median_r=data.correlation.median() if data.correlation.notna().any() else np.nan)
            if data.coverage.notna().any():
                lo, hi = participant_ci(data.coverage, rng)
                row.update(coverage=data.coverage.mean(), coverage_lower=lo, coverage_upper=hi, width=data.width.mean(), interval_score=data.interval_score.mean())
            summary.append(row)
            refs = ['zero', 'gain']
            if method in STEP2[2:]:
                refs.append(STEP2[STEP2.index(method) - 1])
            for ref in refs:
                if ref == method:
                    continue
                for metric, frame in [('rmse', pivot), ('interval_score', scores)]:
                    if frame[[method, ref]].isna().any().any():
                        continue
                    diff = frame[method] - frame[ref]
                    lo, hi = participant_ci(diff, rng)
                    changes.append(meta | dict(method=method, reference=ref, metric=metric, n=len(diff), mean_change=diff.mean(), lower=lo, upper=hi))
    summary, changes = pd.DataFrame(summary), pd.DataFrame(changes)
    if not step1_only:
        changes.to_csv(RESULTS / 'paired_bootstrap.csv', index=False)
    primary = (summary.condition == 'eyes_closed') & (summary.channel == 'acc') & (summary.band == BANDS[0])
    for name, methods in [('step1', STEP1), ('step2', STEP2)]:
        out = summary[summary.method.isin(methods)]
        if name == 'step1':
            out = out[GROUP + ['method', 'scored', 'eligible', 'median_rmse', 'mean_rmse', 'median_r']]
        out.to_csv(RESULTS / (name + '.csv'), index=False)
        print(out.loc[primary].round(5).to_string(index=False))
        if step1_only:
            return
    decisions = []
    for row in summary[primary & summary.method.isin(STEP2)].itertuples():
        refs = changes.query("condition == 'eyes_closed' and channel == 'acc' and band == @row.band and method == @row.method")
        accuracy = refs.query("reference in ['gain', 'zero'] and metric == 'rmse'")
        lower_error = len(accuracy) == 2 and (accuracy.upper < 0).all()
        if row.method == 'gain':
            continue
        delta = refs.query("reference == 'gain' and metric == 'interval_score'").mean_change.item()
        main = .90 <= row.coverage <= .98 and delta < 0
        acceptable = .85 <= row.coverage <= .99 and delta < 0
        decisions.append(dict(method=row.method, coverage=row.coverage, score_change_vs_gain=delta, main=main, acceptable=acceptable, lower_error_vs_both=lower_error))
    pd.DataFrame(decisions).to_csv(RESULTS / 'decision.csv', index=False)


def main(workers, step1_only):
    stamp, _ = fingerprint()
    (RESULTS / 'waveforms').mkdir(exist_ok=True)
    DATA.extend(load_clips())
    for clip in DATA:
        clip['base'] = baselines(clip)
    jobs = []
    for subject in sorted({c['subject'] for c in DATA}):
        if step1_only:
            jobs.append((subject, None))
            continue
        fits = json.loads((RESULTS / 'folds' / (subject + '.json')).read_text())
        assert fits['stamp'] == stamp and subject == fits['subject']
        jobs.append((subject, fits))
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(score_subject, jobs))
    table = pd.DataFrame([row for scores, _ in results for row in scores])
    if not step1_only:
        table.to_csv(RESULTS / 'clips.csv', index=False)
    pd.DataFrame([info for _, info in results]).to_csv(RESULTS / 'gains.csv', index=False)
    summarize(table, step1_only)
    if step1_only:
        return
    hashes = {file: sha256((HERE / file).read_bytes()).hexdigest() for file in ('evaluate.py', 'predict.py')}
    settings = dict(stamp=stamp, bands=BANDS, bootstrap_seed=SEED, bootstrap_repetitions=10000, sha256=hashes)
    (RESULTS / 'evaluation.json').write_text(json.dumps(settings, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--step1-only', action='store_true')
    args = parser.parse_args()
    main(args.workers, args.step1_only)
