"""Fit and evaluate the joint state-space model of PLAN.md.

Stages (run in order):
  prepare      Inputs for every sway clip (joint_data.prepare) -> prepared.pkl and coverage tables.
  feasibility  Five development participants: sensor axes, camera–IMU timing, recorded accelerometer sign,
               lumbar–sternum bend versus gyro noise, and dry-run likelihood fits. Writes frozen_settings.json
               with the code hashes; the main stage refuses to run if the code changed or a check failed.
  main         Main group: pooled fits (multi-start), leave-one-participant-out fits of A, B, C and the two
               single-difference refits of C, video-only predictions, primary and secondary outcomes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path
import pickle
import socket
import time
from types import SimpleNamespace
import zlib

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import torch

import joint_data as jd
import joint_model as jm

pilot = jd.pilot
HERE = Path(__file__).resolve().parent
CODE = [HERE / name for name in ['joint_model.py', 'joint_data.py', 'run_joint_model.py']]
BETA_STARTS = [(0., 0.), (-1., -.2), (.5, .5)]
MAIN_VARIANTS = ['A', 'B', 'C', 'C_hip_only', 'C_knee_only']
COMPARISONS = [('C', 'B'), ('C', 'baseline'), ('B', 'A'), ('C', 'C_random_phase'), ('B', 'zero_line'), ('C', 'zero_line')]
STATE = {}


def hashes():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in CODE}


def jobs():
    clips = pilot.catalog().query("task == 'sway'").sort_values(['cohort', 'subject', 'condition'])
    stage_0 = pd.read_csv(pilot.RUN / 'manifest.csv')
    stage_0 = {k: tuple(SimpleNamespace(**r) for r in g.to_dict('records')) for k, g in stage_0[stage_0.status.eq('ready')].groupby('clip_id')}
    archived = pd.read_csv(jd.STANDING)
    archived = {k: tuple(SimpleNamespace(**r) for r in g.to_dict('records')) for k, g in archived[archived.status.eq('ready')].groupby(['subject', 'condition'])}
    return [(r, stage_0.get(r['clip_id'], ()), archived.get((r['subject'], r['condition']), ())) for r in clips.to_dict('records')]


def prepare_stage(output, workers):
    with ProcessPoolExecutor(workers) as pool:
        prepared = list(pool.map(jd.prepare, jobs()))
    coverage = pd.DataFrame([{k: v for k, v in meta.items() if k not in ('views', 'camera_coverage')} | dict(status=status) for meta, status, _ in prepared])
    coverage.to_csv(output / 'coverage.csv', index=False)
    views = [v for meta, _, clip in prepared for v in (clip['views'] if clip else meta.get('views', []))]
    pd.DataFrame(views).to_csv(output / 'view_decisions.csv', index=False)
    pd.DataFrame([r for _, _, clip in prepared if clip for r in clip['cross_view']]).to_csv(output / 'cross_view.csv', index=False)
    clips = [clip for _, _, clip in prepared if clip]
    with open(output / 'prepared.pkl', 'wb') as f:
        pickle.dump(clips, f)
    print(coverage.groupby(['cohort', 'condition', 'status']).size().to_string(), flush=True)


def load(output, cohort):
    with open(output / 'prepared.pkl', 'rb') as f:
        return [c for c in pickle.load(f) if c['meta']['cohort'] == cohort]


def fill(x):
    good = np.isfinite(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(good), x[good]) if good.sum() > 2 else np.full_like(x, np.nan)


def rate(x, hz):
    out = savgol_filter(fill(x), 15, 3, deriv=1, delta=1 / hz) if np.isfinite(x).sum() > 15 else np.full_like(x, np.nan)
    out[~np.isfinite(x)] = np.nan
    return out


def camera_angles(clip):
    shin, thigh, patch, span, _, _ = clip['geometry']
    Y = clip['Y']
    s = Y[:, 0] / patch
    t = (Y[:, 1] - shin * s) / thigh
    m = (Y[:, 2] - Y[:, 1]) / span
    return dict(shin=s, thigh=t, trunk=m)


def corr(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[good], b[good])[0, 1]) if good.sum() > 30 and np.std(a[good]) > 0 and np.std(b[good]) > 0 else np.nan


def best_lag(a, b, hz, limit=.5):
    lags = np.arange(-int(limit * hz), int(limit * hz) + 1)
    values = [corr(a[max(0, -k):len(a) - max(0, k)], b[max(0, k):len(b) - max(0, -k)]) for k in lags]
    i = int(np.nanargmax(values))
    return lags[i] / hz, values[i]


def feasibility_stage(output, workers):
    hz = jd.SETTINGS['model_hz']
    clips = load(output, 'development')
    rows = []
    for clip in clips:
        angles = camera_angles(clip)
        rates = {k: rate(v, hz) for k, v in angles.items()}
        leg = jd.LEGS[clip['meta']['side']]
        row = dict(clip['meta'])
        for label, camera, sensor in [('shin', 'shin', leg['shin']), ('thigh', 'thigh', leg['thigh']), ('sternum', 'trunk', pilot.CHEST), ('lumbar', 'trunk', pilot.LUMBAR)]:
            gyro = clip['gyro_axes'][sensor]
            values = [corr(rates[camera], gyro[:, k]) for k in range(3)]
            row.update({f'{label}_axis_r{k}': v for k, v in enumerate(values)})
            row[f'{label}_pitch_axis_ok'] = bool(np.nanargmax(np.abs(values)) == 1 and values[1] > 0)
            row[f'{label}_lag_s'], row[f'{label}_lag_r'] = best_lag(rates[camera], gyro[:, 1], hz)
        tilt = np.cumsum(fill(clip['Y'][:, 4])) / hz
        tilt = jd.highpass(tilt, hz) if np.isfinite(tilt).all() else tilt
        row['recorded_sign_r'] = corr(pilot.lowpass(fill(clip['Y'][:, 3]), hz, .5), -jm.GRAVITY * pilot.lowpass(tilt, hz, .5))
        noise = np.hypot(clip['noise']['lumbar'][1], clip['noise']['sternum'][1])
        row.update(bend_sd=clip['noise']['bend_sd'], bend_noise_sd=noise, bend_to_noise=clip['noise']['bend_sd'] / noise)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(output / 'feasibility_clips.csv', index=False)
    axis_ok = table[[c for c in table if c.endswith('_pitch_axis_ok')]].to_numpy().mean()
    lags = table[[c for c in table if c.endswith('_lag_s')]].abs()
    checks = dict(
        pitch_axis_fraction=float(axis_ok), pitch_axis_pass=bool(axis_ok >= .8),
        median_abs_lag_s=float(np.nanmedian(lags.to_numpy())), timing_pass=bool(np.nanmedian(lags.to_numpy()) <= .2),
        recorded_sign_positive_fraction=float((table.recorded_sign_r > 0).mean()), recorded_sign_pass=bool((table.recorded_sign_r > 0).mean() >= .8),
        median_bend_to_noise=float(table.bend_to_noise.median()), bend_above_noise_pass=bool(table.bend_to_noise.median() >= 3))
    data = jm.batch(clips)
    fits = {}
    for variant in ['A', 'B', 'C']:
        start = time.time()
        theta, info = fit_multistart(data, variant, fits.get('A', (jm.START,))[0])
        fits[variant] = (theta, info | dict(seconds=round(time.time() - start, 1)))
    checks['dry_run_fits'] = {v: dict(info, beta=theta[16:18].tolist(), rate_hz=(np.exp(theta[:4]) / 2 / np.pi).tolist(), sd_rad=np.exp(theta[4:8]).tolist(), noise=np.exp(theta[8:16]).tolist()) for v, (theta, info) in fits.items()}
    checks['fits_pass'] = bool(all(np.isfinite(info['negative_log_likelihood']) for _, info in fits.values()))
    checks['all_pass'] = all(v for k, v in checks.items() if k.endswith('_pass'))
    frozen = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), host=socket.gethostname(), settings=jd.SETTINGS, start=jm.START.tolist(), beta_starts=BETA_STARTS,
                  variants={k: dict(v, channels=list(v['channels'])) for k, v in jm.VARIANTS.items()}, sha256=hashes(), feasibility=checks)
    (output / 'frozen_settings.json').write_text(json.dumps(frozen, indent=2, default=float) + '\n')
    print(json.dumps({k: v for k, v in checks.items() if k != 'dry_run_fits'}, indent=1), flush=True)
    for v, (theta, info) in fits.items():
        print(v, 'beta', np.round(theta[16:18], 3), 'NLL', round(info['negative_log_likelihood'], 1), 'evals', info['evaluations'], 's', info['seconds'], flush=True)


def fit_multistart(data, variant, base):
    """Variants with bend coefficients start from each entry of BETA_STARTS; the best likelihood wins."""
    starts = [np.asarray(base, float)]
    if any(jm.VARIANTS[variant]['beta']):
        starts = []
        for beta in BETA_STARTS:
            s = np.asarray(base, float).copy()
            s[16:18] = beta
            starts.append(s)
    results = [jm.fit(data, variant, s) for s in starts]
    best = min(range(len(results)), key=lambda i: results[i][1]['negative_log_likelihood'])
    theta, info = results[best]
    return theta, info | dict(start_negative_log_likelihoods=[r[1]['negative_log_likelihood'] for r in results], chosen_start=best)


def numerical_covariance(theta, data, variant, step=1e-4):
    free = np.flatnonzero(jm.free_parameters(variant))

    def gradient(values):
        t = torch.tensor(values, requires_grad=True)
        (-jm.log_likelihood(t, data, variant)).backward()
        return t.grad.numpy()[free]

    hessian = np.zeros((len(free), len(free)))
    for j, k in enumerate(free):
        e = np.zeros(len(theta))
        e[k] = step
        hessian[:, j] = (gradient(theta + e) - gradient(theta - e)) / (2 * step)
    hessian = .5 * (hessian + hessian.T)
    return [jm.NAMES[k] for k in free], np.linalg.pinv(hessian)


def scoring_series(clip, series):
    s = clip['scoring']
    return pilot.centered(np.interp(s['times'], clip['grid'], series)[:, None], s['fs'])[:, 0]


def predict(theta, clip, variant, shift='nominal'):
    camera, scale2 = clip['camera_shifts'][shift]
    used = dict(clip, Y=np.column_stack([camera, clip['Y'][:, 3:]]), scale2=np.column_stack([scale2, clip['scale2'][:, 3:]]))
    mean, covariance = jm.smooth(theta, used, variant, jm.CAMERA, jd.SETTINGS['model_hz'])
    return jm.lumbar_outputs(theta, clip['geometry'], variant, mean, covariance), mean


def random_phase(x, seed):
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(x)
    phase = rng.uniform(0, 2 * np.pi, len(spectrum))
    phase[0] = 0.
    if len(x) % 2 == 0:
        phase[-1] = 0.
    return np.fft.irfft(spectrum * np.exp(1j * phase), n=len(x))


def evaluate_clip(clip, fits, output):
    meta, s = clip['meta'], clip['scoring']
    data = dict(times=s['times'], fs=s['fs'], actual=s['actual'], pitch=s['pitch'], sternum=s['sternum'])
    window = (clip['grid'] >= s['times'][0]) & (clip['grid'] <= s['times'][-1])
    rows, clock, waves, states = [], [], {}, {}
    for variant, theta in fits.items():
        out, mean = predict(theta, clip, variant)
        acc, pitch, bend = (scoring_series(clip, out[k]) for k in ['acc', 'pitch', 'bend_rate'])
        row = pilot.score(meta, data, variant, acc, pitch, bend) | dict(beta_hip=theta[16], beta_knee=theta[17])
        for channel, key in [(3, 'acc'), (4, 'pitch')]:
            observed = clip['Y'][window, channel]
            good = np.isfinite(observed)
            inside = np.abs(observed - out[key][window]) <= 1.96 * out[key + '_sd'][window]
            row[f'pi95_coverage_{key}'] = float(inside[good].mean()) if good.any() else np.nan
        row['flat_prediction'] = bool(np.std(acc) < .01 * np.std(s['actual']))
        rows.append(row)
        waves[variant], waves[variant + '_pitch'], waves[variant + '_bend_rate'] = acc, pitch, bend
        if variant == 'C':
            states = mean
            seed = zlib.crc32(meta['clip_id'].encode())
            rows.append(pilot.score(meta, data, 'C_random_phase', random_phase(acc, seed), random_phase(pitch, seed + 1), None))
        if variant in ('A', 'B', 'C'):
            for shift in jd.SHIFTS[1:]:
                shifted, _ = predict(theta, clip, variant, shift)
                a = scoring_series(clip, shifted['acc'])
                clock.append(meta | dict(method=variant, shift=shift, correlation=pilot.correlation(s['actual'], a), rmse=float(np.sqrt(np.mean((s['actual'] - a) ** 2)))))
    rows.append(pilot.score(meta, data, 'baseline', s['frozen'], s['frozen_pitch'], None))
    rows.append(meta | dict(method='zero_line', correlation=np.nan, rmse=float(np.sqrt(np.mean(s['actual'] ** 2))), pitch_correlation=np.nan, pitch_rmse=float(np.sqrt(np.mean(s['pitch'] ** 2)))))
    truth = pilot.score(meta, data, 'real', s['actual'], s['pitch'], None)
    for row in rows:
        row.update(real_ap_rms=truth['ap_rms'], real_ap_power=truth['ap_power'], duration_s=s['duration'], side=s['side'])
    hip = states[:, jm.index(2, 0)] - states[:, jm.index(1, 0)]
    knee = states[:, jm.index(1, 0)] - states[:, jm.index(0, 0)]
    predictors = dict(meta, hip_knee_predictor_r=corr(hip[window], knee[window]))
    np.savez_compressed(output / 'waveforms' / f"{meta['clip_id']}.npz", video_time_s=s['times'], real=s['actual'], real_pitch=s['pitch'], sternum_pitch=s['sternum'], baseline=s['frozen'], baseline_pitch=s['frozen_pitch'], **waves)
    return rows, clock, predictors


def init_worker(output):
    torch.set_num_threads(1)
    STATE['clips'] = load(output, 'evaluation')
    STATE['output'] = output


def fit_task(task):
    """Fit one variant on the main group without `subject` (None keeps everyone)."""
    subject, variant, start = task
    training = [c for c in STATE['clips'] if c['meta']['subject'] != subject]
    began = time.time()
    theta, info = jm.fit(jm.batch(training), variant, start)
    return subject, variant, theta, info | dict(seconds=round(time.time() - began, 1), training_participants=len({c['meta']['subject'] for c in training}))


def covariance_task(task):
    variant, theta = task
    return variant, numerical_covariance(theta, jm.batch(STATE['clips']), variant)


def predict_subject(task):
    subject, fits = task
    rows, clock, predictors = [], [], []
    for clip in STATE['clips']:
        if clip['meta']['subject'] == subject:
            r, c, p = evaluate_clip(clip, fits, STATE['output'])
            rows += r
            clock += c
            predictors.append(p)
    return rows, clock, predictors


def bootstrap(table, rng):
    rows = []
    for condition, subset in table.groupby('condition'):
        for method, reference in COMPARISONS:
            for metric in ['correlation', 'rmse', 'pitch_correlation', 'pitch_rmse']:
                if reference == 'zero_line' and 'correlation' in metric:
                    continue
                pivot = subset.pivot_table(index='subject', columns='method', values=metric)
                if method not in pivot or reference not in pivot:
                    continue
                pivot = pivot[[method, reference]].dropna()
                changes = (pivot[method] - pivot[reference]).to_numpy()
                if not len(changes):
                    continue
                lower, upper = np.quantile(rng.choice(changes, (10000, len(changes)), replace=True).mean(axis=1), [.025, .975])
                improving = (lower > 0) if 'correlation' in metric else (upper < 0)
                rows.append(dict(condition=condition, method=method, reference=reference, metric=metric, n=len(changes), mean_change=changes.mean(), ci_lower=lower, ci_upper=upper, interval_on_improving_side=bool(improving)))
    return pd.DataFrame(rows)


def summarize(table, output, rng):
    metrics = ['correlation', 'rmse', 'pitch_correlation', 'pitch_rmse', 'bend_share', 'pi95_coverage_acc', 'pi95_coverage_pitch']
    table.groupby(['condition', 'method']).agg(n=('subject', 'size'), **{k: (k, 'median') for k in metrics if k in table}).to_csv(output / 'summary.csv')
    features = []
    for (condition, method), subset in table[~table.method.isin(['zero_line'])].groupby(['condition', 'method']):
        for feature in ['ap_rms', 'ap_power']:
            features.append(dict(condition=condition, method=method, feature=feature) | pilot.agreement(subset[f'real_{feature}'], subset[feature]))
    pd.DataFrame(features).to_csv(output / 'ap_feature_agreement.csv', index=False)
    intervals = bootstrap(table, rng)
    intervals.to_csv(output / 'bootstrap.csv', index=False)
    decisions = []
    for condition in sorted(table.condition.unique()):
        for method, reference in [('C', 'B'), ('C', 'baseline')]:
            pick = intervals[(intervals.condition == condition) & (intervals.method == method) & (intervals.reference == reference) & intervals.metric.isin(['correlation', 'rmse'])]
            decisions.append(dict(condition=condition, comparison=f'{method} vs {reference}', passes=bool(len(pick) == 2 and pick.interval_on_improving_side.all())))
    pd.DataFrame(decisions).to_csv(output / 'decision_rule.csv', index=False)
    print(intervals[intervals.metric.isin(['correlation', 'rmse'])].round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(decisions).to_string(index=False), flush=True)


def main_stage(output, workers, override):
    frozen = json.loads((output / 'frozen_settings.json').read_text())
    if frozen['sha256'] != hashes():
        raise SystemExit('Code changed after the feasibility freeze; rerun the feasibility stage first.')
    if not frozen['feasibility']['all_pass'] and not override:
        raise SystemExit('A feasibility check failed; inspect frozen_settings.json or pass --override.')
    clips = load(output, 'evaluation')
    subjects = sorted({c['meta']['subject'] for c in clips})
    (output / 'waveforms').mkdir(exist_ok=True)
    pooled, report = {}, {}
    with ProcessPoolExecutor(workers, initializer=init_worker, initargs=(output,)) as pool:
        _, _, pooled['A'], info = pool.submit(fit_task, (None, 'A', jm.START)).result()
        report['A'] = info | dict(theta=pooled['A'].tolist())
        starts = []
        for variant in MAIN_VARIANTS[1:]:
            for beta in BETA_STARTS:
                start = pooled['A'].copy()
                start[16:18] = beta
                starts.append((None, variant, start))
        candidates = list(pool.map(fit_task, starts))
        for variant in MAIN_VARIANTS[1:]:
            tried = [(theta, info) for _, v, theta, info in candidates if v == variant]
            theta, info = min(tried, key=lambda r: r[1]['negative_log_likelihood'])
            pooled[variant] = theta
            report[variant] = info | dict(theta=theta.tolist(), start_negative_log_likelihoods=[i['negative_log_likelihood'] for _, i in tried], start_betas=[t[16:18].tolist() for t, _ in tried])
        for variant in MAIN_VARIANTS:
            print(variant, 'pooled beta', np.round(pooled[variant][16:18], 3), 'NLL', round(report[variant]['negative_log_likelihood'], 1), flush=True)
        for variant, (names, covariance) in pool.map(covariance_task, [(v, pooled[v]) for v in ['B', 'C']]):
            sd = np.sqrt(np.clip(np.diag(covariance), 0, None))
            i, j = names.index('beta_hip'), names.index('beta_knee')
            report[variant] |= dict(se=dict(zip(names, sd.tolist())), beta_correlation=float(covariance[i, j] / (sd[i] * sd[j])), beta_sum=float(pooled[variant][16] + pooled[variant][17]), beta_sum_se=float(np.sqrt(max(covariance[i, i] + covariance[j, j] + 2 * covariance[i, j], 0))))
        (output / 'pooled_fits.json').write_text(json.dumps(dict(names=jm.NAMES, fits=report), indent=2, default=float) + '\n')
        folds = list(pool.map(fit_task, [(s, v, pooled[v]) for s in subjects for v in MAIN_VARIANTS]))
        fold_table = pd.DataFrame([dict(subject=s, method=v, **dict(zip(jm.NAMES, theta)), **{k: x for k, x in info.items() if np.isscalar(x)}) for s, v, theta, info in folds])
        fold_table.to_csv(output / 'fold_parameters.csv', index=False)
        by_subject = {s: {} for s in subjects}
        for s, v, theta, _ in folds:
            by_subject[s][v] = theta
        results = list(pool.map(predict_subject, [(s, by_subject[s]) for s in subjects]))
    table = pd.DataFrame([r for rows, _, _ in results for r in rows])
    table.to_csv(output / 'clips.csv', index=False)
    pd.DataFrame([r for _, clock, _ in results for r in clock]).to_csv(output / 'clock_bounds.csv', index=False)
    pd.DataFrame([r for _, _, p in results for r in p]).to_csv(output / 'predictor_collinearity.csv', index=False)
    coverage = table[table.method.eq('C')].groupby('condition').agg(scored=('clip_id', 'size'), flat_predictions=('flat_prediction', 'sum'))
    coverage.to_csv(output / 'scored_coverage.csv')
    summarize(table, output, np.random.default_rng(19))
    settings = dict(host=socket.gethostname(), finished=time.strftime('%Y-%m-%d %H:%M:%S'), workers=workers, sha256=hashes(), folds={s: [x for x in subjects if x != s] for s in subjects})
    (output / 'run_settings.json').write_text(json.dumps(settings, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['prepare', 'feasibility', 'main'])
    parser.add_argument('--output', type=Path, default=HERE / 'joint_results')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--override', action='store_true', help='run the main stage even if a feasibility check failed')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (args.output / 'run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        {'prepare': prepare_stage, 'feasibility': feasibility_stage, 'main': lambda o, w: main_stage(o, w, args.override)}[args.stage](args.output.resolve(), args.workers)
