"""Evaluate video-only AP lumbar sway with and without training-only sensor supervision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import pandas as pd

from state_space import fit, observation, smooth_angles, sufficient_statistics

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get('FALL_PROJECT', Path.home() / 'fall_project')).expanduser().resolve()
EXTENSION = PROJECT / 'reconstruct_sensors_by_camera/stupid idea/extension'
sys.path.insert(0, str(EXTENSION))

from run import split_jobs
from stage_0.evaluation import CLIP_KEYS, agreement, load_pair, longest
from stage_0.inputs import RUN, catalog
from stage_1.standing import interpolate
from stage_2.standing import CHEST, LUMBAR, camera_inputs
from imu_feature_math import lowpass, sway_features

LEGS = {'left': ('7450', '6306', 7, 4, 1), 'right': ('7464', '6307', 8, 5, 2)}
RATE = 30.


def length(a, b, scale):
    return float(np.median(np.linalg.norm(a - b, axis=1)) * scale)


def sensor_pitch(trial, sensor, grid):
    times = trial['video_t']
    values = trial['sensors'][sensor]['values']['Gyroscope'][:, 1]
    valid = trial['sensors'][sensor]['valid'] & trial['valid'] & np.isfinite(values)
    sl = longest(valid)
    if sl.stop - sl.start < 2.5 * trial['fs']:
        return np.full(len(grid), np.nan)
    values = lowpass(values[sl], trial['fs'], 3.5)
    return np.interp(grid, times[sl], values - values.mean(), left=np.nan, right=np.nan)


def centered(values, fs):
    filtered = lowpass(values, fs, 3.5)
    return filtered - filtered.mean(axis=0)


def prepare(job):
    row, views, stage_0 = job
    meta = {key: row[key] for key in CLIP_KEYS}
    real, baseline = load_pair(row)
    fs = real['fs']
    times = real['video_t']
    patches, trackers, _, kinematics = camera_inputs(row, views, stage_0, times)
    side = next((side for side, spec in LEGS.items() if patches[spec[0]] is not None), None)
    pelvis, chest = trackers['lk'], patches[CHEST]
    if side is None or pelvis is None or chest is None:
        return meta, 'missing_camera_tracks', None
    shin, thigh, ankle, knee, hip = LEGS[side]
    body = kinematics['joints']
    stature, mesh = row['height_m'], row['mesh_height_m']
    scale = stature / mesh if np.isfinite(stature) and np.isfinite(mesh) else 1.
    hip_center = body[:, [1, 2]].mean(axis=1)
    shin_length = length(body[:, knee], body[:, ankle], scale)
    thigh_length = length(body[:, hip], body[:, knee], scale)
    shin_height = float(np.median(kinematics[f'{shin}_position'][:, 2] - body[:, ankle, 2]) * scale)
    lower = length(body[:, 6], hip_center, scale)
    upper = length(kinematics[f'{CHEST}_position'], body[:, 6], scale)
    trunk = lower + upper
    lumbar_height = float(np.median(kinematics[f'{LUMBAR}_position'][:, 2] - hip_center[:, 2]) * scale)
    if min(shin_length, thigh_length, shin_height, lower, upper, lumbar_height) <= .01:
        return meta, 'invalid_geometry', None
    grid = np.arange(times[0], times[-1] + 1 / RATE, 1 / RATE)
    shin_tilt = patches[shin][:, 0] / shin_height
    thigh_tilt = (pelvis[:, 0] - shin_length * shin_tilt) / thigh_length
    trunk_tilt = (chest[:, 0] - pelvis[:, 0]) / trunk
    angles = interpolate(grid, times, np.column_stack([shin_tilt, thigh_tilt, trunk_tilt]))
    angles -= angles.mean(axis=0)
    geometry = shin_length, thigh_length, lumbar_height, lower / trunk
    video = observation(smooth_angles(angles, 1 / RATE), geometry)
    native = interpolate(times, grid, video)
    real_lumbar = real['sensors'][LUMBAR]
    frozen = baseline['sensors'][LUMBAR]
    valid = real['valid'] & baseline['valid'] & real_lumbar['valid'] & frozen['valid']
    signals = np.column_stack([real_lumbar['values']['Accelerometer'][:, 0], real_lumbar['values']['Gyroscope'][:, 1], frozen['values']['Accelerometer'][:, 0], frozen['values']['Gyroscope'][:, 1]])
    sl = longest(valid & np.isfinite(signals).all(axis=1))
    duration = (sl.stop - sl.start) / fs
    if duration < 10:
        return meta, 'less_than_ten_seconds_of_paired_lumbar', None
    scoring_times = times[sl]
    actual, pitch, original, original_pitch = centered(signals[sl], fs).T
    sternum = sensor_pitch(real, CHEST, scoring_times)
    leg_rates = np.column_stack([sensor_pitch(real, sensor, grid) for sensor in [shin, thigh]])
    assisted = observation(smooth_angles(angles, 1 / RATE, leg_rates), geometry)
    assisted = centered(interpolate(scoring_times, grid, assisted), fs)
    video = centered(native[sl], fs)
    lumbar = np.column_stack([actual, pitch])
    stats_b = sufficient_statistics(video, lumbar, (.07, .04))
    stats_c = sufficient_statistics(assisted, np.column_stack([lumbar, sternum]), (.07, .04, .04))
    data = dict(times=scoring_times, fs=fs, side=side, duration=duration, actual=actual, pitch=pitch, sternum=sternum, frozen=original, frozen_pitch=original_pitch, video=video, B=stats_b, C=stats_c)
    return meta | dict(side=side, duration_s=duration, training_auxiliary_rates=int(np.isfinite(leg_rates).any(axis=0).sum() + np.isfinite(sternum).any())), 'scored', data


def correlation(actual, prediction):
    return float(np.corrcoef(actual, prediction)[0, 1]) if min(actual.std(), prediction.std()) > 1e-10 else np.nan


def score(meta, data, name, acceleration, pitch, bend):
    features = dict((feature, value) for feature, value, _ in sway_features(data['times'], np.column_stack([acceleration, np.zeros_like(acceleration)]), data['fs'], prefiltered=True))
    measured_bend = data['pitch'] - data['sternum']
    finite = np.isfinite(measured_bend)
    normalizer = np.sum(measured_bend[finite] ** 2)
    bend_share = 1 - np.sum((measured_bend[finite] - bend[finite]) ** 2) / normalizer if bend is not None and normalizer > 1e-10 else np.nan
    return meta | dict(method=name, correlation=correlation(data['actual'], acceleration), rmse=np.sqrt(np.mean((data['actual'] - acceleration) ** 2)), pitch_correlation=correlation(data['pitch'], pitch), pitch_rmse=np.sqrt(np.mean((data['pitch'] - pitch) ** 2)), bend_share=bend_share, ap_rms=features['sway_acceleration_rms_AP'], ap_power=features['sway_power_AP'])


def evaluate(meta, data, peers, output, rng):
    training = {}
    for row, peer in peers:
        training.setdefault(row['subject'], []).append(peer)
    stats = {name: [tuple(np.mean(values, axis=0) for values in zip(*(clip[name] for clip in clips))) for clips in training.values()] for name in ['B', 'C']}
    betas = {'A': np.zeros(2), 'B': fit(stats['B']), 'C': fit(stats['C']), 'C_hip_only': fit(stats['C'], (0,)), 'C_knee_only': fit(stats['C'], (1,))}
    video = data['video']
    predictions = {}
    rows = []
    for name, beta in betas.items():
        acceleration = video[:, 0] + video[:, 2:4] @ beta
        pitch = video[:, 1] + video[:, 4:6] @ beta
        pitch -= pitch.mean()
        bend = video[:, 8:10] @ beta
        predictions[name] = acceleration
        predictions[f'{name}_pitch'] = pitch
        rows.append(score(meta, data, name, acceleration, pitch, bend) | dict(beta_hip=beta[0], beta_knee=beta[1]))
    rows.append(score(meta, data, 'baseline', data['frozen'], data['frozen_pitch'], None))
    spectrum = np.fft.rfft(predictions['C'])
    phase = rng.uniform(0, 2 * np.pi, len(spectrum))
    phase[0] = 0.
    if len(predictions['C']) % 2 == 0:
        phase[-1] = 0.
    scrambled = np.fft.irfft(spectrum * np.exp(1j * phase), n=len(data['times']))
    rows.append(score(meta, data, 'C_random_phase', scrambled, predictions['C_pitch'], None))
    truth = score(meta, data, 'real', data['actual'], data['pitch'], None)
    for row in rows:
        row.update(real_ap_rms=truth['ap_rms'], real_ap_power=truth['ap_power'], training_participants=len(training))
    np.savez_compressed(output / 'waveforms' / f"{meta['clip_id']}.npz", video_time_s=data['times'], real=data['actual'], real_pitch=data['pitch'], baseline=data['frozen'], baseline_pitch=data['frozen_pitch'], **predictions)
    return rows, sorted(training)


def summarize(table, output, rng):
    metrics = ['correlation', 'rmse', 'pitch_correlation', 'pitch_rmse', 'bend_share']
    summary = table.groupby(['cohort', 'condition', 'method']).agg(n=('subject', 'size'), **{key: (key, 'median') for key in metrics})
    summary.to_csv(output / 'summary.csv')
    features = []
    for (cohort, condition, method), subset in table.groupby(['cohort', 'condition', 'method']):
        for feature in ['ap_rms', 'ap_power']:
            results = agreement(subset[f'real_{feature}'], subset[feature])
            features.append(dict(cohort=cohort, condition=condition, method=method, feature=feature) | results)
    pd.DataFrame(features).to_csv(output / 'ap_feature_agreement.csv', index=False)
    intervals = []
    for condition, subset in table[table.cohort.eq('evaluation')].groupby('condition'):
        for method, reference in [('C', 'B'), ('C', 'baseline'), ('B', 'A'), ('C', 'C_random_phase')]:
            for metric in ['correlation', 'rmse']:
                pivot = subset.pivot(index='subject', columns='method', values=metric)[[method, reference]].dropna()
                changes = (pivot[method] - pivot[reference]).to_numpy()
                if not len(changes):
                    continue
                lower, upper = np.quantile(rng.choice(changes, (10000, len(changes)), replace=True).mean(axis=1), [.025, .975])
                intervals.append(dict(condition=condition, method=method, reference=reference, metric=metric, n=len(changes), mean_change=changes.mean(), ci_lower=lower, ci_upper=upper))
    intervals = pd.DataFrame(intervals)
    intervals.to_csv(output / 'bootstrap.csv', index=False)
    print(intervals.query("condition == 'eyes_closed'").to_string(index=False), flush=True)


def run(output, stage_0, workers):
    clips = catalog().query("task == 'sway'").sort_values(['cohort', 'subject', 'condition'])
    jobs = split_jobs(clips, pd.read_csv(stage_0 / 'manifest.csv'), stage_0)
    with ProcessPoolExecutor(workers) as pool:
        prepared = list(pool.map(prepare, jobs))
    coverage = pd.DataFrame([meta | dict(status=status) for meta, status, _ in prepared])
    coverage.to_csv(output / 'coverage.csv', index=False)
    print(coverage.groupby(['cohort', 'condition', 'status']).size().to_string(), flush=True)
    scored = [(meta, data) for meta, _, data in prepared if data is not None]
    rng = np.random.default_rng(19)
    results, folds = [], {}
    (output / 'waveforms').mkdir(exist_ok=True)
    for meta, data in scored:
        peers = [(row, peer) for row, peer in scored if row['cohort'] == meta['cohort'] and row['subject'] != meta['subject']]
        values, subjects = evaluate(meta, data, peers, output, rng)
        results.extend(values)
        folds[meta['subject']] = subjects
    table = pd.DataFrame(results)
    table.to_csv(output / 'clips.csv', index=False)
    summarize(table, output, rng)
    paths = [Path(__file__), HERE / 'state_space.py', EXTENSION / 'stage_2/standing.py', EXTENSION / 'motion.py', stage_0 / 'manifest.csv']
    settings = dict(host=socket.gethostname(), device='cpu', model_hz=RATE, scoring_cutoff_hz=3.5, seed=19, stage_0=str(stage_0), sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in paths}, folds=folds)
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-0', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=HERE / 'stage_2_results')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args.output.resolve(), args.stage_0.resolve(), args.workers)
