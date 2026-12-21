"""Match archived AllTracker and LK measurements to the original course windows and views."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from prepare import FS, G, RESULTS as ORIGINAL, jd, old, pilot
from stage_0.inputs import PARTS, STORAGE

ARCHIVE = pilot.RUN.parent / 'stage_9/results/standing_tracks'
PAPER = STORAGE / 'outputs/paper_alltracker'
TRACKERS = ['alltracker', 'lk']
OUTPUT = {'alltracker': ROOT / 'results', 'lk': ROOT / 'matched_lk/results'}
STRIDE = 3


def project(view, background, grid, stature, side):
    """Use the original anatomical axes, clock, foot mask and a common support mask for both trackers."""
    with np.load(jd.torso_folder(view.view_id) / 'tracks.npz') as src:
        times, xy, usable = [src[key] for key in ('times', 'xy', 'usable')]
        np.testing.assert_allclose(times, src['camera_times'] + view.camera_offset_s, atol=1e-6, rtol=0)
    inverse = np.linalg.inv(jd.ground_axes(xy, usable) * jd.SETTINGS['nominal_stature_m'] / stature)
    feet = jd.foot_motion(times, xy, usable, inverse, 1 / np.median(np.diff(times)))
    mask = np.interp(grid, times, feet.astype(float), left=1., right=1.) > 0
    file = background['row'].view_id + '.npz'
    sites = [list(PARTS).index(key) for key in [jd.LEGS[side]['shin'], pilot.LUMBAR, pilot.CHEST]]
    with np.load(ARCHIVE / file) as src, np.load(PAPER / 'tracking' / file) as paper:
        t = src['times']
        np.testing.assert_array_equal(t, paper['times'])
        np.testing.assert_array_equal(t, background['t'][src['indices']])
        np.testing.assert_array_equal(src['alltracker'][:, sites], paper['alltracker'][:, sites])
        delta = np.stack([src[key][:, sites] for key in TRACKERS]).astype(float)
    valid = np.isfinite(delta).all((0, 3))
    motion = delta @ inverse[0]
    shift = jd.background(background)
    bg_range = np.nan
    subtract = False
    if shift is not None:
        bg = shift[1] @ inverse[0]
        bg_range = np.ptp(bg)
        span = np.ptp(np.cumsum(np.where(valid[:, 1], motion[:, :, 1], 0.), axis=1), axis=1)
        subtract = bg_range <= max(jd.SETTINGS['foot_motion_m'], min(span))
        if subtract:
            motion -= np.diff(np.interp(t, shift[0], bg), prepend=0.)[None, :, None]
    # An increment ends at t[i]. The first point in each run supplies its zero of position.
    paths = np.full((2, len(grid), 3), np.nan)
    for k in range(3):
        if valid[1:, k].mean() < jd.SETTINGS['minimum_track_fraction']:
            continue
        for run in jd.runs(valid[:, k]):
            start = run.start - 1
            assert start >= 0
            stamps = t[start:run.stop]
            values = np.cumsum(motion[:, run, k], axis=1)
            values = np.column_stack([np.zeros(2), values])
            for i, series in enumerate(values):
                path = jd.to_grid(stamps, series - series.mean(), grid)
                observed = np.isfinite(path) & ~mask
                paths[i, observed, k] = path[observed]
    info = dict(camera=view.camera, m_per_pixel=np.linalg.norm(inverse[0]), bg_span_m=bg_range, bg_subtracted=subtract, track_hz=1 / np.median(np.diff(t)))
    info.update({key: np.isfinite(paths[0, :, k]).mean() for k, key in enumerate(jd.TRACKS)})
    info.update(archive_sha256=sha256((ARCHIVE / file).read_bytes()).hexdigest(), paper_sha256=sha256((PAPER / 'tracking' / file).read_bytes()).hexdigest())
    return paths, info


def geometry(row, side):
    shape, info = jd.geometry(row, side)
    shin_fraction = 1 - PARTS[jd.LEGS[side]['shin']][2]
    lower = PARTS[pilot.LUMBAR][2]
    upper = 1 - PARTS[pilot.CHEST][2]
    trunk = info['trunk_hip_to_shoulder_m']
    shape[2] = shin_fraction * shape[0]
    shape[3] = (upper - lower) * trunk
    shape[5] = np.clip((info['spine2_height_m'] - lower * trunk) / shape[3], .05, .95)
    return shape


def audit(clip, video, pixel, shape):
    y = np.empty((len(video), 3))
    weights = np.isfinite(video) / pixel[None, :, None] ** 2
    for k in range(3):
        x = np.column_stack([jd.gappy_highpass(clip['grid'], path, FS) for path in video[:, :, k].T])
        w = weights[:, :, k] * np.isfinite(x)
        y[:, k] = np.divide(np.nansum(w * x, axis=1), w.sum(1), out=np.full(len(y), np.nan), where=w.sum(1) > 0)
    angles = old.camera_angles(dict(Y=y, geometry=shape))
    leg = jd.LEGS[clip['meta']['side']]
    sensors = dict(shin=leg['shin'], thigh=leg['thigh'], sternum=pilot.CHEST, lumbar=pilot.LUMBAR)
    rows = []
    for label, sensor in sensors.items():
        speed = old.rate(angles.get(label, angles['trunk']), FS)
        r = np.array([old.corr(speed, axis) for axis in clip['gyro_axes'][sensor].T])
        best = np.nanargmax(abs(r))
        rows.append(dict(clip_id=clip['meta']['clip_id'], site=label, sensor=sensor, x=r[0], y=r[1], z=r[2], strongest='XYZ'[best], passed=best == 1 and r[1] > 0, weak=max(abs(r)) <= .2))
    tilt = jd.highpass(np.cumsum(old.fill(clip['Y'][:, 4])) / FS, FS)
    r = old.corr(pilot.lowpass(old.fill(clip['Y'][:, 3]), FS, .5), -G * pilot.lowpass(tilt, FS, .5))
    return rows, dict(clip_id=clip['meta']['clip_id'], recorded_sign_r=r)


def prepare(task):
    job, side, use = task
    row, stage0, archived = job
    name = row['clip_id']
    development = row['cohort'] == 'development'
    if development:
        _, status, clip = jd.prepare(job)
        assert status == 'scored'
        side, grid = clip['meta']['side'], clip['grid']
        use = [v['camera'] for v in clip['views'] if v['status'] == 'used']
    else:
        with np.load(ORIGINAL / 'inputs' / (name + '.npz')) as src:
            grid, original = src['time'], src['pixel']
            channels = dict(actual=src['actual'], frozen=src['frozen'])
    stature = row['height_m'] if np.isfinite(row['height_m']) else jd.SETTINGS['nominal_stature_m']
    backgrounds = {d['row'].camera: d for d in jd.view_data(row, stage0, pilot.RUN)}
    views = {v.camera: v for v in archived}
    projected = [project(views[k], backgrounds[k], grid, stature, side) for k in use]
    video = np.stack([y for y, _ in projected], axis=2)
    decisions = [dict(clip_id=name, cohort=row['cohort'], **info) for _, info in projected]
    pixel = np.array([v['m_per_pixel'] for v in decisions])
    shape = geometry(row, side)
    if not development:
        np.testing.assert_allclose(pixel, original, rtol=1e-10)
    checks = {}
    for key, y in zip(TRACKERS, video):
        if development:
            checks[key] = audit(clip, y, pixel, shape)
            continue
        valid = np.isfinite(y).any(1)
        assert valid[:, 1].all() and valid.mean(0).min() >= .5, (name, valid.mean(0), np.flatnonzero(~valid[:, 1])[:10])
        y -= np.nansum(y, axis=0) / np.maximum(np.isfinite(y).sum(0), 1)
        np.savez_compressed(OUTPUT[key] / 'inputs' / (name + '.npz'), time=grid, video=y, pixel=pixel, geometry=shape, **channels)
    return checks, decisions


def main():
    coverage = pd.read_csv(ORIGINAL / 'coverage.csv')
    views = pd.read_csv(ORIGINAL / 'views.csv').query("status=='used'").groupby('clip_id').camera.apply(list)
    jobs = {job[0]['clip_id']: job for job in old.jobs()}
    tasks = [(job, None, None) for job in jobs.values() if job[0]['cohort'] == 'development']
    tasks += [(jobs[c.clip_id], c.side, views[c.clip_id]) for c in coverage.query("status=='scored'").itertuples()]
    for key in TRACKERS:
        (OUTPUT[key] / 'inputs').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(prepare, tasks))
    details = pd.DataFrame([v for _, items in results for v in items])
    details.to_csv(ROOT / 'views.csv', index=False)
    for key in TRACKERS:
        output = OUTPUT[key]
        coverage.to_csv(output / 'coverage.csv', index=False)
        audit_rows = [checks[key] for checks, _ in results if checks]
        axes = pd.DataFrame([r for rows, _ in audit_rows for r in rows])
        axes.to_csv(output / 'pitch_axis.csv', index=False)
        pd.DataFrame([r for _, r in audit_rows]).to_csv(output / 'recorded_sign.csv', index=False)
        print(key, axes.groupby('site').passed.sum().to_dict())
    print(details.groupby('cohort').size())


if __name__ == '__main__':
    main()
