"""Rebuild unaveraged, DC-centred video and paired lumbar channels. Keep the original audit separate."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
sys.path.insert(0, str(HERE.parent))
import run_joint_model as old

jd, pilot = old.jd, old.pilot
FS = jd.SETTINGS['model_hz']
G = old.jm.GRAVITY


def pitch_check(job):
    meta, status, clip = jd.prepare(job)
    assert status == 'scored'
    angles = old.camera_angles(clip)
    leg = jd.LEGS[meta['side']]
    sensors = dict(shin=leg['shin'], thigh=leg['thigh'], sternum=pilot.CHEST, lumbar=pilot.LUMBAR)
    rows = []
    for label, sensor in sensors.items():
        rate = old.rate(angles.get(label, angles['trunk']), FS)
        r = np.array([old.corr(rate, axis) for axis in clip['gyro_axes'][sensor].T])
        best = np.nanargmax(abs(r))
        passed = best == 1 and r[1] > 0
        rows.append(dict(clip_id=meta['clip_id'], site=label, sensor=sensor, x=r[0], y=r[1], z=r[2], strongest='XYZ'[best], passed=passed, weak=max(abs(r)) <= .2))
    tilt = jd.highpass(np.cumsum(old.fill(clip['Y'][:, 4])) / FS, FS)
    signed_r = old.corr(pilot.lowpass(old.fill(clip['Y'][:, 3]), FS, .5), -G * pilot.lowpass(tilt, FS, .5))
    return rows, dict(clip_id=meta['clip_id'], recorded_sign_r=signed_r)


def raw_view(view, background, stature, side, grid):
    """Follow joint_data.camera_view through AP projection, preserving motion below 0.1 Hz."""
    folder = jd.torso_folder(view.view_id)
    status = json.loads((folder / 'summary.json').read_text())['status']
    if status != 'completed':
        return None, f'torso_{status}'
    with np.load(folder / 'tracks.npz') as tracks:
        t, clock, xy, ok, pixels = [tracks[k] for k in ('times', 'camera_times', 'xy', 'usable', 'displacement_px')]
    if not np.allclose(t, clock + view.camera_offset_s, atol=1e-6, rtol=0):
        return None, 'clock_mismatch'
    try:
        inverse = np.linalg.inv(jd.ground_axes(xy, ok) * (jd.SETTINGS['nominal_stature_m'] / stature))
    except (ValueError, np.linalg.LinAlgError) as error:
        return None, str(error)
    paths = {'pelvis': pixels[:, 1], 'upper': pixels[:, 0]}
    if side:
        with np.load(jd.SHINS / f'{view.view_id}.npz') as shin:
            np.testing.assert_allclose(shin['times'], t, atol=1e-6, rtol=0)
            paths['shin'] = shin['lk']
    shift = jd.background(background)
    offset = 0.
    bg_span = np.nan
    if shift is not None:
        offset = np.column_stack([np.interp(t, shift[0], d, left=np.nan, right=np.nan) for d in shift[1].T])
        bg_span = np.ptp(shift[1] @ inverse[0])
        # A large background excursion absent from the torso is a failed reference.
        pelvis = paths['pelvis'] @ inverse[0]
        if bg_span > max(jd.SETTINGS['foot_motion_m'], np.nanmax(pelvis) - np.nanmin(pelvis)):
            offset = 0.
    feet = jd.foot_motion(t, xy, ok, inverse, 1 / np.median(np.diff(t)))
    values = np.full((len(grid), 3), np.nan)
    for name, path in paths.items():
        ap = (path - offset) @ inverse[0]
        ap[feet] = np.nan
        if np.isfinite(ap).mean() >= jd.SETTINGS['minimum_track_fraction']:
            values[:, jd.TRACKS.index(name)] = jd.to_grid(t, ap, grid)
    if not np.isfinite(values).any():
        return None, 'no_usable_samples'
    return (values, np.linalg.norm(inverse[0]), bg_span, np.ndim(offset) > 0), 'used'


def prepare(job):
    row, stage0, archived = job
    meta = {k: row[k] for k in pilot.CLIP_KEYS}
    real, frozen = pilot.load_pair(row)
    t, fs = real['video_t'], real['fs']
    valid = real['valid'] & frozen['valid']
    channels = []
    for trial in (real, frozen):
        lumbar = trial['sensors'][pilot.LUMBAR]
        valid &= lumbar['valid']
        channels.extend([lumbar['values']['Accelerometer'][:, 0], lumbar['values']['Gyroscope'][:, 1]])
    signals = np.column_stack(channels)
    sl = pilot.longest(valid & np.isfinite(signals).all(1))
    if (sl.stop - sl.start) / fs < jd.SETTINGS['minimum_scoring_s']:
        return meta | dict(status='less_than_ten_seconds_of_paired_lumbar'), []
    grid = np.arange(t[sl][0], t[sl][-1] + 1e-9, 1 / FS)
    stature = row['height_m'] if np.isfinite(row['height_m']) else jd.SETTINGS['nominal_stature_m']
    legs = {}
    for view in archived:
        path = jd.SHINS / f'{view.view_id}.json'
        if path.exists():
            info = json.loads(path.read_text())
            if info['status'] == 'prepared':
                legs[view.camera] = info['side']
    side = max(('left', 'right'), key=list(legs.values()).count)
    backgrounds = {d['row'].camera: d for d in jd.view_data(row, stage0, pilot.RUN)}
    cams, scale, decisions = [], [], []
    for view in archived:
        camera = view.camera
        result, status = raw_view(view, backgrounds.get(camera), stature, legs.get(camera) == side, grid)
        decisions.append(dict(clip_id=meta['clip_id'], camera=camera, status=status))
        if result is not None:
            cams.append(result[0])
            scale.append(result[1])
            decisions[-1].update(m_per_pixel=result[1], bg_span_m=result[2], bg_subtracted=result[3])
    if not cams:
        return meta | dict(status='missing_camera_tracks'), decisions
    y = np.stack(cams, axis=1)
    available = np.isfinite(y).any(axis=1)
    window = pilot.longest(available[:, 1])
    if (window.stop - window.start) / FS < 10 or available[window].mean(0).min() < .5:
        return meta | dict(status='insufficient_camera_coverage'), decisions
    grid, y = grid[window], y[window]
    y -= np.nansum(y, axis=0) / np.maximum(np.isfinite(y).sum(0), 1)
    filtered = sosfiltfilt(butter(8, 10., fs=fs, output='sos'), signals[sl], axis=0)
    pair = np.column_stack([np.interp(grid, t[sl], x) for x in filtered.T])
    pair -= pair.mean(0)
    geometry, _ = jd.geometry(row, side)
    path = RESULTS / 'inputs' / (meta['clip_id'] + '.npz')
    np.savez_compressed(path, time=grid, video=y, pixel=scale, geometry=geometry, actual=pair[:, :2], frozen=pair[:, 2:])
    meta.update(status='scored', side=side, views=len(cams), start=grid[0], end=grid[-1], samples=len(grid), duration=len(grid) / FS)
    return meta, decisions


def main():
    (RESULTS / 'inputs').mkdir(parents=True, exist_ok=True)
    jobs = old.jobs()
    with ProcessPoolExecutor(6) as pool:
        audit = list(pool.map(pitch_check, [job for job in jobs if job[0]['cohort'] == 'development']))
        axes = pd.DataFrame([row for rows, sign in audit for row in rows])
        axes.to_csv(RESULTS / 'pitch_axis.csv', index=False)
        pd.DataFrame([sign for rows, sign in audit]).to_csv(RESULTS / 'recorded_sign.csv', index=False)
        print(axes.groupby('site')[['passed', 'weak']].sum(), flush=True)
        prepared = list(pool.map(prepare, [job for job in jobs if job[0]['cohort'] == 'evaluation']))
    coverage = pd.DataFrame([meta for meta, _ in prepared])
    coverage.to_csv(RESULTS / 'coverage.csv', index=False)
    pd.DataFrame([row for _, rows in prepared for row in rows]).to_csv(RESULTS / 'views.csv', index=False)
    print(coverage.groupby(['condition', 'status']).size())


if __name__ == '__main__':
    main()
