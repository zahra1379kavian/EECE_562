"""Camera, IMU and geometry inputs for the joint state-space model (PLAN.md experimental plan, steps 1–2).

Camera: the archived Lucas–Kanade upper-trunk and pelvis torso bands and the mid-shin patch, read at their
decoded frame times on the reference-camera clock. Pixels become signed forward motion through the shoulder
and heel-to-toe axes of each view. Stationary background motion is subtracted. Views whose forward and
sideways axes are not separable are dropped, and frames with foot movement or lost tracks are left
missing. Views are combined by inverse-variance weighting on a 30 Hz grid; the weight follows each view's
metres-per-pixel scale. Geometry comes from the GVHMR skeleton. Scoring inputs are identical to the pilot.
"""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation, median_filter
from scipy.signal import butter, sosfiltfilt, welch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_stage_2 as pilot  # noqa: E402  (shared loaders and the pilot's exact scoring)

ARCHIVE = pilot.EXTENSION.parent
sys.path.insert(0, str(ARCHIVE / 'Evaluation/step1'))
from standing import ground_axes  # noqa: E402
from stage_0.background import view_data  # noqa: E402
from stage_0.inputs import STANDING  # noqa: E402

TORSO = ARCHIVE / 'Results/GVHMR_WIMUSim_enhancement/runs/step1/tracks/lk'
SHORT = ARCHIVE / 'Evaluation/visualization/step1/step2/short_tracks/lk'
SHINS = ARCHIVE / 'Evaluation/visualization/step1/step2/shin_tracks'
SETTINGS = dict(
    model_hz=30., highpass_hz=.1, imu_lowpass_hz=6., max_gap_s=.12, minimum_track_fraction=.5,
    foot_motion_m=.05, foot_motion_min_s=.2, foot_mask_pad_s=.5,
    pelvis_band_height=.175, upper_band_height=.825, shin_patch_fraction=.5,
    global_clock_shift_s=.1, scoring_cutoff_hz=3.5, minimum_scoring_s=10., nominal_stature_m=1.6,
    noise_floor_hz=(15., 40.), bend_band_hz=(.1, 3.5))
LEGS = {'left': dict(shin='7450', thigh='6306', ankle=7, knee=4, hip=1), 'right': dict(shin='7464', thigh='6307', ankle=8, knee=5, hip=2)}
TRACKS = ('shin', 'pelvis', 'upper')
SHIFTS = ('nominal', 'bound_minus', 'bound_plus', 'global_minus', 'global_plus')


def highpass(x, fs, hz=SETTINGS['highpass_hz']):
    return sosfiltfilt(butter(2, hz, 'highpass', fs=fs, output='sos'), x - np.mean(x), axis=0)


def bandpass(x, fs, low, high):
    x = sosfiltfilt(butter(4, high, 'lowpass', fs=fs, output='sos'), x - np.mean(x), axis=0)
    return highpass(x, fs, low)


def runs(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    return [slice(a, b) for a, b in zip(edges[::2], edges[1::2])]


def to_grid(times, values, grid, max_gap=SETTINGS['max_gap_s']):
    """Linear interpolation between neighbouring finite samples no more than `max_gap` apart; no extrapolation."""
    good = np.isfinite(values)
    out = np.full(len(grid), np.nan)
    if good.sum() < 2:
        return out
    t, x = times[good], values[good]
    right = np.clip(np.searchsorted(t, grid, 'right'), 1, len(t) - 1)
    left = right - 1
    ok = (grid >= t[0]) & (grid <= t[-1]) & ((t[right] - t[left] <= max_gap + 1e-9) | np.isclose(grid, t[left]))
    out[ok] = np.interp(grid[ok], t, x)
    return out


def gappy_highpass(times, values, fs):
    good = np.isfinite(values)
    if good.mean() < SETTINGS['minimum_track_fraction']:
        return np.full_like(values, np.nan)
    filled = np.interp(times, times[good], values[good])
    out = highpass(filled, fs)
    out[~good] = np.nan
    return out


def foot_motion(times, xy, usable, inverse, fs):
    """Frames where either foot moved by more than the threshold from its median position (padded)."""
    moved = np.zeros(len(times), bool)
    for joints in ([17, 18, 19], [20, 21, 22]):
        good = usable[:, joints].all(1) & np.isfinite(xy[:, joints]).all((1, 2))
        if good.sum() < 30:
            continue
        centre = xy[good][:, joints].mean(1)
        filled = np.column_stack([np.interp(times, times[good], c) for c in centre.T])
        steady = median_filter(filled, size=(max(3, int(.3 * fs) | 1), 1), mode='nearest')
        metres = (steady - np.median(steady[good], axis=0)) @ inverse.T
        moved |= np.linalg.norm(metres, axis=1) > SETTINGS['foot_motion_m']
    keep = np.zeros_like(moved)
    for run in runs(moved):
        if (run.stop - run.start) / fs >= SETTINGS['foot_motion_min_s']:
            keep[run] = True
    return binary_dilation(keep, iterations=int(round(SETTINGS['foot_mask_pad_s'] * fs))) if keep.any() else keep


def torso_folder(view_id):
    short = SHORT / view_id
    return short if (short / 'summary.json').is_file() else TORSO / view_id


def background(stage_0_view):
    if stage_0_view is None:
        return None
    t, deltas = stage_0_view['t'], stage_0_view['background']
    good = np.isfinite(deltas).all(1)
    if good.sum() < 30:
        return None
    filled = np.column_stack([np.interp(t, t[good], d[good]) for d in deltas.T])
    return t, np.cumsum(filled, axis=0)


def camera_view(view, stage_0_view, side, stature, grid):
    """Signed forward motion of the three tracks for one view on the model grid, for each clock shift."""
    folder = torso_folder(view.view_id)
    receipt = json.loads((folder / 'summary.json').read_text())
    if receipt.get('status') != 'completed':
        return None, f"torso_{receipt.get('status')}"
    with np.load(folder / 'tracks.npz') as f:
        times, camera_times, xy, usable, pixels = [f[k] for k in ['times', 'camera_times', 'xy', 'usable', 'displacement_px']]
    if not np.allclose(times, camera_times + view.camera_offset_s, atol=1e-6, rtol=0):
        return None, 'clock_mismatch'
    fs = 1 / np.median(np.diff(times))
    try:
        axes = ground_axes(xy, usable) * (SETTINGS['nominal_stature_m'] / stature)
    except (ValueError, np.linalg.LinAlgError) as error:
        return None, f'axes: {error}'
    inverse = np.linalg.inv(axes)
    tracks = {'upper': pixels[:, 0], 'pelvis': pixels[:, 1]}
    meta = SHINS / f'{view.view_id}.json'
    if meta.is_file():
        info = json.loads(meta.read_text())
        if info.get('status') == 'prepared' and info.get('side') == side:
            with np.load(SHINS / f'{view.view_id}.npz') as f:
                np.testing.assert_allclose(f['times'], times, atol=1e-6, rtol=0)
                tracks['shin'] = f['lk']
    shift = background(stage_0_view)
    if shift is not None:
        offset = np.column_stack([np.interp(times, shift[0], s, left=np.nan, right=np.nan) for s in shift[1].T])
        offset -= np.nanmean(offset, axis=0)
        tracks = {name: px - offset for name, px in tracks.items()}
    feet = foot_motion(times, xy, usable, inverse, fs)
    forward = {}
    for name, px in tracks.items():
        ap = px @ inverse[0]
        ap[feet] = np.nan
        forward[name] = gappy_highpass(times, ap, fs)
    shifts = dict(nominal=0., bound_minus=-view.clock_uncertainty_s, bound_plus=view.clock_uncertainty_s,
                  global_minus=-SETTINGS['global_clock_shift_s'], global_plus=SETTINGS['global_clock_shift_s'])
    gridded = {s: {name: to_grid(times + delta, ap, grid) for name, ap in forward.items()} for s, delta in shifts.items()}
    info = dict(camera=view.camera, axis_condition=float(np.linalg.cond(axes)), metres_per_pixel=float(np.linalg.norm(inverse[0])),
                foot_masked_fraction=float(feet.mean()), background_subtracted=shift is not None, clock_uncertainty_s=float(view.clock_uncertainty_s),
                tracks=','.join(sorted(forward)))
    return dict(info=info, gridded=gridded), 'used'


def fuse(views, shift):
    """Inverse-variance combination of views. Returns forward displacement (T, 3) and squared m/px scale."""
    values, scale2 = [], []
    for name in TRACKS:
        stack = [(v['gridded'][shift][name], v['info']['metres_per_pixel'] ** -2) for v in views if name in v['gridded'][shift]]
        if not stack:
            values.append(np.full(len(next(iter(views))['gridded'][shift]['pelvis']), np.nan))
            scale2.append(np.ones_like(values[-1]))
            continue
        x = np.array([s for s, _ in stack])
        w = np.array([w for _, w in stack])[:, None] * np.isfinite(x)
        total = w.sum(0)
        with np.errstate(invalid='ignore', divide='ignore'):
            values.append(np.where(total > 0, (w * np.nan_to_num(x)).sum(0) / total, np.nan))
            scale2.append(np.where(total > 0, 1 / total, 1.))
    return np.column_stack(values), np.column_stack(scale2)


def cross_view(meta, views):
    rows = []
    for name in TRACKS:
        series = [(v['info']['camera'], v['gridded']['nominal'][name]) for v in views if name in v['gridded']['nominal']]
        for i in range(len(series)):
            for j in range(i + 1, len(series)):
                a, b = series[i][1], series[j][1]
                good = np.isfinite(a) & np.isfinite(b)
                if good.sum() < 60:
                    continue
                rows.append(meta | dict(track=name, camera_a=series[i][0], camera_b=series[j][0], samples=int(good.sum()),
                                        correlation=float(np.corrcoef(a[good], b[good])[0, 1]), rms_ratio=float(np.std(a[good]) / np.std(b[good]))))
    return rows


def imu_grid(trial, sensor, signal, axis, grid):
    out = np.full(len(grid), np.nan)
    if sensor not in trial['sensors']:
        return out
    fs, times = trial['fs'], trial['video_t']
    values = trial['sensors'][sensor]['values'][signal][:, axis]
    valid = trial['valid'] & trial['sensors'][sensor]['valid'] & np.isfinite(values)
    for run in runs(valid):
        if run.stop - run.start < 2.5 * fs:
            continue
        x = bandpass(values[run], fs, SETTINGS['highpass_hz'], SETTINGS['imu_lowpass_hz'])
        inside = (grid >= times[run][0]) & (grid <= times[run][-1])
        out[inside] = np.interp(grid[inside], times[run], x)
    return out


def noise_floor(trial, sensor):
    """Gyro pitch-rate SD in the bend band and the white-noise SD implied by its 15–40 Hz floor (rad/s)."""
    if sensor not in trial['sensors']:
        return np.nan, np.nan, None
    fs = trial['fs']
    values = trial['sensors'][sensor]['values']['Gyroscope'][:, 1]
    valid = trial['valid'] & trial['sensors'][sensor]['valid'] & np.isfinite(values)
    sl = pilot.longest(valid)
    if sl.stop - sl.start < 10 * fs:
        return np.nan, np.nan, None
    f, power = welch(values[sl] - values[sl].mean(), fs, nperseg=int(4 * fs))
    low, high = SETTINGS['noise_floor_hz']
    floor = np.mean(power[(f >= low) & (f <= min(high, fs / 2 - 1))])
    width = SETTINGS['bend_band_hz'][1] - SETTINGS['bend_band_hz'][0]
    return float(np.std(bandpass(values[sl], fs, *SETTINGS['bend_band_hz']))), float(np.sqrt(floor * width)), sl


def geometry(row, side):
    with np.load(Path(row['clip']) / 'simulation/kinematics.npz') as k:
        joints = k['joints']
    stature, mesh = row['height_m'], row['mesh_height_m']
    joints = joints * (stature / mesh if np.isfinite(stature) and np.isfinite(mesh) else 1.)
    leg = LEGS[side]
    hip = joints[:, [1, 2]].mean(1)
    height = lambda j: float(np.median(joints[:, j, 2] - hip[:, 2]))
    shin = float(np.median(np.linalg.norm(joints[:, leg['knee']] - joints[:, leg['ankle']], axis=1)))
    thigh = float(np.median(np.linalg.norm(joints[:, leg['hip']] - joints[:, leg['knee']], axis=1)))
    trunk = float(np.median(joints[:, [16, 17], 2].mean(1) - hip[:, 2]))
    pelvis_band, upper_band = SETTINGS['pelvis_band_height'] * trunk, SETTINGS['upper_band_height'] * trunk
    span = upper_band - pelvis_band
    lower = float(np.clip((height(6) - pelvis_band) / span, .05, .95))
    return np.array([shin, thigh, SETTINGS['shin_patch_fraction'] * shin, span, height(3), lower]), dict(trunk_hip_to_shoulder_m=trunk, spine2_height_m=height(6))


def prepare(job):
    """All inputs for one clip. Returns (meta, status, clip)."""
    row, stage_0_views, archived_views = job
    meta = {key: row[key] for key in pilot.CLIP_KEYS}
    real, baseline = pilot.load_pair(row)
    fs, times = real['fs'], real['video_t']
    # Scoring inputs: identical to run_stage_2.prepare.
    real_lumbar, frozen = real['sensors'][pilot.LUMBAR], baseline['sensors'][pilot.LUMBAR]
    valid = real['valid'] & baseline['valid'] & real_lumbar['valid'] & frozen['valid']
    signals = np.column_stack([real_lumbar['values']['Accelerometer'][:, 0], real_lumbar['values']['Gyroscope'][:, 1], frozen['values']['Accelerometer'][:, 0], frozen['values']['Gyroscope'][:, 1]])
    sl = pilot.longest(valid & np.isfinite(signals).all(axis=1))
    duration = (sl.stop - sl.start) / fs
    if duration < SETTINGS['minimum_scoring_s']:
        return meta, 'less_than_ten_seconds_of_paired_lumbar', None
    scoring_times = times[sl]
    actual, pitch, original, original_pitch = pilot.centered(signals[sl], fs).T
    sternum = pilot.sensor_pitch(real, pilot.CHEST, scoring_times)
    # Camera inputs.
    grid = np.arange(times[0], times[-1] + 1e-9, 1 / SETTINGS['model_hz'])
    stature = row['height_m'] if np.isfinite(row['height_m']) else SETTINGS['nominal_stature_m']
    sides = []
    for v in archived_views:
        path = SHINS / f'{v.view_id}.json'
        if path.is_file():
            info = json.loads(path.read_text())
            if info.get('status') == 'prepared':
                sides.append(info['side'])
    side = max(['left', 'right'], key=lambda s: (sides.count(s), s == 'left'))
    background_views = {d['row'].camera: d for d in view_data(row, stage_0_views, pilot.RUN)} if stage_0_views else {}
    views, decisions = [], []
    for v in archived_views:
        result, status = camera_view(v, background_views.get(v.camera), side, stature, grid)
        decisions.append(meta | dict(camera=v.camera, status=status) | (result['info'] if result else {}))
        if result:
            views.append(result)
    if not views:
        return meta | dict(views=decisions), 'missing_camera_tracks', None
    camera = {shift: fuse(views, shift) for shift in SHIFTS}
    window = (grid >= scoring_times[0]) & (grid <= scoring_times[-1])
    coverage = np.isfinite(camera['nominal'][0][window]).mean(axis=0)
    if coverage.min() < SETTINGS['minimum_track_fraction']:
        return meta | dict(views=decisions, camera_coverage=coverage.tolist()), 'insufficient_camera_coverage', None
    shape, details = geometry(row, side)
    leg = LEGS[side]
    imu = np.column_stack([imu_grid(real, pilot.LUMBAR, 'Accelerometer', 0, grid), imu_grid(real, pilot.LUMBAR, 'Gyroscope', 1, grid),
                           imu_grid(real, pilot.CHEST, 'Gyroscope', 1, grid), imu_grid(real, leg['thigh'], 'Gyroscope', 1, grid),
                           imu_grid(real, leg['shin'], 'Gyroscope', 1, grid)])
    Y = np.column_stack([camera['nominal'][0], imu])
    scale2 = np.column_stack([camera['nominal'][1], np.ones_like(imu)])
    axes = {sensor: np.column_stack([imu_grid(real, sensor, 'Gyroscope', k, grid) for k in range(3)]) for sensor in [pilot.LUMBAR, pilot.CHEST, leg['thigh'], leg['shin']]}
    floors = {sensor: noise_floor(real, sensor)[:2] for sensor in [pilot.LUMBAR, pilot.CHEST]}
    lumbar_raw = real['sensors'][pilot.LUMBAR]['values']['Gyroscope'][:, 1]
    sternum_raw = real['sensors'][pilot.CHEST]['values']['Gyroscope'][:, 1]
    both = real['valid'] & real_lumbar['valid'] & real['sensors'][pilot.CHEST]['valid'] & np.isfinite(lumbar_raw) & np.isfinite(sternum_raw)
    joint = pilot.longest(both)
    bend_sd = float(np.std(bandpass(lumbar_raw[joint] - sternum_raw[joint], fs, *SETTINGS['bend_band_hz']))) if joint.stop - joint.start > 10 * fs else np.nan
    clip = dict(meta=meta | dict(side=side), grid=grid, Y=Y, scale2=scale2, geometry=shape, geometry_details=details,
                camera_shifts={s: camera[s] for s in SHIFTS}, gyro_axes=axes, noise=dict(lumbar=floors[pilot.LUMBAR], sternum=floors[pilot.CHEST], bend_sd=bend_sd),
                scoring=dict(times=scoring_times, fs=fs, side=side, duration=duration, actual=actual, pitch=pitch, sternum=sternum, frozen=original, frozen_pitch=original_pitch),
                cross_view=cross_view(meta, views), views=decisions, camera_coverage=coverage)
    return meta | dict(side=side, duration_s=duration, views_used=len(views), camera_coverage_min=float(coverage.min())), 'scored', clip
