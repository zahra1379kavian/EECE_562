"""Cache video observations on the frozen paired windows, without reading worn signals."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
PROJECT = Path(os.environ.get('FALL_PROJECT', Path.home() / 'fall_project')).expanduser().resolve()
BASE = PROJECT / 'reconstruct_sensors_by_camera/stupid idea/extension_corrected/method1_fixed/paper'
sys.path.insert(0, str(BASE))
import model as archive
from stage_3.walking import view_geometry
from types import SimpleNamespace

p = archive.p
SITES = archive.SITES
SOURCES = [Path(__file__), BASE / 'model.py', BASE.parent / 'pipeline.py', BASE.parent / 'stage7/experiment.py', p.EXT / 'stage_3/walking.py', p.EXT / 'motion.py', p.EXT / 'stage_0/background.py']
FS = 30.
WORKERS = int(os.getenv('WORKERS', 10))


def catalog():
    table = archive.catalog(True)
    ref = pd.read_csv(archive.OUT / 'virtual_imu_catalog.csv')
    table = table.merge(ref[['clip_id', 'samples', 'virtual_imu']], on='clip_id', validate='one_to_one')
    assert len(table) == len(ref) == 1040
    return table.sort_values(['cohort', 'task', 'subject', 'clip_id'])


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def prepare(row):
    name = row['clip_id']
    root, frames = archive.cameras(row)
    path = OUT / 'cache' / (name + '.pkl')
    files = [Path(row['clip']) / 'simulation/kinematics.npz', Path(row['simulated_imu'])]
    for view in frames.view_id:
        files.extend([archive.TRACKING / (view + '.npz'), root / 'tracks' / (view + '.npz')])
    identity = sha256((CODE + str(row) + frames.to_csv(index=False)).encode())
    for file in files:
        identity.update(digest(file).encode())
    stamp = identity.hexdigest()
    if path.exists():
        cached = p.read(path)
        if cached['stamp'] == stamp:
            return cached['info']
    body = p.original(row)
    t = body['video_t']
    assert len(t) == row['samples'] and np.all(np.diff(t) > 0)
    grid = t[0] + np.arange(int(np.ceil((t[-1] - t[0]) * FS)) + 1) / FS
    raw, kin = archive.fusion.body(row)
    pos = p.interp(grid, kin['times'], np.stack([kin[s + '_position'] for s in SITES], 1))
    quat = np.stack([body['sensors'][s]['values']['Orientation'] for s in SITES], 1)
    assert np.isfinite(pos).all() and np.isfinite(quat).all()
    views = p.view_data(row, [SimpleNamespace(**v) for v in frames.to_dict('records')], root)
    assert len(views) == len(frames)
    cameras = []
    for view in views:
        geo = view_geometry(row, view, raw)
        if geo is None:
            continue
        with np.load(archive.TRACKING / (view['row'].view_id + '.npz')) as f:
            times, ix, delta = f['times'], f['indices'], f['alltracker'].astype(float)
        np.testing.assert_allclose(times, view['t'][ix], atol=1e-6, rtol=0)
        bg = np.cumsum(np.nan_to_num(view['background']), axis=0)[ix]
        zoom = np.cumsum(np.nan_to_num(geo['zoom_motion']), axis=0)[ix]
        if row['task'] == 'sway':
            # A stationary camera can have a moving background patch. Do not turn it into body motion.
            if np.linalg.norm(np.ptp(bg, axis=0)) > .05 * np.median(geo['factors']):
                bg[:] = 0
            zoom[:] = 0
        step = delta[1:] - np.diff(bg, axis=0)[:, None] - np.diff(zoom, axis=0)
        scale = geo['factors'][ix[1:]]
        use = (times[:-1] >= grid[0]) & (times[1:] <= grid[-1]) & (np.diff(times) < .14) & (np.diff(times) > 0)
        endpoints = np.column_stack([times[:-1], times[1:]])[use]
        measured = step[use] / scale[use, None, None]
        cameras.append(dict(P=geo['axes'], times=endpoints, d=measured, scale=scale[use], camera=view['row'].camera))
    counts = np.zeros(15, int)
    for cam in cameras:
        counts += np.isfinite(cam['d']).all(2).sum(0)
    info = {k:row[k] for k in p.CLIP_KEYS}
    info.update(stamp=stamp, samples=len(t), views=len(views), projections=len(cameras), **dict(zip(SITES, counts)))
    p.dump(path, dict(t=t, grid=grid, pos=pos, quat=quat, cameras=cameras, stamp=stamp, info=info))
    return info


CODE = ''.join(map(digest, SOURCES))


if __name__ == '__main__':
    (OUT / 'cache').mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    records = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for x in pool.map(prepare, catalog().to_dict('records')):
            records.append(x)
            if len(records) % 40 == 0:
                print(len(records), round(time.monotonic() - start, 1), x['clip_id'], flush=True)
    pd.DataFrame(records).to_csv(OUT / 'inputs.csv', index=False)
