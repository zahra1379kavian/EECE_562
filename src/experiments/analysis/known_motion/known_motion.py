"""15-site standing BMIR on the original imposed motions and rendered AP videos."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.fft import dct, idct

from paths_bmir import BIO, CACHE, HERE, STEPS, digest

# The two original experiments have separate modules both named inputs.
sys.path.insert(0, str(STEPS))
import models
import numerical as sim
import scenes
from inputs import PARTS
from render_scores import harmonic
del sys.modules['inputs']
sys.path.insert(0, str(BIO))
import skeleton as sk
from gaussian import smooth
from inputs import SITES

assert SITES == list(PARTS) and sk.G[2] == models.G
CFG = json.loads((BIO / 'results/settings.json').read_text())['selected']['sway']
NAMES = ['Lumbar', 'Sternum', 'Forehead', 'L thigh', 'R thigh', 'L shank', 'R shank',
         'L foot', 'R foot', 'L upper arm', 'R upper arm', 'L wrist', 'R wrist',
         'L hand', 'R hand']
FOLDS = sorted(p.stem for p in (models.SOURCE / 'folds').glob('*.json'))
assert len(FOLDS) == 34
WORKERS = int(os.getenv('WORKERS', '8'))


@lru_cache(None)
def template():
    with np.load(CACHE / 'template.npz') as f:
        return f['joints'], np.stack([f[s] for s in SITES])


def project_band(x):
    spec = dct(x, axis=0, norm='ortho')
    band = models.predict.band_bins(len(x))[0]
    spec[:band.start] = 0
    spec[band.stop:] = 0
    return idct(spec, axis=0, norm='ortho')


def camera(grid, idx, axes, d, scale):
    edges = np.column_stack([grid[idx[:-1]], grid[idx[1:]]])
    return dict(times=edges, P=axes, d=d, scale=np.full(len(edges), scale))


def reconstruct(clip, fold, data, pose_noise=None):
    """Use the standing blocks on a single synthetic clock, with no native IMU padding."""
    fold = models.adapt(clip, fold)
    params = models.matrices(clip, fold)
    mean = models.estimate(clip, params)[0]
    n = len(mean)
    core = dict(geometry=clip['geometry'], side='left', beta=fold['scale']['theta'][10:12])
    frame = sk.basis(data)
    angles = sk.relative_angles(data, frame) if pose_noise is None else np.zeros((n, 15, 3))
    B, observations = sk.angular_map(core, angles, data, frame)
    if pose_noise is not None:
        # Relative pose, residual roll and yaw are zero for these prescribed drives.
        np.testing.assert_allclose(observations, 0, atol=1e-12)
        observations = pose_noise
    J = sk.position_map(core, B, data['joints'].mean(0) @ frame, data['pos'].mean(0) @ frame)
    sway = sk.lateral(data, frame, CFG)[0]
    pose = smooth(observations, CFG['rate'], .007, CFG['noise'])[0]
    x = np.concatenate([mean[:, :12].reshape(n, 4, 3), sway.transpose(0, 2, 1),
                        pose.transpose(0, 2, 1)], axis=1)
    H = sk.standing_map(B, J)
    signals = (x.reshape(n, -1) @ H.reshape(90, -1).T).reshape(n, 15, 6)
    np.testing.assert_allclose(signals[:, 0, [0, 4]], mean @ params[3][-2:].T, atol=1e-10)
    return project_band(signals)


def simulation_geometry():
    """Vertical symmetric legs and split trunk, with template head and arm levers."""
    j, pos = [a.copy() for a in template()]
    shin, thigh, patch, span, height, _ = sim.SHAPE
    hip = shin + thigh
    shift = np.array([0., 0., hip + span]) - pos[1]
    j[12:] += shift
    pos[[1, 2, 9, 10, 11, 12, 13, 14]] += shift
    pos[0] = [0., 0., hip + height]
    for k, y in enumerate([.09, -.09]):
        pos[7+k] -= j[7+k] - [0., y, 0.]
        j[7+k], j[4+k], j[1+k] = [0., y, 0.], [0., y, shin], [0., y, hip]
        pos[5+k], pos[3+k] = [0., y, patch], [0., y, shin + .52 * thigh]
    return j, pos


def forced_reference(case, pos):
    """Independent small-angle segment displacements. Never use BMIR estimates as truth."""
    shin, thigh, _, span, height, share = sim.SHAPE
    lower = .005 if case in ('tilt', 'combined', 'bend') else 0.
    hip = (.005 if case in ('translation', 'combined') else 0.) - height * lower
    if case == 'bend':
        hip = 0.
    leg = hip / (shin + thigh)
    upper = -share * lower / (1 - share) if case == 'bend' else lower
    chest = hip + span * (share * lower + (1 - share) * upper)
    angle = np.array([lower, upper, upper, leg, leg, leg, leg, 0., 0.] + [upper] * 6)
    lever = np.zeros((15, 3))
    lever[0, 0] = hip + height * lower
    lever[3:7, 0] = pos[3:7, 2] * leg
    for s in [1, 2, *range(9, 15)]:
        lever[s] = [chest + upper * (pos[s, 2] - pos[1, 2]), 0., -upper * (pos[s, 0] - pos[1, 0])]
    w = np.pi
    phase = w * sim.T[:, None]
    delta = np.cos(phase)[:, :, None] * lever
    truth = np.zeros((sim.N, 15, 6))
    truth[:, :, :3] = -w**2 * delta
    truth[:, :, 0] -= models.G * np.cos(phase) * angle
    truth[:, :, 4] = -w * np.sin(phase) * angle
    np.testing.assert_allclose(truth[:, 0, [0, 4]], sim.forced(case)[1][:, :2], atol=1e-13)
    return delta, truth


def sagittal_noise(trial):
    # Reproduce the original random stream, including the unused motion states.
    rng = np.random.default_rng([sim.SEED, trial, 0])
    fold = models.fold_for()
    fold['personal'] = dict(theta=fold['prior']['mean'])
    a, q, p, h, v = models.matrices(sim.BASE, fold)
    x = np.empty((sim.N, len(a)))
    x[0] = np.linalg.cholesky(p) @ rng.normal(size=len(a))
    innovations = rng.normal(size=x.shape) @ np.linalg.cholesky(q).T
    for i in range(1, sim.N):
        x[i] = a @ x[i - 1] + innovations[i]
    noise = rng.normal(size=(sim.N, len(v))) * np.sqrt(v)
    return x[:, 12:] @ h[:-2, 12:].T + noise[:, :-2], fold


def forced(trial):
    j, pos = simulation_geometry()
    n = sim.N
    idx = np.arange(0, n, sim.STRIDE)
    error, fold = sagittal_noise(trial)
    rng = np.random.default_rng([sim.SEED, trial, 2])
    residual = rng.normal(0., CFG['noise'], (n, 41))
    residual -= residual.mean(0)
    jitter = rng.normal(size=(3, len(idx)-1, 15, 2))
    records = []
    for case in sim.DRIVES:
        tracks, _ = sim.forced(case)
        video = tracks + error
        video -= video[::sim.STRIDE].mean(0)
        clip = sim.BASE | dict(video=video.reshape(n, 3, 3))
        delta, truth = forced_reference(case, pos)
        views = []
        for az, pixel, e in zip(np.radians([45., 90., 135.]), sim.PIXEL, jitter):
            axes = np.array([[np.sin(az), -np.cos(az), 0.], [0., 0., -1.]])
            d = np.diff(delta[idx], axis=0) @ axes.T
            sd = np.sqrt((CFG['pixels'] * pixel)**2 + .01 * (d**2).sum(2))
            views.append(camera(sim.T, idx, axes, d + sd[..., None] * e, 1 / pixel))
        data = dict(grid=sim.T, pos=np.broadcast_to(pos, (n, 15, 3)),
                    joints=np.broadcast_to(j, (n, len(j), 3)), cameras=views)
        estimate = reconstruct(clip, fold, data, residual)
        if case == 'bend':
            hidden = estimate[:, 0, [0, 4]]
        if case == 'still':
            np.testing.assert_array_equal(hidden, estimate[:, 0, [0, 4]])
        records.extend(scores(estimate, project_band(truth), dict(case=case, trial=trial)))
    return records


def scores(prediction, target, meta, time=None):
    assert target.shape == prediction.shape and target.shape[1:] == (15, 6)
    assert np.isfinite(prediction).all() and np.isfinite(target).all()
    result = [dict(meta, site=name) for name in NAMES]
    for key, cols in [('force', slice(3)), ('rate', slice(3, 6)),
                      ('ap', slice(0, 1)), ('pitch', slice(4, 5))]:
        x, y = prediction[:, :, cols], target[:, :, cols]
        a, b = x - x.mean(0), y - y.mean(0)
        def rms(z):
            return np.sqrt((z**2).mean((0, 2)))
        denom = rms(a) * rms(b)
        r = np.divide((a*b).mean((0, 2)), denom, out=np.full(15, np.nan),
                      where=(rms(a) > 1e-11) & (rms(b) > 1e-11))
        measures = dict(true=rms(y), predicted=rms(x), rmse=rms(x-y), r=r)
        if time is not None and key in ('ap', 'pitch'):
            gain = np.full(15, np.nan)
            if meta['mm']:
                amplitude = abs(harmonic(time, y[:, :, 0], meta['hz']))
                fitted = abs(harmonic(time, x[:, :, 0], meta['hz']))
                np.divide(fitted, amplitude, out=gain, where=amplitude > 1e-11)
            measures['gain'] = gain
        for label, values in measures.items():
            for row, v in zip(result, values):
                row[key + '_' + label] = v
    return result


def check_forced(table):
    assert len(table) == len(sim.DRIVES) * sim.REPEATS * 15
    assert not table.duplicated(['case', 'trial', 'site']).any()
    reference = pd.read_csv(STEPS / 'results/simulation_trials.csv')
    original = reference[reference.case.isin(sim.DRIVES)].set_index(['case', 'trial']).sort_index()
    lumbar = table[table.site == 'Lumbar'].set_index(['case', 'trial']).sort_index()
    assert original.index.equals(lumbar.index)
    for signal, key in [('ap', 'acc'), ('pitch', 'pitch')]:
        for col, old in [('true', 'true_rms'), ('predicted', 'pred_rms'), ('rmse', 'rmse'), ('r', 'r')]:
            np.testing.assert_allclose(lumbar[signal+'_'+col], original[key+'_'+old], atol=1e-9, rtol=1e-8)
    feet = table.site.str.endswith('foot')
    still = table.case == 'still'
    assert table.loc[feet | still, ['force_r', 'rate_r']].isna().all().all()
    for key in ('force', 'rate', 'ap', 'pitch'):
        assert table[key + '_r'].notna().equals(table[key + '_true'] > 1e-11)
    assert table.loc[feet | still, ['force_true', 'rate_true']].eq(0).all().all()
    print('200 paired lumbar checks passed. All sites complete.', flush=True)


def run_forced():
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame([row for batch in pool.map(forced, range(sim.REPEATS)) for row in batch])
    check_forced(table)
    table.to_csv(CACHE / 'simulation_trials.csv.gz', index=False)
    summary = table.drop(columns='trial').groupby(['case', 'site'], sort=False).mean()
    summary.to_csv(HERE / 'simulated_sites.csv', float_format='%.10g')
    print(summary.groupby(level='case')[['force_rmse','force_r','rate_rmse','rate_r']].median())


def rendered_reference(t, scene):
    """Pitch about the ankle line, including the renderer's taper over the first 18 cm."""
    pos = template()[1]
    z, h = pos[:, 0], pos[:, 2]
    taper = np.clip(h / .18, 0., 1.)
    x, q, ap, dq = scenes.truth(t, scene)
    pivot = scene['lumbar_z']
    den = scene['lever'] * np.cos(q) - pivot * np.sin(q)
    ddq = (-(2*np.pi*scene['hz'])**2 * x + (x+pivot) * dq**2) / den
    angle, rate, accel = [u[:, None] * taper for u in (q, dq, ddq)]
    out = np.zeros((len(t), 15, 6))
    out[:, :, 0] = h * accel - z * rate**2 - models.G * np.sin(angle)
    out[:, :, 2] = -z * accel - h * rate**2 + models.G * (np.cos(angle) - 1.)
    out[:, :, 4] = rate
    np.testing.assert_allclose(out[:, 0, 0], ap, atol=1e-7)
    np.testing.assert_allclose(out[:, 0, 4], dq, atol=1e-12)
    np.testing.assert_array_equal(out[:, 7:9], 0.)
    return out


def check_reference(scene):
    """Check all sites by differentiating world positions rather than the IMU formula."""
    dt = 1e-4
    t = np.arange(0, 4, dt)
    z, h = template()[1][:, [0, 2]].T
    x = .001 * scene['mm'] * np.sin(2 * np.pi * scene['hz'] * t)
    angle = scenes.lean(x, scene['lever'], scene['lumbar_z'])[:, None] * np.clip(h / .18, 0., 1.)
    c, s = np.cos(angle), np.sin(angle)
    ax = np.diff(z*c + h*s, n=2, axis=0) / dt**2
    az = np.diff(h*c - z*s, n=2, axis=0) / dt**2 + models.G
    c, s = c[1:-1], s[1:-1]
    target = rendered_reference(t[1:-1], scene)
    np.testing.assert_allclose(ax*c - az*s, target[:, :, 0], atol=1e-5)
    np.testing.assert_allclose(ax*s + az*c - models.G, target[:, :, 2], atol=1e-5)
    np.testing.assert_allclose((angle[2:] - angle[:-2])/(2*dt), target[:, :, 4], atol=1e-6)


def video_inputs(folder, scene, height):
    with np.load(CACHE / folder.name / 'video.npz') as f:
        t = f['grid']
        ratio = scene['height'] / height
        data = dict(t=t, grid=t, joints=f['joints'] * ratio,
                    pos=np.stack([f[s+'_position'] for s in SITES], axis=1) * ratio,
                    quat=np.stack([f[s+'_orientation'] for s in SITES], axis=1))
    with np.load(scenes.WORK / 'alltracker' / (folder.name + '.npz')) as f:
        idx, ticks, increments = f['indices'], f['times'], f['alltracker'].astype(float)
    np.testing.assert_allclose(t[idx], ticks, atol=1e-6)
    np.testing.assert_array_equal(idx, np.arange(0, len(t), models.STRIDE))
    scale = scene['focal_px'] / scene['distance_m']
    az = np.radians(scene['azimuth'])
    axes = np.array([[np.sin(az), -np.cos(az), 0.], [0., 0., -1.]])
    data['cameras'] = [camera(t, idx, axes @ sk.basis(data).T, increments[1:] / scale, scale)]
    # Match the original sagittal experiment exactly, including its nominal scale.
    pixel = scene['metres_per_pixel']
    delta = increments[:, [5, 0, 1], 0].copy()
    delta[0] = 0.
    assert np.isfinite(delta).all()
    path = pixel * np.cumsum(delta, axis=0)
    positions = np.column_stack([np.interp(t, ticks, row) for row in path.T])
    positions -= positions.mean(0)
    with np.load(STEPS / 'results' / (folder.name + '.npz')) as original:
        np.testing.assert_allclose(positions, original['tracks'], atol=1e-12)
        np.testing.assert_array_equal(t, original['time'])
    clip = dict(video=positions[:, None], pixel=np.array([pixel]), geometry=np.array(scene['geometry']))
    return clip, data


def rendered(job):
    (folder, mm, hz), height = job
    scene = json.loads((folder / 'scene.json').read_text())
    assert (mm, hz) == (scene['mm'], scene['hz'])
    check_reference(scene)
    clip, data = video_inputs(folder, scene, height)
    t = data['grid']
    keep = (t >= 2.) & (t < 10.)
    assert keep.sum() == 240
    target = project_band(rendered_reference(t, scene))
    rows = []
    for person in FOLDS:
        estimate = reconstruct(clip, models.fold_for(person), data)
        meta = dict(scene=folder.name, fold=person, mm=mm, hz=hz)
        rows.extend(scores(estimate[keep], target[keep], meta, t[keep]))
        if person == 'Sub001':
            with np.load(STEPS / 'results' / (folder.name + '.npz')) as original:
                np.testing.assert_allclose(estimate[:, 0, [0, 4]], original['personal'][:, :2], atol=1e-9)
    print(folder.name, 'verified', len(rows), 'site and fit combinations', flush=True)
    return rows


def check_rendered(table):
    assert len(table) == 19 * 34 * 15
    assert not table.duplicated(['scene', 'fold', 'site']).any()
    stationary = table.site.str.endswith('foot') | (table.mm == 0)
    for col in ['ap_gain', 'pitch_gain', 'ap_r', 'pitch_r', 'force_r', 'rate_r']:
        assert table[col].isna().equals(stationary), col
    for col in ['force_rmse', 'rate_rmse', 'ap_rmse', 'pitch_rmse']:
        assert np.isfinite(table[col]).all()
    ref = pd.read_csv(STEPS / 'results/rendered_folds.csv').set_index(['scene', 'fold']).sort_index()
    lumbar = table[table.site == 'Lumbar'].set_index(['scene', 'fold']).sort_index()
    assert ref.index.equals(lumbar.index)
    np.testing.assert_allclose(lumbar[['ap_gain', 'ap_rmse']], ref[['gain', 'rmse']], atol=1e-9)
    print('646 paired lumbar checks passed. All sites complete.', flush=True)


def run_rendered():
    heights = []
    for folder, _, _ in scenes.CASES:
        with np.load(CACHE / folder.name / 'video.npz') as f:
            heights.append(f['mesh_height'])
    jobs = [(case, np.median(heights)) for case in scenes.CASES]
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame([row for batch in pool.map(rendered, jobs) for row in batch])
    check_rendered(table)
    table.to_csv(CACHE / 'rendered_folds.csv.gz', index=False)
    summary = table.drop(columns=['fold', 'scene']).groupby(['mm', 'hz', 'site'], sort=False).median()
    summary.to_csv(HERE / 'rendered_sites.csv', float_format='%.10g')
    print(summary.loc[(5, 1.)].round(4).to_string())


def provenance():
    import platform
    import scipy
    import subprocess
    from paths_bmir import PROJECT, BODY, COURSE, REPO
    files = [*HERE.glob('*.py'), *HERE.glob('*_sites.csv'), *STEPS.glob('*.py'), BODY,
             *BIO.glob('*.py'), BIO / 'results/settings.json', *COURSE.glob('*.py'),
             *models.SOURCE.joinpath('folds').glob('*.json'), *scenes.WORK.glob('ap*/scene.json'),
             *scenes.WORK.glob('alltracker/*.npz'), *CACHE.glob('ap*/gvhmr/status.json'),
             *CACHE.glob('ap*/video.npz'), *CACHE.glob('ap*/clip.json'), CACHE / 'template.npz',
             STEPS / 'results/simulation_trials.csv', STEPS / 'results/rendered_folds.csv']
    hashes = {str(p.relative_to(REPO) if p.is_relative_to(REPO) else 'lab/' + str(p.relative_to(PROJECT))): digest(p)
              for p in sorted(files)}
    record = dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, workers=WORKERS, settings=CFG, seed=sim.SEED,
                  analysis_device='CPU', pose_device=json.loads((CACHE / 'ap0_f0/gvhmr/status.json').read_text())['device'],
                  project_revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO, text=True).strip(),
                  lab_revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=PROJECT, text=True).strip(),
                  sha256=hashes)
    (CACHE / 'run.json').write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['simulated', 'rendered', 'all'], default='all', nargs='?')
    args = parser.parse_args()
    if args.stage != 'rendered':
        run_forced()
    if args.stage != 'simulated':
        run_rendered()
    if args.stage == 'all':
        provenance()
