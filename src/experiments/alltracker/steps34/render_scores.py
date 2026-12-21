"""Evaluate AllTracker and the frozen estimators against analytical AP sway from the renderer."""

import json

import cv2
import numpy as np
import pandas as pd

from scenes import CASES, FPS, SECONDS, TIMES, WORK, truth
from models import G, RESULTS, SOURCE, STRIDE, adapt, corr, estimate, fold_for, matrices, predict, rmse, score_band
from numerical import rows_for_motion
from inputs import PARTS


def harmonic(t, y, f):
    phase = 2 * np.pi * f * t
    design = np.column_stack([np.ones(len(t)), t - t.mean(), np.sin(phase), np.cos(phase)])
    b = np.linalg.lstsq(design, y, rcond=None)[0]
    return b[2] + 1j * b[3]


def verify_scene(folder, scene):
    # At the sensor, resolve world acceleration and gravity along the rotated forward axis.
    dt = .0001
    x, q, acc, pitch = truth(np.arange(0., 4., dt), scene)
    y = scene['lever'] * np.cos(q) - scene['lumbar_z'] * np.sin(q)
    ddx = np.gradient(np.gradient(x, dt), dt)
    ddy = np.gradient(np.gradient(y, dt), dt)
    reference = ddx * np.cos(q) - (ddy + G) * np.sin(q)
    np.testing.assert_allclose(acc[2:-2], reference[2:-2], atol=.000025)
    np.testing.assert_allclose(pitch[2:-2], np.gradient(q, dt)[2:-2], atol=.000002)
    cap = cv2.VideoCapture(str(folder / 'input.mp4'))
    center = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # The silhouette at chest height gives a tracker-independent check of screen direction.
        band = frame[170:275, 300:660].astype(float)
        weight = np.maximum(0., 175. - band.mean(2))
        center.append(np.average(np.arange(weight.shape[1]), weights=weight.sum(0)))
    cap.release()
    assert len(center) == len(TIMES)
    screen_r = corr(truth(TIMES, scene)[0], np.asarray(center))
    if scene['mm'] >= 5:
        assert screen_r > .9, (folder, screen_r)
    return screen_r


def evaluate(folder, mm, hz):
    scene = json.loads((folder / 'scene.json').read_text())
    assert (mm, hz) == (scene['mm'], scene['hz'])
    screen_r = verify_scene(folder, scene)
    pixel = scene['metres_per_pixel']
    shape = np.array(scene['geometry'])
    with np.load(WORK / 'alltracker' / (folder.name + '.npz')) as data:
        ticks = data['times']
        np.testing.assert_allclose(ticks, TIMES[::STRIDE], atol=1e-6)
        sites = [list(PARTS).index(site) for site in ['7450', '6360', '7490']]
        delta = data['alltracker'][:, sites, 0].astype(float)
    assert np.isfinite(delta[1:]).all()
    delta[0] = 0.
    path = pixel * np.cumsum(delta, axis=0)
    t = TIMES[:(len(ticks) - 1) * STRIDE + 1]
    positions = np.column_stack([np.interp(t, ticks, series) for series in path.T])
    positions -= positions.mean(0)
    clip = dict(video=positions[:, None], pixel=np.array([pixel]), geometry=shape)
    fold = adapt(clip, fold_for())
    gain = pd.read_csv(SOURCE / 'gains.csv').set_index('subject').loc[fold['subject'], 'gain']
    x, angle, acc, rate = truth(t, scene)
    targets = predict.bands(np.column_stack([acc, rate, x, angle]))[:, 0]
    keep = (t >= 2.) & (t < SECONDS - 2.)
    tc = t[keep]
    lean = positions[:, 1] / shape[:2].sum()
    simple = np.column_stack([predict.tilted_imu(lean), lean * (shape[0] + shape[1] + shape[4]), lean])
    simple = predict.bands(gain * simple)[:, 0]
    tracked = harmonic(tc, positions[keep, 1], hz)
    meta = dict(scene=folder.name, mm=mm, hz=hz, screen_r=screen_r, camera_samples=len(ticks), pelvis_mm=1000 * abs(tracked) if mm else np.nan)
    meta.update(pelvis_gain=1000 * abs(tracked) / mm if mm else np.nan, pelvis_phase=np.angle(tracked, deg=True) if mm else np.nan, pelvis_sd_mm=1000 * positions[keep, 1].std())
    waves = dict(time=t, target=targets, tracks=positions, gain=simple, keep=keep)
    records = []
    for method in ['gain', 'correlated', 'personal']:
        output = simple.copy()
        if method != 'gain':
            params = matrices(clip, fold, method)
            mean, cov, gains = estimate(clip, params)
            rows = rows_for_motion(params[3])
            output = predict.bands(mean @ rows.T)[:, 0]
            waves[method] = output
        for k, key in enumerate(['acc', 'pitch', 'position', 'angle']):
            target, predicted = targets[keep, k], output[keep, k]
            true_amp = harmonic(tc, target, hz)
            amp = harmonic(tc, predicted, hz)
            ratio = amp / true_amp if mm else np.nan
            row = meta | dict(method=method, channel=key, true_amplitude=abs(true_amp) if mm else np.nan, amplitude=abs(amp) if mm else np.nan)
            row.update(gain=abs(ratio), phase=np.angle(ratio, deg=True), rmse=rmse(predicted - target), true_rms=rmse(target), predicted_rms=rmse(predicted), r=corr(predicted, target))
            if method != 'gain' and k < 2:
                value, half, noisy = score_band(mean, cov, gains, rows[k], params[4][k - 2])
                np.testing.assert_allclose(value[keep], predicted, atol=1e-9)
                row.update(coverage=np.mean(abs(predicted - target) <= half[keep]), width=2 * half[keep].mean(), recorded_width=2 * noisy[keep].mean())
                waves[method + '_' + key + '_half'] = half
            records.append(row)
    np.savez_compressed(RESULTS / (folder.name + '.npz'), **waves)
    return records


def main():
    cv2.setNumThreads(1)
    records = [row for scene in CASES for row in evaluate(*scene)]
    table = pd.DataFrame(records)
    assert len(table) == 19 * 3 * 4
    table.to_csv(RESULTS / 'rendered.csv', index=False)
    fields = ['mm', 'hz', 'screen_r', 'pelvis_gain', 'gain', 'phase', 'rmse', 'r', 'coverage', 'width']
    print(table.query("method=='personal' and channel=='acc'")[fields].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
