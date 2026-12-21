"""Train by participant. Motion and lumbar output follow joint_model variant B."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
import torch

from likelihood import likelihood
from imu_kinematics import FS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
sys.path.insert(0, str(HERE.parent))
import joint_model as jm

START = np.r_[jm.START[:8], jm.START[11:13], 0., 0., np.zeros(3)]
BOUNDS = [(np.log(.25), np.log(30.))] * 4 + [(-11., -1.)] * 4 + [(-9., 0.), (-12., -1.)] + [(-10., 10.)] * 2 + [(np.log(.2), np.log(5.))] * 3
VARIANTS = ('white', 'correlated', 'scale')
DATA = []


def load_clips():
    clips = []
    for row in pd.read_csv(RESULTS / 'coverage.csv').query("status == 'scored'").to_dict('records'):
        with np.load(RESULTS / 'inputs' / (row['clip_id'] + '.npz')) as data:
            clips.append(row | dict(data))
    return clips


def disagreement(clip):
    y, pixel = clip['video'], clip['pixel']
    pairs = []
    for i in range(len(pixel)):
        for j in range(i):
            diff = (y[:, i] - y[:, j]) / np.hypot(pixel[i], pixel[j])
            diff -= np.nanmean(diff, axis=0)
            pairs.append([np.nanmean(diff[k:] * diff[:len(diff)-k], axis=0) for k in range(16)])
    return np.mean(pairs, axis=0) if pairs else None


def camera_noise(training):
    # For independent view errors, division by sqrt(s_i² + s_j²) gives a per-pixel residual.
    by_person = {}
    for c in training:
        if c['disagreement'] is not None:
            by_person.setdefault(c['subject'], []).append(c['disagreement'])
    cov = np.array([np.mean(values, axis=0) for values in by_person.values()])
    variance = np.median(cov[:, 0], axis=0)
    acf = np.median(cov[:, 1:] / cov[:, :1], axis=0)
    lags = np.arange(1, 16)
    pars = []
    for target in acf.T:
        def residual(x):
            return x[0] * x[1] ** lags - target

        pars.append(least_squares(residual, [.9, .95], bounds=([0., 0.], [.999, .9999])).x)
    fraction, rho = np.array(pars).T
    return dict(variance=variance.tolist(), fraction=fraction.tolist(), rho=rho.tolist(), people=len(by_person))


def matrices(theta, geometry, pixel, noise, correlated, personal=None):
    """Stack the actual cameras in each clip, with a separate AR(1) state for each view and region."""
    rate, sd = theta[:4].exp(), theta[4:8].exp()
    if personal is not None:
        size, speed = personal.exp()
        rate = torch.cat((rate[:3] * speed, rate[3:]))
        sd = torch.cat((sd[:3] * size, sd[3:]))
    a, q, p = jm.prior(dict(rate=rate, sd=sd), 1 / FS)
    base = jm.observation_matrix(theta[10:12], geometry, True)
    views = pixel.shape[1]
    camera = (base[:, :3] * theta[12:15].exp()[None, :, None]).repeat(1, views, 1)
    h = torch.cat((camera, base[:, 3:5]), dim=1)
    variance = torch.tensor(noise['variance']).repeat(views)
    if correlated:
        rho = torch.tensor(noise['rho']).repeat(views)
        bias = variance * torch.tensor(noise['fraction']).repeat(views)
        variance = variance - bias
        a = torch.block_diag(a, rho.diag())
        q = torch.block_diag(q, (bias * (1 - rho.square())).diag())
        p = torch.block_diag(p, bias.diag())
        mapping = torch.diag_embed(pixel.repeat_interleave(3, dim=1))
        h = torch.cat((h, torch.nn.functional.pad(mapping, (0, 0, 0, 2))), dim=2)
    video = pixel.repeat_interleave(3, dim=1).square() * variance
    imu = theta[8:10].exp().square().expand(len(pixel), 2)
    return a, q, p, h, torch.cat((video, imu), dim=1)


def batches(clips, video_only):
    groups = {}
    for clip in clips:
        groups.setdefault(len(clip['pixel']), []).append(clip)
    for group in groups.values():
        geometry = torch.tensor(np.stack([c['geometry'] for c in group]))
        pixel = torch.tensor(np.stack([c['pixel'] for c in group]))
        ys = []
        for clip in group:
            y = clip['video'].reshape(len(clip['video']), -1)
            ys.append(np.ascontiguousarray(y if video_only else np.column_stack((y, clip['actual']))))
        yield geometry, pixel, ys


def optimize(clips, noise, variant, start, prior=None):
    personal = variant == 'personal'
    data = list(batches(clips, personal))
    count = sum(np.isfinite(y).sum() for _, _, ys in data for y in ys)
    if personal:
        initial = np.zeros(2)
        bounds = [(-2.3, 2.3), (-1.6, 1.6)]
    else:
        initial = start if variant == 'scale' else start[:12]
        bounds = BOUNDS[:len(initial)]

    def objective(values):
        z = torch.tensor(values, requires_grad=True)
        theta = torch.tensor(start) if personal else torch.cat((z, torch.zeros(15 - len(z))))
        cost = 0.
        chain = 0.
        for geometry, pixel, ys in data:
            tensors = matrices(theta, geometry, pixel, noise, variant != 'white', z if personal else None)
            a, q, p, h, v = [x.detach().numpy() for x in tensors]
            grad = [np.zeros_like(x) for x in (a, q, p, h, v)]
            for i, y in enumerate(ys):
                m = y.shape[1]
                ll, da, dq, dp, dh, dv = likelihood(y, a, q, p, h[i, :m], v[i, :m])
                cost -= ll
                grad[0] -= da
                grad[1] -= dq
                grad[2] -= dp
                grad[3][i, :m] -= dh
                grad[4][i, :m] -= dv
            chain += sum((tensor * torch.from_numpy(g)).sum() for tensor, g in zip(tensors, grad))
        chain.backward()
        derivative = z.grad.numpy()
        if prior is not None:
            diff = values - prior[0]
            cost += .5 * np.sum((diff / prior[1]) ** 2)
            derivative += diff / prior[1] ** 2
        return cost / count, derivative / count

    options = dict(maxiter=160, ftol=1e-10, gtol=1e-6, maxcor=18)
    result = minimize(objective, initial, method='L-BFGS-B', jac=True, bounds=bounds, options=options)
    params = result.x if personal else np.r_[result.x, np.zeros(15 - len(result.x))]
    assert np.isfinite(result.fun) and np.isfinite(params).all()
    return dict(theta=params.tolist(), nll=result.fun * count, evaluations=result.nfev, success=bool(result.success), message=result.message)


def fit_subject(subject):
    start_time = time.time()
    people = sorted({c['subject'] for c in DATA} - {subject})
    training = [c for c in DATA if c['subject'] != subject]
    test = [c for c in DATA if c['subject'] == subject]
    noise = camera_noise(training)
    result = dict(subject=subject, training=people, noise=noise)
    for variant in VARIANTS:
        start = np.array(result['correlated']['theta']) if variant == 'scale' else START
        fit = optimize(training, noise, variant, start)
        result[variant] = fit
        print(subject, variant, fit['evaluations'], fit['success'], round(time.time() - start_time, 1), flush=True)
    base = result['scale']['theta']
    estimates = [optimize([c for c in training if c['subject'] == s], noise, 'personal', base) for s in people]
    values = np.array([fit['theta'] for fit in estimates])
    prior = (values.mean(0), np.maximum(values.std(0, ddof=1), .01))
    result['prior'] = dict(mean=prior[0].tolist(), sd=prior[1].tolist(), fits=dict(zip(people, estimates)))
    result['personal'] = optimize(test, noise, 'personal', base, prior)
    result['seconds'] = round(time.time() - start_time, 1)
    return result


def fingerprint():
    files = [HERE / name for name in ['prepare.py', 'likelihood.py', 'fit.py', 'imu_kinematics.py', '../joint_model.py', '../joint_data.py', '../run_joint_model.py']]
    files += [RESULTS / 'coverage.csv'] + sorted((RESULTS / 'inputs').glob('*.npz'))
    hashes = {str(p.relative_to(HERE)): sha256(p.read_bytes()).hexdigest() for p in files}
    stamp = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return stamp, hashes


def main(workers):
    torch.set_num_threads(1)
    DATA.extend(load_clips())
    for c in DATA:
        c['disagreement'] = disagreement(c)
    folds = RESULTS / 'folds'
    folds.mkdir(exist_ok=True)
    stamp, hashes = fingerprint()
    settings = dict(host=socket.gethostname(), device='cpu', workers=workers, numpy=np.__version__, torch=torch.__version__, fs=FS, start=START.tolist(), stamp=stamp, sha256=hashes)
    (RESULTS / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    pending = []
    for subject in sorted({c['subject'] for c in DATA}):
        path = folds / (subject + '.json')
        if not path.exists() or json.loads(path.read_text())['stamp'] != stamp:
            pending.append(subject)
    print(len(pending), 'folds to fit', flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(fit_subject, subject) for subject in pending]
        for future in as_completed(futures):
            fit = future.result()
            path = folds / (fit['subject'] + '.json')
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(fit | dict(stamp=stamp), indent=2) + '\n')
            os.replace(temp, path)
            print(fit['subject'], 'saved', fit['seconds'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    main(parser.parse_args().workers)
