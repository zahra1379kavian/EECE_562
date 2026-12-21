"""Apply frozen Step 2 AllTracker folds with their original camera clock and scoring grid."""

import json
import sys

import numpy as np
import torch
from scipy.fft import idct

from scenes import ROOT, RESULTS

sys.path.insert(0, str(ROOT.parent))
from inputs import FS, G, OUTPUT, STRIDE, old, pilot
from score import grid_fits
import fit
import predict

SOURCE = OUTPUT['alltracker']
SEED = 3419
RESULTS.mkdir(exist_ok=True)
torch.set_num_threads(1)


def fold_for(person='Sub001'):
    fold = json.loads((SOURCE / 'folds' / (person + '.json')).read_text())
    assert fold['subject'] == person and person not in fold['training']
    assert fold['stamp'] == json.loads((SOURCE / 'evaluation.json').read_text())['stamp']
    return fold


def adapt(clip, fold):
    reduced = clip | dict(video=clip['video'][::STRIDE])
    prior = [np.array(fold['prior'][k]) for k in ['mean', 'sd']]
    fit.FS = FS / STRIDE
    try:
        result = fit.optimize([reduced], fold['noise'], 'personal', fold['scale']['theta'], prior)
    finally:
        fit.FS = FS
    assert result['success'], result
    return fold | dict(personal=result)


def matrices(clip, fold, variant='personal'):
    adapted = variant in ('personal', 'personal_bend')
    theta = torch.tensor(fold['scale' if adapted else variant]['theta'])
    personal = torch.tensor(fold['personal']['theta']) if adapted else None
    if variant == 'personal_bend':
        # fit.matrices already adapts the three observed angles. Apply the same
        # video-only log multipliers to the independent bend before discretizing.
        log_size, log_speed = personal
        theta[3] += log_speed   # log lambda_e
        theta[7] += log_size    # log sigma_e
    args = theta, torch.tensor(clip['geometry'][None]), torch.tensor(clip['pixel'][None])
    values = fit.matrices(*args, grid_fits(fold)['noise'], variant != 'white', personal)
    a, q, p, h, v = [value.numpy() for value in values]
    return a, q, p, h[0], v[0]


def estimate(clip, params):
    a, q, p, h, v = params
    video = clip['video'].reshape(len(clip['video']), -1).copy()
    video[np.arange(len(video)) % STRIDE != 0] = np.nan
    return predict.kalman(video, a, q, p, h[:-2], v[:-2])[1]


def score_band(mean, cov, gains, row, variance):
    n = len(mean)
    basis = idct(np.eye(n, predict.band_bins(n)[0].stop), axis=0, norm='ortho')
    error = predict.error_covariance(cov, gains, row, 0., False)
    sd = predict.band_sd(error, basis)[:, 0]
    power = np.square(basis[:, predict.band_bins(n)[0]]).sum(1)
    observed_sd = np.sqrt(sd ** 2 + variance * power)
    return predict.bands(mean @ row)[:, 0], predict.Z95 * sd, predict.Z95 * observed_sd


def rmse(x):
    return np.sqrt(np.mean(x ** 2))


def corr(x, y):
    if x.std() < 1e-11 or y.std() < 1e-11:
        return np.nan
    return np.corrcoef(x.ravel(), y.ravel())[0, 1]
