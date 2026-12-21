"""Check fold isolation, fit bounds, score denominators and the saved predictions."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

from evaluate import STEP1, STEP2, gain_stats
from fit import BOUNDS, VARIANTS, fingerprint
from predict import BANDS, CHANNELS
from prepare import HERE, RESULTS


def audit_fits(people, stamp):
    rows = []
    for subject in sorted(people):
        fold = json.loads((RESULTS / 'folds' / (subject + '.json')).read_text())
        assert fold['subject'] == subject and fold['stamp'] == stamp
        assert set(fold['training']) == set(fold['prior']['fits']) == people - {subject}
        personal = np.exp(fold['personal']['theta'])
        assert fold['personal']['success']
        for key in VARIANTS:
            fit = fold[key]
            theta = np.array(fit['theta'])
            bounds = np.array(BOUNDS)
            at_bound = np.min(abs(bounds - theta[:, None]), axis=1) < 1e-5
            assert fit['success']
            row = dict(subject=subject, method=key, training=len(fold['training']), multiview_training=fold['noise']['people'], evaluations=fit['evaluations'])
            row.update(beta_hip=theta[10], beta_knee=theta[11], beta_bound=at_bound[10:12].any(), scale_bound=at_bound[12:].any(), motion_bound=at_bound[:8].any())
            row.update(imu_acc_sd=np.exp(theta[8]), imu_pitch_sd=np.exp(theta[9]), noise_bound=at_bound[8:10].any())
            for j, region in enumerate(['shin', 'pelvis', 'upper']):
                row['scale_' + region] = np.exp(theta[12 + j])
                row['rho_' + region] = fold['noise']['rho'][j] if key != 'white' else 0.
            if key == 'scale':
                row.update(personal_size=personal[0], personal_speed=personal[1], failed_prior_fits=sum(not x['success'] for x in fold['prior']['fits'].values()))
            rows.append(row)
    return pd.DataFrame(rows)


def audit_scores(coverage):
    table = pd.read_csv(RESULTS / 'clips.csv')
    assert set(table.clip_id) == set(coverage.clip_id)
    assert not table.duplicated(['clip_id', 'method', 'band', 'channel']).any()
    stats, portions = [], []
    for row in coverage.itertuples():
        scores = table[table.clip_id == row.clip_id]
        path = row.clip_id + '.npz'
        with np.load(RESULTS / 'waveforms' / path) as data, np.load(RESULTS / 'inputs' / path) as source:
            np.testing.assert_array_equal(source['time'], data['time'])
            y = data['actual']
            assert list(data['bands']) == list(BANDS) and list(data['channels']) == list(CHANNELS)
            assert len(y) == row.samples and len(scores) == len(set(STEP1 + STEP2)) * len(BANDS) * len(CHANNELS)
            np.testing.assert_allclose(y[:, 4], y[:, 3] + y[:, 0], atol=1e-12)
            stats.append(dict(subject=row.subject, base=dict(tilt=data['tilt'], actual=y)))
            portions.append(dict(condition=row.condition, subject=row.subject, drift_share=np.sum(y[:, 3, 0] ** 2) / np.sum(y[:, 4, 0] ** 2)))
            for method in set(STEP1 + STEP2):
                x = data[method] if method != 'zero' else np.zeros_like(y)
                measured = scores[scores.method == method].set_index(['band', 'channel']).reindex(pd.MultiIndex.from_product([BANDS, CHANNELS]))
                err = np.abs(x - y)
                np.testing.assert_allclose(np.sqrt(np.mean(err ** 2, axis=0)).ravel(), measured.rmse, atol=1e-12)
                if method in STEP2:
                    half = data[method + '_half95']
                    np.testing.assert_allclose((err <= half).mean(axis=0).ravel(), measured.coverage, atol=1e-12)
                    np.testing.assert_allclose(2 * half.mean(axis=0).ravel(), measured.width, atol=1e-12)
                    interval = 2 * half + 40 * np.maximum(err - half, 0.)
                    np.testing.assert_allclose(interval.mean(axis=0).ravel(), measured.interval_score, atol=1e-12)
    samples = gain_stats(stats)
    for row in pd.read_csv(RESULTS / 'gains.csv').itertuples():
        xy, xx = np.sum([value for subject, value in samples.items() if subject != row.subject], axis=0)
        np.testing.assert_allclose(row.gain, max(0., xy / xx), atol=1e-12)
    return pd.DataFrame(portions)


if __name__ == '__main__':
    stamp, _ = fingerprint()
    evaluation = json.loads((RESULTS / 'evaluation.json').read_text())
    assert stamp == evaluation['stamp']
    for name, digest in evaluation['sha256'].items():
        assert sha256((HERE / name).read_bytes()).hexdigest() == digest
    clips = pd.read_csv(RESULTS / 'coverage.csv').query("status == 'scored'")
    assert not clips.duplicated(['subject', 'condition']).any()
    fits = audit_fits(set(clips.subject), stamp)
    fits.to_csv(RESULTS / 'fit_diagnostics.csv', index=False)
    print(fits.groupby('method')[['beta_bound', 'scale_bound', 'motion_bound', 'noise_bound', 'failed_prior_fits']].sum())
    drift = audit_scores(clips)
    drift.to_csv(RESULTS / 'drift.csv', index=False)
    print('Median AP power share below 0.1 Hz')
    print(drift.groupby('condition').drift_share.median())
    print('Verified', len(clips), 'clips from', clips.subject.nunique(), 'participants.')
