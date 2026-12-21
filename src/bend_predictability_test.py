"""Upper-bound test: can clean leg angles (thigh and shin IMUs) plus the camera trunk tilt predict trunk bend?

Target: lumbar minus sternum pitch rate (the bend rate ḋ) and its integral (bend angle d), measured by the IMUs.
Predictors: thigh and shin IMU pitch rates or angles (clean leg motion, no camera noise) and the camera's mean
trunk tilt m from the fused upper-trunk and pelvis tracks. Every model is fitted on the other participants of the
main group and scored on the held-out participant (leave one participant out).

Decision rule, fixed before the run: bend is "predictable" if the best model's pooled held-out R² on eyes-closed
clips is at least 0.10 and the lower end of its 95% participant-bootstrap interval is above 0. Otherwise even clean
leg angles do not carry usable information about trunk bend, and the extra-sensor (C) idea should stop.
"""

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import joint_data as jd

HERE = Path(__file__).resolve().parent
HZ = jd.SETTINGS['model_hz']
LAGS = np.arange(-15, 16, 3)  # −0.5 s to +0.5 s in 0.1 s steps
THRESHOLD = .10


def fill(x):
    good = np.isfinite(x)
    return np.interp(np.arange(len(x)), np.flatnonzero(good), x[good])


def lowpass(x):
    out = jd.pilot.lowpass(fill(x), HZ, jd.SETTINGS['scoring_cutoff_hz'])
    out[~np.isfinite(x)] = np.nan
    return out


def integrate(x):
    out = jd.highpass(np.cumsum(fill(x)) / HZ, HZ)
    out[~np.isfinite(x)] = np.nan
    return out


def derivative(x):
    out = savgol_filter(fill(x), 15, 3, deriv=1, delta=1 / HZ)
    out[~np.isfinite(x)] = np.nan
    return out


def signals(clip):
    s = clip['scoring']
    window = (clip['grid'] >= s['times'][0]) & (clip['grid'] <= s['times'][-1])
    Y = clip['Y'][window]
    span = clip['geometry'][3]
    bend_rate = lowpass(Y[:, 4] - Y[:, 5])
    shin_rate, thigh_rate = lowpass(Y[:, 7]), lowpass(Y[:, 6])
    trunk = (Y[:, 2] - Y[:, 1]) / span
    return dict(bend_rate=bend_rate, bend=integrate(bend_rate), shin_rate=shin_rate, thigh_rate=thigh_rate,
                shin=integrate(shin_rate), thigh=integrate(thigh_rate), trunk=lowpass(trunk), trunk_rate=lowpass(derivative(trunk)))


def lagged(columns):
    out = []
    for x in columns:
        for lag in LAGS:
            shifted = np.full_like(x, np.nan)
            if lag >= 0:
                shifted[lag:] = x[:len(x) - lag]
            else:
                shifted[:lag] = x[-lag:]
            out.append(shifted)
    return np.column_stack(out)


MODELS = {
    'plan_form_rates': ('bend_rate', lambda s: np.column_stack([s['trunk_rate'] - s['thigh_rate'], s['thigh_rate'] - s['shin_rate']])),
    'plan_form_angles': ('bend', lambda s: np.column_stack([s['trunk'] - s['thigh'], s['thigh'] - s['shin']])),
    'legs_only_rates': ('bend_rate', lambda s: np.column_stack([s['shin_rate'], s['thigh_rate']])),
    'legs_only_rates_lagged': ('bend_rate', lambda s: lagged([s['shin_rate'], s['thigh_rate']])),
    'camera_trunk_only_rate_lagged': ('bend_rate', lambda s: lagged([s['trunk_rate']])),
    'legs_and_camera_rates_lagged': ('bend_rate', lambda s: lagged([s['shin_rate'], s['thigh_rate'], s['trunk_rate']])),
    'legs_and_camera_angles_lagged': ('bend', lambda s: lagged([s['shin'], s['thigh'], s['trunk']])),
}


def design(clip, model):
    target, build = MODELS[model]
    s = clip['signals']
    X, y = build(s), s[target]
    good = np.isfinite(X).all(1) & np.isfinite(y)
    return X[good], y[good] - y[good].mean()


def solve(X, y):
    gram = X.T @ X
    return np.linalg.solve(gram + 1e-8 * np.trace(gram) / len(gram) * np.eye(len(gram)), X.T @ y)


def evaluate(clips, model):
    rows = []
    designs = {c['meta']['clip_id']: design(c, model) for c in clips}
    for clip in clips:
        subject, cid = clip['meta']['subject'], clip['meta']['clip_id']
        train = [designs[c['meta']['clip_id']] for c in clips if c['meta']['subject'] != subject]
        coef = solve(np.vstack([X for X, _ in train]), np.concatenate([y for _, y in train]))
        X, y = designs[cid]
        if len(y) < 60:
            continue
        sse, sst = float(np.sum((y - X @ coef) ** 2)), float(np.sum(y ** 2))
        own = solve(X, y)
        rows.append(clip['meta'] | dict(model=model, target=MODELS[model][0], samples=len(y), sse=sse, sst=sst, heldout_r2=1 - sse / sst,
                                        within_clip_r2=1 - float(np.sum((y - X @ own) ** 2)) / sst, predictors=X.shape[1],
                                        **({f'own_coef_{k}': float(c) for k, c in enumerate(own)} if len(own) <= 3 else {}),
                                        **({f'pooled_coef_{k}': float(c) for k, c in enumerate(coef)} if len(coef) <= 3 else {})))
    return rows


def pooled(table, rng, draws=10000):
    by_subject = table.groupby('subject')[['sse', 'sst']].sum()
    value = 1 - by_subject.sse.sum() / by_subject.sst.sum()
    picks = rng.integers(0, len(by_subject), (draws, len(by_subject)))
    sse, sst = by_subject.sse.to_numpy()[picks].sum(1), by_subject.sst.to_numpy()[picks].sum(1)
    lower, upper = np.quantile(1 - sse / sst, [.025, .975])
    return value, lower, upper


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--prepared', type=Path, default=HERE / 'joint_results/prepared.pkl')
    parser.add_argument('--output', type=Path, default=HERE / 'bend_test_results')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.prepared, 'rb') as f:
        clips = [c for c in pickle.load(f) if c['meta']['cohort'] == 'evaluation']
    for clip in clips:
        clip['signals'] = signals(clip)
    table = pd.DataFrame([r for model in MODELS for r in evaluate(clips, model)])
    table.to_csv(args.output / 'per_clip.csv', index=False)
    rng = np.random.default_rng(7)
    summary = []
    for (condition, model), subset in table.groupby(['condition', 'model'], sort=False):
        value, lower, upper = pooled(subset, rng)
        summary.append(dict(condition=condition, model=model, target=subset.target.iloc[0], clips=len(subset), participants=subset.subject.nunique(),
                            predictors=int(subset.predictors.iloc[0]), heldout_r2_pooled=value, ci_lower=lower, ci_upper=upper,
                            heldout_r2_median_clip=subset.heldout_r2.median(), within_clip_r2_median=subset.within_clip_r2.median()))
    summary = pd.DataFrame(summary)
    summary.to_csv(args.output / 'summary.csv', index=False)
    closed = summary[summary.condition.eq('eyes_closed')]
    best = closed.loc[closed.heldout_r2_pooled.idxmax()]
    verdict = dict(rule=f'pooled held-out R² >= {THRESHOLD} and 95% CI lower bound > 0 on eyes-closed clips', best_model=best.model,
                   best_heldout_r2=float(best.heldout_r2_pooled), best_ci=[float(best.ci_lower), float(best.ci_upper)],
                   predictable=bool(best.heldout_r2_pooled >= THRESHOLD and best.ci_lower > 0))
    (args.output / 'verdict.json').write_text(json.dumps(verdict, indent=2) + '\n')
    print(summary.round(3).to_string(index=False))
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
