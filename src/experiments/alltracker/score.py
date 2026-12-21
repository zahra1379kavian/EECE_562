"""Apply camera updates at 10 Hz, using the original 30 Hz prediction and scoring grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from inputs import FS, OUTPUT, ROOT, STRIDE, TRACKERS
from train import fingerprint, load
import check_results
import evaluate
import fit
import predict


def grid_fits(fold):
    # AR(1) variances are stationary. Three 30 Hz transitions must equal one 10 Hz transition.
    rho = np.array(fold['noise']['rho']) ** (1 / STRIDE)
    return fold | dict(noise=fold['noise'] | dict(rho=rho.tolist()))


def evaluate_tracker(key, workers, step1_only):
    assert fit.FS == FS
    output = OUTPUT[key]
    evaluate.RESULTS = check_results.RESULTS = output
    evaluate.DATA = load(key)
    for clip in evaluate.DATA:
        clip['base'] = predict.baselines(clip)
        # Interpolation is allowed for the deterministic baselines, but is not an independent observation.
        skip = np.arange(len(clip['video'])) % STRIDE != 0
        clip['video'][skip] = np.nan
    subjects = sorted({c['subject'] for c in evaluate.DATA})
    stamp, _ = fingerprint(key)
    jobs = []
    for subject in subjects:
        if step1_only:
            jobs.append((subject, None))
            continue
        fold = json.loads((output / 'folds' / (subject + '.json')).read_text())
        assert fold['tracker'] == key and fold['stamp'] == stamp and subject == fold['subject']
        jobs.append((subject, grid_fits(fold)))
    (output / 'waveforms').mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate.score_subject, jobs))
    table = pd.DataFrame([row for scores, _ in results for row in scores])
    pd.DataFrame([info for _, info in results]).to_csv(output / 'gains.csv', index=False)
    print(key, flush=True)
    evaluate.summarize(table, step1_only)
    if step1_only:
        return
    table.to_csv(output / 'clips.csv', index=False)
    coverage = pd.read_csv(output / 'coverage.csv').query("status == 'scored'")
    diagnostics = check_results.audit_fits(set(subjects), stamp)
    diagnostics.to_csv(output / 'fit_diagnostics.csv', index=False)
    check_results.audit_scores(coverage).to_csv(output / 'drift.csv', index=False)
    paths = [ROOT / path for path in ['score.py', '../check_results.py', '../evaluate.py', '../predict.py']]
    hashes = {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}
    settings = dict(stamp=stamp, tracker=key, bands=predict.BANDS, bootstrap_seed=evaluate.SEED, bootstrap_repetitions=10000, sha256=hashes)
    (output / 'evaluation.json').write_text(json.dumps(settings, indent=2) + '\n')
    print('Verified', len(coverage), 'recordings and', len(subjects), 'held-out participants', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracker', choices=TRACKERS, nargs='+', default=TRACKERS)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--step1-only', action='store_true')
    args = parser.parse_args()
    for name in args.tracker:
        evaluate_tracker(name, args.workers, args.step1_only)
