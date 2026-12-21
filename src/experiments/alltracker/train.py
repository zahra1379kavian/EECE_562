"""Refit the course model at 10 Hz on each matched tracker, leaving both conditions out together."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import socket

import numpy as np
import pandas as pd
import torch

from inputs import FS, OUTPUT, ROOT, STRIDE, TRACKERS
import fit

TRAIN_HZ = FS / STRIDE
DATA = {}


def disagreement(video, pixel):
    # Use only pairs with overlapping observations for every region. One matched clip
    # has just one usable shin view, so it contributes motion but no noise estimate.
    pairs = []
    for i in range(len(pixel)):
        for j in range(i):
            diff = (video[:, i] - video[:, j]) / np.hypot(pixel[i], pixel[j])
            if np.isfinite(diff).sum(0).min() < 2 * TRAIN_HZ:
                continue
            diff -= np.nanmean(diff, axis=0)
            pairs.append([np.nanmean(diff[k:] * diff[:len(diff) - k], axis=0) for k in range(16)])
    if not pairs:
        return None
    return np.mean(pairs, axis=0)


def fingerprint(key):
    files = [ROOT / name for name in ['inputs.py', 'train.py', '../prepare.py', '../fit.py', '../likelihood.py', '../imu_kinematics.py', '../../joint_model.py', '../../joint_data.py']]
    files += [OUTPUT[key] / 'coverage.csv', ROOT / 'views.csv'] + sorted((OUTPUT[key] / 'inputs').glob('*.npz'))
    hashes = {str(file.relative_to(ROOT)): sha256(file.read_bytes()).hexdigest() for file in files}
    return sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), hashes


def load(key):
    clips = []
    for row in pd.read_csv(OUTPUT[key] / 'coverage.csv').query("status == 'scored'").to_dict('records'):
        with np.load(OUTPUT[key] / 'inputs' / (row['clip_id'] + '.npz')) as data:
            clips.append(row | dict(data))
    return clips


def train_fold(key, subject):
    fit.DATA = DATA[key]
    fit.FS = TRAIN_HZ
    result = fit.fit_subject(subject)
    return result


def main(workers):
    torch.set_num_threads(1)
    pending = []
    stamps = {}
    for key in TRACKERS:
        DATA[key] = load(key)
        for clip in DATA[key]:
            for field in ['video', 'time', 'actual', 'frozen']:
                clip[field] = clip[field][::STRIDE].copy()
            clip['disagreement'] = disagreement(clip['video'], clip['pixel'])
        output = OUTPUT[key]
        (output / 'folds').mkdir(exist_ok=True)
        stamp, hashes = fingerprint(key)
        stamps[key] = stamp
        settings = dict(tracker=key, train_hz=TRAIN_HZ, score_hz=FS, host=socket.gethostname(), device='cpu', workers=workers, numpy=np.__version__, torch=torch.__version__)
        settings.update(start=fit.START.tolist(), bounds=fit.BOUNDS, sha256=hashes, stamp=stamp)
        (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
        for subject in sorted({c['subject'] for c in DATA[key]}):
            path = output / 'folds' / (subject + '.json')
            if not path.exists() or json.loads(path.read_text())['stamp'] != stamp:
                pending.append((key, subject))
    print(len(pending), 'folds to fit', flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(train_fold, key, subject): (key, subject) for key, subject in pending}
        for future in as_completed(futures):
            key, subject = futures[future]
            result = future.result()
            result.update(tracker=key, stamp=stamps[key])
            path = OUTPUT[key] / 'folds' / (subject + '.json')
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(result, indent=2) + '\n')
            temp.replace(path)
            print(key, subject, 'saved', result['seconds'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=17)
    main(parser.parse_args().workers)
