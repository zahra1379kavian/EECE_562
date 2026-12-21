"""Recover the 3D poses from the original rendered videos with the project pipeline."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from paths_bmir import CACHE, PROJECT, STEPS, digest

sys.path.insert(0, str(STEPS))
from scenes import CASES, TIMES


def process(item):
    gpu, folders = item
    env = os.environ | dict(CUDA_VISIBLE_DEVICES=gpu, OPENBLAS_NUM_THREADS='1',
                            OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    for source in folders:
        folder = CACHE / source.name
        folder.mkdir(exist_ok=True)
        for name in ['input.mp4', 'timing.npz']:
            link = folder / name
            if not link.exists():
                link.symlink_to(source / name)
            assert link.resolve() == (source / name).resolve()
        with np.load(folder / 'timing.npz') as timing:
            np.testing.assert_allclose(timing['model_timestamps'], TIMES)
            assert np.isfinite(timing['bbx_xyxy']).all()
        # Sample frames at peak displacement were visually checked for all 19 clips.
        metadata = dict(scope='rendered', visual_review='participant_and_feet_visible',
                        clip_sha256=digest(folder / 'input.mp4'), timing_sha256=digest(folder / 'timing.npz'))
        manifest = folder / 'clip.json'
        if manifest.exists():
            assert json.loads(manifest.read_text()) == metadata, 'Changed inputs, use a fresh cache'
        else:
            manifest.write_text(json.dumps(metadata, indent=2))
        status = folder / 'gvhmr/status.json'
        if not status.exists():
            print('GPU', gpu, source.name, flush=True)
            with (folder / 'recover.log').open('w') as log:
                subprocess.run([sys.executable, '-B', '-m', 'reconstruct_sensors_by_camera.recover',
                                str(folder)], cwd=PROJECT, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        report = json.loads(status.read_text())
        assert report['recovery_completed'] and report['frames'] == len(TIMES)
        assert digest(folder / 'gvhmr/hmr4d_results.pt') == report['result_sha256']
        print(source.name, 'verified', round(report['elapsed_s'], 2), 's', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--limit', type=int, default=len(CASES))
    args = parser.parse_args()
    gpus = args.gpus.split(',')
    folders = [row[0] for row in CASES[:args.limit]]
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(process, [(gpu, folders[i::len(gpus)]) for i, gpu in enumerate(gpus)]))
