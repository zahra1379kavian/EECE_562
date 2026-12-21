"""Keep the rendering reference and video-inferred kinematics in separate files."""
import argparse
import json
import sys

import numpy as np
import smplx
import torch
from scipy.interpolate import interp1d

from paths_bmir import BODY, CACHE, PROJECT, STEPS, digest

sys.path[:0] = [str(PROJECT), str(STEPS)]
from reconstruct_sensors_by_camera import virtual_imu as imu
from scenes import CASES, TIMES


@torch.no_grad()
def template():
    # Same neutral template and arms-down pose as render_ap.model().
    model = smplx.SMPLX(str(BODY), use_pca=False, flat_hand_mean=True)
    pose = torch.zeros(1, 63)
    pose[0, 47], pose[0, 50] = -1.32, 1.32
    joints = model(body_pose=pose).joints[0, :22].numpy().astype(float)
    joints -= joints[7:9].mean(0)
    # Only the shoulders rotate (about SMPL z). All arm offsets point along z.
    sites = {}
    for site, (_, a, b, f, offset) in imu.SENSORS.items():
        sites[site] = (joints[a] + f * (joints[b] - joints[a]) + offset) @ imu.WORLD_FROM_SMPL.T
    scene = json.loads((CASES[0][0] / 'scene.json').read_text())
    np.testing.assert_allclose(sites['6360'][[0, 2]], [scene['lumbar_z'], scene['lever']], atol=1e-7)
    # Preserve the exact single-precision lever used to drive this set of videos.
    sites['6360'][[0, 2]] = [scene['lumbar_z'], scene['lever']]
    np.savez(CACHE / 'template.npz', joints=joints @ imu.WORLD_FROM_SMPL.T, **sites)
    print('Reference site heights above the ankle (m)', {s: round(v[2], 4) for s, v in sites.items()})


def prepare(source):
    folder = CACHE / source.name
    result = folder / 'gvhmr/hmr4d_results.pt'
    report = json.loads((folder / 'gvhmr/status.json').read_text())
    assert report['result_sha256'] == digest(result)
    assert report['source_timing_sha256'] == digest(source / 'timing.npz')
    motion = imu.load_gvhmr(result, source / 'timing.npz', BODY)
    with np.load(BODY) as body:
        vertices = body['v_template'] + np.einsum('vcd,d->vc', body['shapedirs'][:, :, :10], motion['betas'])
    height = np.ptp(vertices[:, 1])
    np.testing.assert_allclose(motion['times'], TIMES)
    t, sensors, _, joints = imu.simulate(motion)
    # Only use the common support, through the last 10 Hz tracking sample.
    grid = TIMES[:len(TIMES)-2]
    def sample(x):
        return interp1d(t, x, axis=0)(grid)
    outputs = {'grid': grid, 'joints': sample(joints), 'mesh_height': height}
    for sid, values in sensors.items():
        for key in ['position', 'orientation']:
            outputs[sid + '_' + key] = sample(values[key])
    assert all(np.isfinite(x).all() for x in outputs.values())
    np.savez(folder / 'video.npz', **outputs)
    print(source.name, '3D pose verified', len(grid), 'frames', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=len(CASES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    template()
    for source, _, _ in CASES[:args.limit]:
        prepare(source)
