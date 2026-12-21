"""Independent consistency checks for the 15-site extension."""
from unittest.mock import patch
import argparse
import json
import numpy as np
import pandas as pd

from paths_bmir import CACHE, HERE, TABLES


def check_prescribed_motion():
    import known_motion as km

    # The reference uses independent link equations. Check it against noiseless
    # projection of each prescribed trajectory, including the unseen bend state.
    j, pos = km.simulation_geometry()
    core = dict(geometry=km.sim.SHAPE, beta=[0., 0.], side='left')
    data = dict(joints=j[None], pos=pos[None])
    B, _ = km.sk.angular_map(core, np.zeros((1, 15, 3)), data, np.eye(3))
    J = km.sk.position_map(core, B, j, pos)
    shin, thigh, patch_height, span, _, w = km.sim.SHAPE
    for case in km.sim.DRIVES:
        tracks, truth = km.sim.forced(case)
        displacement, target = km.forced_reference(case, pos)
        leg = tracks[:, 0] / patch_height
        np.testing.assert_allclose(tracks[:, 1], (shin+thigh)*leg, atol=1e-12)
        m = (tracks[:, 2] - tracks[:, 1])/span
        q = np.zeros((km.sim.N, 47))
        q[:, 0], q[:, 1], q[:, 2], q[:, 3] = leg, leg, m, (truth[:, 3] - m)/(1-w)
        # Supply exact upper pitch only for this noise-free kinematic identity.
        q[:, 4] = (m - w*truth[:, 3])/(1-w)
        dq = -np.pi * np.sin(np.pi * km.sim.T)[:, None] * q[0] / np.cos(np.pi * km.sim.T[0])
        positions = np.einsum('scj,tj->tsc', J, q)
        angles = np.einsum('scj,tj->tsc', B, q)
        forces = -np.pi**2 * positions + np.cross(km.sk.G, angles)
        rates = np.einsum('scj,tj->tsc', B, dq)
        np.testing.assert_allclose(displacement, positions, atol=1e-12)
        np.testing.assert_allclose(target, np.concatenate([forces, rates], axis=2), atol=1e-12)
    print('Verified imposed trajectories and all 90 noise-free outputs for five drives.')


def check_production_estimator():
    import known_motion as km

    heights = []
    for folder, _, _ in km.scenes.CASES:
        with np.load(CACHE / folder.name / 'video.npz') as f:
            heights.append(f['mesh_height'])
    for folder, _, _ in km.scenes.CASES:
        scene = json.loads((folder / 'scene.json').read_text())
        clip, data = km.video_inputs(folder, scene, np.median(heights))
        fold = km.models.fold_for()
        prediction = km.reconstruct(clip, fold, data)
        model = km.models.matrices(clip, km.models.adapt(clip, fold))
        ap = km.models.estimate(clip, model)[0][:, :12].reshape(-1, 4, 3)
        core = dict(geometry=clip['geometry'], side='left', beta=fold['scale']['theta'][10:12])
        # Supply the sagittal posterior in memory instead of loading a human trial.
        with patch.object(km.sk, 'sagittal', return_value=(ap, core)):
            reference = km.sk.standing(data, km.CFG)[0]
        np.testing.assert_allclose(prediction, km.project_band(reference), atol=1e-10)
    print('All 19 first-fold waveforms match the standing implementation at all 15 sites.')


def check_summaries(cache=CACHE, tables=HERE):
    for name, source, group, stat in [
            ('simulated', 'simulation_trials', ['case', 'site'], 'mean'),
            ('rendered', 'rendered_folds', ['mm', 'hz', 'site'], 'median')]:
        table = pd.read_csv(cache / (source + '.csv.gz'))
        saved = pd.read_csv(tables / (name + '_sites.csv')).set_index(group)
        index, repeats, count = ('trial', 40, 75) if name == 'simulated' else ('fold', 34, 285)
        assert len(saved) == count and len(table) == repeats * count
        assert table.groupby(group)[index].nunique().eq(repeats).all()
        expected = table.groupby(group)[list(saved.columns)].agg(stat)
        assert saved.index.is_unique and len(saved) == len(expected)
        np.testing.assert_allclose(saved, expected.reindex(saved.index), atol=1e-10, rtol=1e-8)
    print('Both site summaries agree with the trial and fold files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summaries-only', action='store_true', help='Use the committed trial and fold scores.')
    if parser.parse_args().summaries_only:
        check_summaries(TABLES, TABLES)
    else:
        check_prescribed_motion()
        check_production_estimator()
        check_summaries()
