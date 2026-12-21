"""Audit all matched trials against the original observation rows and a separate scalar derivation."""
import sys
import numpy as np
import pandas as pd
import torch

from inputs import OUT, HERE, p

sys.path.insert(0, str(HERE.parent))
from fit import jm
from predict import bands


def audit(path):
    with np.load(path) as core, np.load(OUT / 'grid' / path.name) as grid:
        means, beta, geo = core['means'], core['beta'], core['geometry']
        side = int(core['side'] == 'right')
        H = grid['H'][:, :, :4].reshape(15, 6, 12)
        signal, upper = grid['signals'], grid['sway']
        np.testing.assert_allclose(grid['H'][1, 0, 4, 2], (1 - geo[5])*geo[3], atol=1e-12)
    reference = jm.observation_matrix(torch.tensor(beta), torch.tensor(geo[None]), True).numpy()[0]
    rows = H[[0, 0, 3+side, 5+side], [0, 4, 4, 4]]
    np.testing.assert_allclose(rows, reference[[3, 4, 6, 7]], rtol=0, atol=1e-12)
    expected = reference[1, ::3] + geo[3]*geo[5]*reference[4, 1::3]
    np.testing.assert_allclose(H[1, 0, 2::3], expected, rtol=0, atol=1e-12)
    shin, thigh, trunk, residual = means.reshape(-1, 4, 3).transpose(1, 0, 2)
    bend = beta[0]*(trunk - thigh) + beta[1]*(thigh - shin) + residual
    lower = trunk + (1 - geo[5])*bend
    pelvis = geo[0] * shin + geo[1] * thigh
    # Isolate the former lumbar-derived upper pitch on the same posterior and clock.
    old_upper = trunk - geo[5]*bend
    old_ap = pelvis[:, 2] + geo[3]*trunk[:, 2] - jm.GRAVITY * old_upper[:, 0]
    sternum = pelvis + geo[3]*(geo[5]*lower + (1-geo[5])*upper)
    tilt = -jm.GRAVITY * upper[:, 0]
    ap = sternum[:, 2] + tilt
    np.testing.assert_allclose(signal[:, 1, 0], ap, atol=1e-12)
    np.testing.assert_allclose(signal[:, 1, 4], upper[:, 1], atol=1e-12)
    y = p.read(OUT / 'scores' / (path.stem + '.pkl'))['traces']['7490'][:, 0, 0]
    components = np.column_stack([sternum[:, 2], tilt, ap, old_ap])
    x = bands(components)[:, 0]
    corr = np.corrcoef(np.column_stack([x, y]).T)[:-1, -1]
    return dict(clip_id=path.stem, side=side, beta_h=beta[0], beta_k=beta[1], share=geo[5],
                peak_upper_rad=abs(upper[:, 0]).max(), peak_lower_rad=abs(lower[:, 0]).max(),
                translation_r=corr[0], gravity_r=corr[1], total_r=corr[2], old_total_r=corr[3],
                translation_rms=x[:, 0].std(), gravity_rms=x[:, 1].std())


if __name__ == '__main__':
    checks = pd.DataFrame([audit(f) for f in sorted((OUT / 'core').glob('*.npz'))])
    matched = pd.read_csv(OUT / 'sway_clips.csv.gz').query("sensor==7490 and method=='state' and band=='main' and channel=='ax'")
    table = checks.merge(matched[['clip_id', 'subject', 'condition', 'r']], validate='one_to_one')
    assert len(table) == 63
    np.testing.assert_allclose(table.total_r, table.r, atol=1e-10)
    table.to_csv(OUT / 'geometry_check.csv', index=False)
    print(table.groupby('condition').median(numeric_only=True).T)
    print('Maximum upper tilt', table.peak_upper_rad.max())
