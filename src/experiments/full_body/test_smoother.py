"""Independent Gaussian conditioning, axis conventions and all-site synthetic motion."""
import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from smoother import FS, G, SITES, dynamics, positions, project_rotation, reconstruct


SWAY = dict(rate=4., body_sd=.08, pixels=.12, pose=.12)
MOVING = dict(hz=2.5, body_sd=.006, pixels=3., rot_hz=2.5)


def test_posterior():
    n = 9
    rng = np.random.default_rng(41)
    grid = np.arange(n) / FS
    proj = Rotation.from_rotvec([.8, .5, -.4]).as_matrix()[:2]
    delta = rng.normal(size=(2, 15, 2)) * .001
    delta[1, 1] = np.nan
    times = np.array([[.25, 3.25], [3.25, 6.25]]) / FS
    cam = dict(P=proj, d=delta, times=times, scale=np.full(2, 500))
    raw = rng.normal(size=(n, 15, 3)) * .002
    raw[:, 0, 2] += 1.
    raw[:, [7, 8], 2] = 0.
    raw[:, 0, 2] += 1. - np.median(raw[:, 0, 2])
    data = dict(pos=raw, grid=grid, cameras=[cam])
    pos, acc, h = positions(data, SWAY)
    covs = []
    for sd in [.007, .007, .0015]:
        a, q, inv = dynamics(4., sd)
        cov = np.linalg.inv(inv)
        np.testing.assert_allclose(a @ cov @ a.T + q, cov, atol=1e-14)
        assert np.linalg.eigvalsh(q).min() > 0
        joint = np.zeros((3 * n, 3 * n))
        for i in range(n):
            for j in range(i + 1):
                block = np.linalg.matrix_power(a, i - j) @ cov
                joint[3*i:3*i+3, 3*j:3*j+3] = block
                joint[3*j:3*j+3, 3*i:3*i+3] = block.T
        covs.append(joint)
    prior = block_diag(*covs)
    eye = np.eye(n)
    diff = .75 * (eye[[3, 6]] - eye[[0, 3]]) + .25 * (eye[[4, 7]] - eye[[1, 4]])
    design = np.vstack((np.eye(3*n), np.kron(proj, diff)))
    obs = np.r_[(raw[:, 0] - raw[:, 0].mean(0)).T.ravel(), delta[:, 0].T.ravel()]
    noise = np.r_[np.full(3*n, .08**2), np.tile((.12 / 500)**2 + .08**2 * np.square(delta[:, 0]).sum(1), 2)]
    gain = prior[:, ::3] @ design.T
    exact = gain @ np.linalg.solve(design @ gain[::3] + np.diag(noise), obs)
    np.testing.assert_allclose(pos[:, 0], exact[::3].reshape(3, n).T + raw[:, 0].mean(0), atol=1e-9)
    np.testing.assert_allclose(acc[:, 0], exact[2::3].reshape(3, n).T, atol=1e-8)


def test_physics():
    grid = np.arange(121) / FS
    t = np.arange(513) / 128
    raw = np.zeros((len(grid), 15, 3))
    raw[:, :, 2] = np.linspace(.15, 1.6, 15)
    raw[:, 3, 1] = .15
    raw[:, 4, 1] = -.15
    quat = np.zeros((len(t), 15, 4))
    quat[:, :, 0] = 1.
    data = dict(pos=raw, t=t, grid=grid, quat=quat, cameras=[])
    quat[:, 9] = Rotation.from_euler('x', 1.2).as_quat()[[3, 0, 1, 2]]
    for v in reconstruct(data, SWAY).values():
        np.testing.assert_allclose(v['Accelerometer'] - G, 0., atol=1e-6)
        np.testing.assert_allclose(v['Gyroscope'], 0., atol=1e-8)
    raw[:, :, 0] = .5 * grid[:, None]**2 * np.arange(1, 16)[None] / 10
    quat[:, 1] = Rotation.from_euler('y', .02 + .3 * t).as_quat()[:, [3, 0, 1, 2]]
    result = reconstruct(data, MOVING)
    for i, s in enumerate(SITES):
        v = result[s]
        rot = Rotation.from_quat(v['Orientation'][:, [1, 2, 3, 0]])
        np.testing.assert_allclose(rot.apply(v['Accelerometer']) - G - [(i + 1) / 10, 0, 0], 0., atol=2e-5)
        if i == 1:
            np.testing.assert_allclose(v['Gyroscope'][40:-40, 1], .3, atol=.001)
            assert v['Accelerometer'][100, 0] < 0
    np.testing.assert_allclose(np.linalg.det(project_rotation(np.diag([1., -1., 1.]))), 1.)


if __name__ == '__main__':
    test_posterior()
    test_physics()
    print('Dense Gaussian posterior, missing data, gravity, tilt, pitch and 15 distinct accelerations passed.')
