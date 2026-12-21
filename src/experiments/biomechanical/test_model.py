"""Check Gaussian precision, geometry, signs, angular derivatives and unseen bend."""
import argparse

import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from gaussian import smooth, translation, prior
from motion_model import angular_rates, tree
from skeleton import G, skew, standing


def gaussian():
    n = 8
    a, q, p = prior(4., .06)
    eye = np.eye(3*n)
    transition = np.kron(np.eye(n, k=-1), a)
    op = np.linalg.inv(eye - transition)
    cov = op @ block_diag(p, *([q] * (n-1))) @ op.T
    y = np.random.default_rng(42).normal(size=(n, 2))
    noise = .04
    c = eye[::3]
    ref = cov @ c.T @ np.linalg.solve(c @ cov @ c.T + np.eye(n) * noise**2, y)
    x, _ = smooth(y, 4., .06, noise)
    np.testing.assert_allclose(x.reshape(-1, 2), ref, rtol=1e-7, atol=1e-7)
    indices = np.array([[1, 2, 2, 3], [2, 3, 6, 7]])
    weights = np.array([[-.8, -.2, .5, .5], [-.4, -.6, .8, .2]])
    proj = np.array([[.8, -.6], [.2, .3]])
    precision = np.array([4., 10.])
    edge = indices, weights, proj, y[:2], precision
    mu, ab = translation(y, 4., .06, noise, [edge])
    cov = np.kron(cov, np.eye(2))
    deltas = np.einsum('ij,ijk->ik', weights, c[indices])
    h = np.vstack([np.kron(c, np.eye(2)), np.kron(deltas, proj)])
    v = np.diag(np.r_[np.full(n*2, noise**2), np.repeat(1/precision, 2)])
    expected = cov @ h.T @ np.linalg.solve(h @ cov @ h.T + v, np.r_[y.ravel(), y[:2].ravel()])
    np.testing.assert_allclose(mu.ravel(), expected, rtol=1e-7, atol=1e-7)


def rotation():
    w, alpha = np.array([1., -2., .4]), np.array([.3, .61, .73])
    r = Rotation.from_rotvec([1., .5, 3.]).as_matrix()
    s = np.diag([1., .7, .8])
    ds = np.array([[.2, .1, .1], [.1, -.3, 0.], [.1, 0., -.1]])
    dr = skew(w) @ r
    ddr = skew(alpha) @ r + skew(w) @ dr
    out = angular_rates(r @ s, dr @ s + r @ ds, ddr @ s + 2 * dr @ ds)
    for actual, ref in zip(out, [r, w, alpha]):
        np.testing.assert_allclose(actual, ref, atol=1e-12)
    np.testing.assert_allclose(skew(G) @ np.array([0., .01, 0.]), [-.0980665, 0., 0.])


def geometry():
    from inputs import catalog, load_video

    row = catalog().query("subject=='Sub017' and condition=='eyes_closed'").iloc[0]
    data = load_video(row)
    _, _, _, info = standing(data, dict(rate=3., pixels=.12, noise=.03))
    h = info['H']
    assert h[1, 0, 3, 2] > 0 and h[0, 4, 3, 1] > 0
    upper = [1, 2, *range(9, 15)]
    np.testing.assert_array_equal(h[upper, 4, :4, 1], 0.)
    np.testing.assert_array_equal(h[upper, 4, 4, 1], 1.)
    np.testing.assert_allclose(h[upper, 0, 4, 0], -G[2], atol=1e-12)
    np.testing.assert_array_equal(h[3:9, :, 4], 0.)
    assert np.linalg.matrix_rank(h[:, 3:, :, 1].reshape(45, 47)) == 45
    assert np.all(np.linalg.norm(h, axis=(2, 3)) > 0)



def rigid_motion():
    """In a common rigid rotation, all the joint contributions must telescope."""
    rng = np.random.default_rng(8)
    joints = np.broadcast_to(rng.normal(size=(22,3)), (8,22,3))
    sites = np.broadcast_to(rng.normal(size=(15,3)), (8,15,3))
    eye = np.broadcast_to(np.eye(3), (8,15,3,3))
    rot = np.broadcast_to(Rotation.random(8, random_state=4).as_matrix()[:,None], eye.shape)
    w = np.broadcast_to(rng.normal(size=(8,1,3)), sites.shape)
    alpha = np.broadcast_to(rng.normal(size=(8,1,3)), sites.shape)
    position, acceleration = tree(dict(joints=joints, pos=sites), eye, rot, w, alpha)
    lever = np.einsum('tsij,tsj->tsi', rot, sites - joints[:, :1])
    np.testing.assert_allclose(position, lever, atol=1e-12)
    np.testing.assert_allclose(acceleration, np.cross(alpha, lever) + np.cross(w, np.cross(w, lever)), atol=1e-12)


def covariance_projection():
    """Compare the restricted-clock derivative covariances with a small explicit inverse."""
    from uncertainty import projected_block
    n = 11
    edge = (np.array([[0, 1, 2, 3]]), np.array([[-1., 0., 1., 0.]]),
            np.array([[.8, .3], [0., .5]]), np.zeros((1, 2)), np.array([1e6]))
    _, ab = translation(np.zeros((n, 2)), 5., .007, .08, [edge])
    offsets, columns = np.indices(ab.shape)
    valid = offsets + columns < ab.shape[1]
    precision = np.zeros((6*n, 6*n))
    precision[(offsets+columns)[valid], columns[valid]] = ab[valid]
    dense = np.linalg.inv(precision + np.tril(precision, -1).T)
    basis = np.linalg.qr(np.random.default_rng(7).normal(size=(n-2, 4)))[0]
    B = basis @ basis.T
    projection = np.kron(B, np.eye(6))
    select = np.arange(6, 6*(n-1))
    projected = projection @ dense[np.ix_(select, select)] @ projection.T
    expected = np.stack([projected[i:i+6, i:i+6] for i in range(0,len(projected),6)])
    np.testing.assert_allclose(projected_block(ab, basis, 2), expected, atol=1e-10, rtol=1e-6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic', action='store_true', help='Run without the recorded standing trial.')
    args = parser.parse_args()
    gaussian()
    rotation()
    if not args.synthetic:
        geometry()
        print('Recorded geometry, rank and bend checks passed.')
    rigid_motion()
    covariance_projection()
    print('Dense Gaussian reference, polar derivatives, sign, rigid-body and covariance tests passed')
