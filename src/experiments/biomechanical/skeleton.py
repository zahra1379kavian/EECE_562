"""Kinematic maps in world axes (moving) or the initial forward, left and up frame (standing)."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from gaussian import edge, smooth, translation
from imu_kinematics import SITES, interp

OUT = Path(__file__).resolve().parent / 'results'

G = np.array([0., 0., 9.80665])
assert SITES == ['6360','7490','7507','6306','6307','7450','7464','7469','7452','7457','7461','7468','7467','7449','7445']


def pose(data):
    r = Rotation.from_quat(data['quat'].reshape(-1, 4)[:, [1, 2, 3, 0]])
    return interp(data['grid'], data['t'], r.as_matrix().reshape(len(data['t']), 15, 3, 3))


def project(m):
    u, s, v = np.linalg.svd(m)
    u[..., -1] *= np.sign(np.linalg.det(u @ v))[..., None]
    return u @ v


def skew(v):
    return np.cross(np.eye(3), np.asarray(v)[..., None, :])


def basis(data):
    left = np.mean(data['pos'][:, 3] - data['pos'][:, 4], axis=0)
    left[2] = 0.
    left /= np.linalg.norm(left)
    return np.column_stack([np.cross(left, [0., 0., 1.]), left, [0., 0., 1.]])


def relative_angles(data, frame):
    m = pose(data)
    r = frame.T @ m @ project(m.mean(0)).transpose(0, 2, 1) @ frame
    a = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(len(m), 15, 3)
    return a - a.mean(0)


def lateral(data, frame, cfg):
    """Estimate forward sway and roll using tracks disjoint from the three sagittal rows."""
    keep = [2, 3, 4, 9, 10]
    floor = data['joints'][:, [7, 8], 2].mean()
    h = data['pos'][:, keep, 2].mean(0) - floor
    edges = []
    for view in data['cameras']:
        delta = view['d'][:, keep]
        valid = np.isfinite(delta).all(2)
        d = np.where(valid[..., None], delta, 0.)
        variance = (cfg['pixels'] / view['scale'][:, None])**2 + .01 * (d**2).sum(2)
        weights = valid / variance
        total = weights @ (h**2)
        value = ((weights * h)[..., None] * d).sum(1) / total.clip(1e-12)[:, None]
        axes = view['P'] @ frame[:, :2] * [1., -1.]
        edges.append((*edge(view, data['grid']), axes, value, total))
    return translation(np.zeros((len(data['grid']), 2)), cfg['rate'], .007, np.inf, edges)


def sagittal(data, angles, cfg):
    """Use the fitted posterior on its exact clock. Outside the matched set use video angles alone."""
    path = OUT / 'core' / (data['info']['clip_id'] + '.npz')
    if path.exists():
        with np.load(path) as f:
            core = dict(f)
        grid = core['grid']
        np.testing.assert_allclose(grid, data['grid'][1:len(grid)+1], atol=1e-8, rtol=0)
        mu = interp(data['grid'], grid, core['means']).reshape(-1, 4, 3)
        return mu, core
    j = data['joints'].mean(0)
    ls, lt = np.linalg.norm(j[7] - j[4]), np.linalg.norm(j[4] - j[1])
    span = np.linalg.norm(j[16:18].mean(0) - j[0])
    geometry = np.array([ls, lt, .38 * ls, .65 * span, j[3, 2] - j[0, 2], .5])
    theta = angles[:, :, 1]
    observed = np.column_stack([theta[:, 5], theta[:, 3], theta[:, :2].mean(1), theta[:, 0] - theta[:, 1]])
    mu, _ = smooth(observed, cfg['rate'], .007, cfg['noise'])
    return mu.transpose(0, 2, 1), dict(geometry=geometry, side='left', beta=[0., 0.], pose_pitch=True)


def angular_map(core, angles, data, frame):
    """Four sagittal states, forward sway, roll and 41 additional pose coordinates."""
    side = int(str(core['side']) == 'right')
    hip, knee = core['beta']
    share = core['geometry'][-1]
    b = np.zeros((15, 3, 47))
    bend = np.array([-knee, knee - hip, hip, 1.])
    b[0, 1, :4] = np.eye(4)[2] + (1 - share) * bend
    if core.get('pose_pitch', False):
        # The pose-only fallback directly observes the two trunk angles.
        b[1, 1, :4] = np.eye(4)[2] - share * bend
    else:
        # The lumbar fit does not identify upper pitch. Use the video sway estimate.
        b[1, 1, 4] = 1.
    b[5 + side, 1, 0] = b[3 + side, 1, 1] = 1.
    anchors = [0, 1, 3 + side, 5 + side]
    ankle = data['joints'][:, 7:9].mean(1)
    line = (data['pos'][:, 1] - ankle) @ frame
    common = -np.arctan2(line[:, 1], line[:, 2])
    common -= common.mean()
    columns = []
    for s in anchors:
        b[s, 0, 5] = 1.
        for axis, value in [(0, angles[:, s, 0] - common), (2, angles[:, s, 2])]:
            b[s, axis, 6 + len(columns)] = 1.
            columns.append(value)
    refs = {4-side:3+side, 6-side:5+side, 2:1, 9:1, 10:1, 11:9, 12:10, 13:11, 14:12, 7:None, 8:None}
    for s, ref in refs.items():
        obs = angles[:, s].copy()
        if ref is not None:
            b[s] = b[ref]
            obs -= angles[:, ref]
        for axis in range(3):
            b[s, axis, 6 + len(columns)] = 1.
            columns.append(obs[:, axis])
    assert len(columns) == 41
    return b, np.column_stack(columns)


def position_map(core, b, j, pos):
    """First-order forward kinematics. The reference ankle is fixed, the opposite ankle can move."""
    a = int(str(core['side']) == 'right')
    c = 1 - a
    shin, thigh, patch, span, height, share = core['geometry']
    J = np.zeros_like(b)
    def step(start, site, lever):
        return start - skew(lever) @ b[site]
    def leg(s, bone, distance):
        length = shin if bone == 'shin' else thigh
        dx = j[4+s, 0] - j[7+s, 0] if bone == 'shin' else j[1+s, 0] - j[4+s, 0]
        return np.array([dx * distance / length, 0., distance])
    ankle = np.zeros_like(b[0])
    knee = step(ankle, 5+a, leg(a, 'shin', shin))
    pelvis = step(knee, 3+a, leg(a, 'thigh', thigh))
    J[5+a] = step(ankle, 5+a, leg(a, 'shin', patch))
    J[3+a] = step(knee, 3+a, leg(a, 'thigh', .52 * thigh))
    J[7+a] = step(ankle, 7+a, pos[7+a] - j[7+a])
    J[3+c] = step(pelvis, 3+c, leg(c, 'thigh', -.48 * thigh))
    other = step(pelvis, 3+c, leg(c, 'thigh', -thigh))
    J[5+c] = step(other, 5+c, leg(c, 'shin', patch - shin))
    free = step(other, 5+c, leg(c, 'shin', -shin))
    J[7+c] = step(free, 7+c, pos[7+c] - j[7+c])
    J[0] = step(pelvis, 0, [0., 0., height])
    middle = step(pelvis, 0, [0., 0., share * span])
    J[1] = step(middle, 1, [0., 0., (1 - share) * span])
    neck = step(J[1], 1, j[12] - pos[1])
    J[2] = step(neck, 2, pos[2] - j[12])
    for i in range(2):
        shoulder = step(J[1], 1, j[16+i] - pos[1])
        elbow = step(shoulder, 9+i, j[18+i] - j[16+i])
        wrist = step(elbow, 11+i, j[20+i] - j[18+i])
        J[9+i] = step(shoulder, 9+i, pos[9+i] - j[16+i])
        J[11+i] = step(elbow, 11+i, pos[11+i] - j[18+i])
        J[13+i] = step(wrist, 13+i, pos[13+i] - j[20+i])
    return J


def standing_map(b, J):
    H = np.zeros((15, 6, b.shape[-1], 3))
    H[:, :3, :, 0] = skew(G) @ b
    H[:, :3, :, 2] = J
    H[:, 3:, :, 1] = b
    return H


def standing(data, cfg):
    frame = basis(data)
    angles = relative_angles(data, frame)
    ap, core = sagittal(data, angles, cfg)
    b, obs = angular_map(core, angles, data, frame)
    J = position_map(core, b, data['joints'].mean(0) @ frame, data['pos'].mean(0) @ frame)
    sway, lateral_precision = lateral(data, frame, cfg)
    extra, pose_precision = smooth(obs, cfg['rate'], .007, cfg['noise'])
    x = np.concatenate([ap, sway.transpose(0, 2, 1), extra.transpose(0, 2, 1)], axis=1)
    H = standing_map(b, J)
    signals = (x.reshape(len(x), -1) @ H.reshape(90, -1).T).reshape(-1, 15, 6)
    signals[:, :, :3] += G
    tilt = (x[:, :, 0] @ b.reshape(45, -1).T).reshape(-1, 15, 3)
    details = {}
    if 'grid' in core:
        np.testing.assert_allclose(H[0, [0, 4], :4].reshape(2, -1), core['rows'], atol=1e-12)
        np.testing.assert_allclose(H[0, [0, 4], 4:], 0., atol=1e-12)
        clock = slice(1, len(core['grid']) + 1)
        details = dict(time=core['grid'], signals=signals[clock], sway=sway[clock, :, 0], H=H,
                       lateral=lateral_precision, pose=pose_precision, noise=core['noise'])
    return signals, tilt, frame, details
