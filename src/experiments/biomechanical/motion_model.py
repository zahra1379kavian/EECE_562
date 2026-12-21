"""Moving-base kinematics using derivatives of the polar factor of the smoothed pose."""
import numpy as np
from scipy.spatial.transform import Rotation

from gaussian import edge, smooth, translation
from imu_kinematics import SITES, interp, kinematics_values
from skeleton import G, pose, project, skew, standing


def apply(matrix, v):
    return (matrix @ v[..., None])[..., 0]


def angular_rates(m, dm, ddm):
    """Differentiate M = R S with S symmetric. Return spatial rates in world coordinates."""
    r = project(m)
    rt = r.swapaxes(-1, -2)
    s = rt @ m
    system = np.trace(s, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) - s
    def solve(v):
        rhs = v - v.swapaxes(-1, -2)
        b = rhs[..., [2, 0, 1], [1, 2, 0]]
        return np.linalg.solve(system, b[..., None])[..., 0]
    w = solve(rt @ dm)
    omega = skew(w)
    ds = rt @ dm - omega @ s
    alpha = solve(rt @ ddm - omega @ (omega @ s + 2 * ds))
    return r, apply(r, w), apply(r, alpha)


def tree(data, raw, r, w, alpha):
    """Move each child with its parent joint. Fixed offsets are estimated in segment axes."""
    joints = data['joints']
    zero = np.zeros((len(r), 2, 3))
    offsets = np.empty((len(r), 15, 2, 3))
    def step(start, site, pivot, end):
        local = np.einsum('tij,ti->tj', raw[:, site], end - joints[:, pivot]).mean(0)
        v = r[:, site] @ local
        tangential = np.cross(alpha[:, site], v)
        centripetal = np.cross(w[:, site], np.cross(w[:, site], v))
        return start + np.stack([v, tangential + centripetal], 1)
    def attach(start, site, pivot):
        offsets[:, site] = step(start, site, pivot, data['pos'][:, site])
    attach(zero, 0, 0)
    back = step(zero, 0, 0, joints[:, 6])
    attach(back, 1, 6)
    neck = step(back, 1, 6, joints[:, 12])
    attach(neck, 2, 12)
    for k in [0, 1]:
        hip = step(zero, 0, 0, joints[:, 1+k])
        knee = step(hip, 3+k, 1+k, joints[:, 4+k])
        ankle = step(knee, 5+k, 4+k, joints[:, 7+k])
        attach(hip, 3+k, 1+k)
        attach(knee, 5+k, 4+k)
        attach(ankle, 7+k, 7+k)
        shoulder = step(back, 1, 6, joints[:, 16+k])
        elbow = step(shoulder, 9+k, 16+k, joints[:, 18+k])
        wrist = step(elbow, 11+k, 18+k, joints[:, 20+k])
        attach(shoulder, 9+k, 16+k)
        attach(elbow, 11+k, 18+k)
        attach(wrist, 13+k, 20+k)
    return offsets[:, :, 0], offsets[:, :, 1]


def pelvis(data, offsets, cfg):
    root = data['joints'][:, 0]
    grid = data['grid']
    trend = np.linspace(root[0], root[-1], len(grid))
    edges = []
    for view in data['cameras']:
        ix, weights = edge(view, grid)
        delta = view['d']
        P = view['P']
        adjustment = np.einsum('ij,ijks->iks', weights, (offsets + trend[:, None])[ix]) @ P.T
        ref = np.einsum('ij,ijks->iks', weights, data['pos'][ix]) @ P.T
        valid = np.isfinite(delta).all(2)
        obs = np.where(valid[..., None], delta, 0.)
        variance = (cfg['pixels'] / view['scale'][:, None])**2 + .12**2 * (ref**2).sum(2) + .35**2 * ((obs - ref)**2).sum(2)
        prec = valid / variance
        total = prec.sum(1)
        d = ((obs - adjustment) * prec[..., None]).sum(1) / total.clip(1e-12)[:, None]
        edges.append((ix, weights, P, d, total))
    x, _ = translation(root - trend, cfg['root_rate'], .30, .006, edges)
    return x[:, 2]


def moving(data, cfg):
    raw = pose(data)
    center = raw.mean(0)
    state, _ = smooth(raw - center, cfg['rate'], .35, .025)
    r, w, alpha = angular_rates(state[:, 0] + center, state[:, 1], state[:, 2])
    offsets, acc = tree(data, raw, r, w, alpha)
    root = pelvis(data, offsets, cfg)
    rt = r.swapaxes(-1, -2)
    force = apply(rt, acc + root[:, None] + G)
    return np.concatenate([force, apply(rt, w)], axis=2), r


def reconstruct(data, cfg):
    t, grid = data['t'], data['grid']
    details = {}
    if data['info']['task'] == 'sway':
        signal, tilt, frame, details = standing(data, cfg)
        angles = interp(t, grid, tilt)
        rotations = frame @ Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(len(t), 15, 3, 3)
    else:
        signal, r = moving(data, cfg)
        rotations = project(interp(t, grid, r))
    values = interp(t, grid, signal)
    sensors = {}
    for j, s in enumerate(SITES):
        orientation = Rotation.from_matrix(rotations[:, j])
        fields = kinematics_values(orientation, values[:, j, :3], np.diff(t))
        fields['Gyroscope'] = values[:, j, 3:]
        sensors[s] = fields
    return sensors, details
