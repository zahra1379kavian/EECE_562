"""Batch Gaussian smoothing of site motion. Only video-derived arrays enter reconstruct()."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm, solveh_banded
from scipy.spatial.transform import Rotation

sys.path.append(str(Path(__file__).resolve().parents[1]))
from imu_kinematics import FS, NEIGHBORS, SITES, interp, kinematics_values

G = np.array([0., 0., 9.80665])
NEIGHBOR = [SITES.index(NEIGHBORS[s]) for s in SITES]
FEET = [SITES.index(s) for s in ('7469', '7452')]


@lru_cache(None)
def dynamics(rate, scale):
    dt = 1 / FS
    if rate:
        f = np.array([[0., 1., 0.], [0., 0., 1.], [-rate**3, -3 * rate**2, -3 * rate]])
        a = expm(f * dt)
        k = rate**2 / 3
        cov = scale**2 * np.array([[1., 0., -k], [0., k, 0.], [-k, 0., rate**4]])
        return a, cov - a @ cov @ a.T, np.linalg.inv(cov)
    a = np.array([[1., dt, dt**2 / 2], [0., 1., dt], [0., 0., 1.]])
    q = np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6], [dt**4 / 8, dt**3 / 3, dt**2 / 2], [dt**3 / 6, dt**2 / 2, dt]])
    return a, q * scale**2, np.zeros((3, 3))


def system(y, rate, scales, sd, width):
    """Lower diagonals of posterior precision in time, derivative, coordinate order."""
    n, dim = y.shape
    h = 3 * dim
    ab = np.zeros((width + 1, h * n))
    b = np.zeros((n, 3, dim))
    b[:, 0] = y / sd**2
    for j, scale in enumerate(scales):
        a, q, initial = dynamics(rate, scale)
        w = np.linalg.inv(q)
        left = a.T @ w @ a
        cross = -w @ a
        for r in range(3):
            for c in range(3):
                start = j + c * dim
                if r >= c:
                    line = ab[(r - c) * dim, start::h]
                    line[:-1] += left[r, c]
                    line[1:] += w[r, c]
                    line[0] += initial[r, c]
                ab[h + (r - c) * dim, start:-h:h] += cross[r, c]
        ab[0, j::h] += 1 / sd**2
    return ab, b.reshape(-1)


def observations(data, sway, pixels):
    """AllTracker displacements are differences of two interpolated positions."""
    edges = []
    for view in data['cameras']:
        t = (view['times'] - data['grid'][0]) * FS
        left = np.floor(t).astype(int).clip(0, len(data['grid']) - 2)
        a, b = (t - left).T
        indices = np.column_stack((left[:, 0], left[:, 0] + 1, left[:, 1], left[:, 1] + 1))
        weights = np.column_stack((a - 1, -a, 1 - b, b))
        proj, delta = view['P'], view['d']
        good = np.isfinite(delta).all(2)
        delta = np.where(good[:, :, None], delta, 0.)
        noise = pixels / view['scale'][:, None]
        if sway:
            # Limit the influence of implausibly large single-frame jumps.
            variance = noise**2 + (.08 * np.linalg.norm(delta, axis=2))**2
        else:
            ref = np.einsum('ij,ijkd->ikd', weights, data['pos'][indices]) @ proj.T
            variance = noise**2 + (.12 * np.linalg.norm(ref, axis=2))**2 + (.35 * np.linalg.norm(delta - ref, axis=2))**2
        precision = good / variance
        edges.append((indices, weights, proj.T @ proj, delta @ proj, precision))
    return edges


def update(ab, rhs, edges, j):
    for idx, w, normal, measured, precision in edges:
        if not len(idx):
            continue
        # Include both contributions if two endpoints have a grid cell in common.
        for a in range(4):
            weight = w[:, a] * precision[:, j]
            np.add.at(rhs.reshape(-1, 9)[:, :3], idx[:, a], weight[:, None] * measured[:, j])
            for b in range(4):
                lag = (idx[:, a] - idx[:, b]) * 9
                rows, cols = np.indices((3, 3))
                offset = lag[:, None] + (rows - cols).ravel()
                column = idx[:, b, None] * 9 + cols.ravel()
                values = (weight * w[:, b])[:, None] * normal.ravel()
                keep = offset >= 0
                np.add.at(ab, (offset[keep], column[keep]), values[keep])


def positions(data, config):
    raw = data['pos']
    n = len(raw)
    sway = 'rate' in config
    edges = observations(data, sway, config['pixels'])
    floor = np.median(raw[:, FEET, 2])
    heights = (np.median(raw[:, :, 2], axis=0) - floor).clip(.16)
    center = raw.mean(0)
    sd = config['body_sd']
    rate = config.get('rate', 0.)
    state = np.empty((n, len(SITES), 3, 3))
    for j, height in enumerate(heights):
        if sway:
            scales = (height * .007, height * .007, height * .0015)
        else:
            scales = (sd * (2 * np.pi * config['hz'])**3 / np.sqrt(FS),) * 3
        ab, rhs = system(raw[:, j] - center[j], rate, scales, sd, 47)
        update(ab, rhs, edges, j)
        state[:, j] = solveh_banded(ab, rhs, lower=True, overwrite_ab=True).reshape(n, 3, 3)
    return center + state[:, :, 0], state[:, :, 2], heights


def project_rotation(matrix):
    u, _, v = np.linalg.svd(matrix)
    u[..., -1] *= np.sign(np.linalg.det(u @ v))[..., None]
    return u @ v


def orientations(data, pos, height, config):
    t, grid = data['t'], data['grid']
    rot = Rotation.from_quat(data['quat'].reshape(-1, 4)[:, [1, 2, 3, 0]])
    body = interp(grid, t, rot.as_matrix().reshape(len(t), -1, 3, 3))
    if 'rate' in config:
        center = project_rotation(body.mean(0))
        lean = np.cross([0., 0., 1.], pos - pos.mean(0)) / height[None, :, None]
        tilt = Rotation.from_rotvec(lean.reshape(-1, 3)).as_matrix().reshape(body.shape) @ center
        obs = tilt + config['pose'] * (body - tilt)
        rate, scale, noise = config['rate'], .007, .006
    else:
        raw = data['pos']
        bone = raw - raw[:, NEIGHBOR]
        change = pos - pos[:, NEIGHBOR] - bone
        correction = np.cross(bone, change) / np.square(bone).sum(2, keepdims=True).clip(.05**2)
        update_rot = Rotation.from_rotvec(.15 * correction.reshape(-1, 3))
        obs = update_rot.as_matrix().reshape(body.shape) @ body
        center = body.mean(0)
        rate, scale, noise = 0., (2 * np.pi * config['rot_hz'])**3 / np.sqrt(FS), 1.
    ab, _ = system(np.zeros((len(grid), 1)), rate, [scale], noise, 5)
    rhs = np.zeros((len(grid), 3, len(SITES) * 9))
    rhs[:, 0] = (obs - center).reshape(len(grid), -1) / noise**2
    smooth = solveh_banded(ab, rhs.reshape(3 * len(grid), -1), lower=True)[::3]
    matrix = interp(t, grid, smooth.reshape(body.shape)) + center
    rot = project_rotation(matrix)
    if 'rate' in config:
        # The wearable preprocessing defines upright axes during quiet standing.
        left = np.mean(data['pos'][:, 3] - data['pos'][:, 4], axis=0)
        left[2] = 0.
        left /= np.linalg.norm(left)
        up = np.array([0., 0., 1.])
        frame = np.column_stack([np.cross(left, up), left, up])
        rot = rot @ center.transpose(0, 2, 1) @ frame
    return rot


def reconstruct(data, config):
    pos, acc, height = positions(data, config)
    rot = orientations(data, pos, height, config)
    acceleration = interp(data['t'], data['grid'], acc)
    force = np.einsum('tsij,tsi->tsj', rot, acceleration + G)
    dt = np.diff(data['t'])
    sensors = {}
    for j, s in enumerate(SITES):
        values = kinematics_values(Rotation.from_matrix(rot[:, j]), force[:, j], dt)
        sensors[s] = {k:x.astype('float32') for k, x in values.items()}
    return sensors
