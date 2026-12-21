"""Exact Matérn 5/2 smoothing in information form. States are ordered by time, derivative and coordinate."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm, solveh_banded

sys.path.append(str(Path(__file__).resolve().parents[1]))
from imu_kinematics import FS


@lru_cache(None)
def prior(rate, sd):
    f = np.array([[0., 1., 0.], [0., 0., 1.], [-rate**3, -3 * rate**2, -3 * rate]])
    a = expm(f / FS)
    k = rate**2 / 3
    p = sd**2 * np.array([[1., 0., -k], [0., k, 0.], [-k, 0., rate**4]])
    q = p - a @ p @ a.T
    return a, (q + q.T) / 2, p


def precision(n, rate, sd, dim=1, width=5):
    a, q, p = prior(rate, sd)
    right = np.linalg.inv(q)
    left, cross, initial = a.T @ right @ a, -right @ a, np.linalg.inv(p)
    ab = np.zeros((width + 1, n * 3 * dim))
    for r, c in np.ndindex(3, 3):
        if r >= c:
            block = ab[dim * (r - c)].reshape(n, 3, dim)[:, c]
            block[0] += initial[r, c]
            block[:-1] += left[r, c]
            block[1:] += right[r, c]
        ab[dim * (3 + r - c)].reshape(n, 3, dim)[:-1, c] += cross[r, c]
    return ab


def smooth(y, rate, sd, noise):
    """All columns have the same scalar observation model and the same time covariance."""
    n = len(y)
    ab = precision(n, rate, sd)
    ab[0, ::3] += noise**-2
    b = np.zeros((n * 3, y.size // n))
    b[::3] = y.reshape(n, -1) / noise**2
    x = solveh_banded(ab, b, lower=True)
    return x.reshape(n, 3, *y.shape[1:]), ab


def edge(view, grid):
    t = (view['times'] - grid[0]) * FS
    left = np.floor(t).astype(int).clip(0, len(grid) - 2)
    a, b = (t - left).T
    ix = np.column_stack([left[:, 0], left[:, 0] + 1, left[:, 1], left[:, 1] + 1])
    weights = np.column_stack((a - 1, -a, 1 - b, b))
    return ix, weights


def translation(y, rate, sd, noise, edges):
    """Each edge is an observation of a projected change between two interpolated times."""
    n, dim = y.shape
    h = dim * 3
    lag = max([5] + [int((ix[:, -1] - ix[:, 0]).max()) for ix, *_ in edges if len(ix)])
    ab = precision(n, rate, sd, dim, h * lag + dim - 1)
    rhs = np.zeros((n, 3, dim))
    ab[0].reshape(n, 3, dim)[:, 0] += noise**-2
    rhs[:, 0] = y / noise**2
    r, c = np.indices((dim, dim)).reshape(2, -1)
    for ix, w, proj, delta, weight in edges:
        measured = delta @ proj
        normal = (proj.T @ proj).ravel()
        for i in range(4):
            u = weight * w[:, i]
            np.add.at(rhs[:, 0], ix[:, i], u[:, None] * measured)
            for j in range(4):
                offset = h * (ix[:, i] - ix[:, j])[:, None] + (r - c)
                col = ix[:, j, None] * h + c
                val = (u * w[:, j])[:, None] * normal
                valid = offset >= 0
                np.add.at(ab, (offset[valid], col[valid]), val[valid])
    return solveh_banded(ab, rhs.ravel(), lower=True).reshape(n, 3, dim), ab
