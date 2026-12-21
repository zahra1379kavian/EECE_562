"""Gaussian Kalman log likelihood and its matrix derivatives for small, repeated fits."""

import numpy as np
from numba import njit


@njit(cache=True)
def likelihood(y, a, q, p0, h, variance):
    """Forward innovations and backward information recursion. Missing observations have no score."""
    n, m = y.shape
    d = len(a)
    eye = np.eye(d)
    x = np.zeros(d)
    p = p0.copy()
    observed = np.isfinite(y)
    filtered = np.empty((n, d))
    weighted = np.empty((n, m))
    gains = np.empty((n, d, m))
    cov = np.empty((n, d, d))
    precision = np.empty((n, m, m))
    slot = np.empty(n, np.int64)
    last = -1
    stable = False
    ll = 0.
    logdet = 0.
    gain = np.zeros((d, m))
    w = np.zeros((m, m))
    for t in range(n):
        if t:
            x = a @ x
        if not stable or not np.array_equal(observed[t], observed[t - 1]):
            prior = a @ p @ a.T + q if t else p0
            ht = h * observed[t].reshape(m, 1)
            hp = ht @ prior
            s = hp @ ht.T + np.diag(np.where(observed[t], variance, 1.))
            w = np.ascontiguousarray(np.linalg.inv(s))
            gain = np.ascontiguousarray((w @ hp).T)
            post = prior - gain @ hp
            post = .5 * (post + post.T)
            stable = t > 0 and np.max(np.abs(post - p)) < 1e-12 * np.max(np.abs(post))
            p = post
            last += 1
            gains[last], cov[last], precision[last] = gain, p, w
            logdet = np.linalg.slogdet(s)[1]
        slot[t] = last
        v = np.where(observed[t], y[t] - h @ x, 0.)
        weighted[t] = w @ v
        ll -= .5 * (logdet + v @ weighted[t])
        x += gain @ v
        filtered[t] = x
    # r and info are the first and negative second derivatives of future log likelihood
    # w.r.t. the state mean. The second derivative is independent of the observed values.
    r = np.zeros(d)
    info = np.zeros((d, d))
    da, dq = np.zeros_like(a), np.zeros_like(q)
    dh, dv = np.zeros_like(h), np.zeros(m)
    correction = np.zeros_like(h)
    curvature = np.zeros(m)
    cross = np.zeros_like(a)
    steady = False
    for t in range(n - 1, -1, -1):
        j = slot[t]
        p, gain = cov[j], gains[j]
        future = a.T @ r
        smooth = filtered[t] + p @ future
        u = weighted[t] - gain.T @ future
        if not steady or j != slot[t + 1]:
            ht = h * observed[t].reshape(m, 1)
            cross = info @ a @ p
            predicted = a.T @ info @ a
            kn = gain.T @ predicted
            correction = kn @ p - gain.T
            curvature = np.diag(precision[j]) + np.sum(kn * gain.T, axis=1)
            left = eye - gain @ ht
            updated = ht.T @ precision[j] @ ht + left.T @ predicted @ left
            updated = .5 * (updated + updated.T)
            steady = t < n - 1 and j == slot[t + 1] and np.max(np.abs(updated - info)) < 1e-12 * np.max(np.abs(updated))
        da += np.outer(r, smooth) - cross
        dq += .5 * (np.outer(r, r) - info)
        dh += np.outer(u, smooth) + correction
        dv += .5 * (u * u - curvature) * observed[t]
        r = future + h.T @ u
        info = updated
    dp = .5 * (np.outer(r, r) - info)
    return ll - .5 * observed.sum() * np.log(2 * np.pi), da, dq, dp, dh, dv
