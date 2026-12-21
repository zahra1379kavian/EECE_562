"""Matérn angle states and the small-angle lumbar observation equations."""

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


def smooth_angles(angles, dt, leg_rates=None):
    rate = 2 * np.pi * .9
    generator = np.array([[0., 1., 0.], [0., 0., 1.], [-rate ** 3, -3 * rate ** 2, -3 * rate]])
    drive = np.diag([0., 0., 1.])
    stationary = solve_continuous_lyapunov(generator, -drive)
    transition = expm(generator * dt)
    process = stationary - transition @ stationary @ transition.T
    measurements = [(0, np.arange(3), angles, .003 ** 2)]
    if leg_rates is not None:
        measurements.append((1, np.arange(2), leg_rates, .035 ** 2))
    states = np.zeros((len(angles), 3, 3))
    covariances = np.zeros((len(angles), 3, 3, 3))
    x = np.zeros((3, 3))
    p = np.broadcast_to(stationary, (3, 3, 3)).copy()
    for i in range(len(angles)):
        x = x @ transition.T
        p = transition @ p @ transition.T + process
        for component, slots, values, noise in measurements:
            good = np.isfinite(values[i])
            take = slots[good]
            gain = p[take, :, component] / (p[take, component, component, None] + noise)
            x[take] += gain * (values[i, good] - x[take, component])[:, None]
            p[take] -= gain[:, :, None] * p[take, component, None, :]
        states[i], covariances[i] = x, p
    for i in range(len(angles) - 2, -1, -1):
        p = covariances[i]
        forecast = transition @ p @ transition.T + process
        gain = np.linalg.solve(forecast, transition @ p).transpose(0, 2, 1)
        error = states[i + 1] - states[i] @ transition.T
        states[i] += (gain @ error[..., None])[..., 0]
    return states.transpose(0, 2, 1)


def observation(states, geometry):
    shin, thigh, height, lower_share = geometry
    q, v, a = states.transpose(1, 0, 2)
    hip_acc = shin * a[:, 0] + thigh * a[:, 1]
    delta_q = np.column_stack([q[:, 2] - q[:, 1], q[:, 1] - q[:, 0]])
    delta_v = np.column_stack([v[:, 2] - v[:, 1], v[:, 1] - v[:, 0]])
    delta_a = np.column_stack([a[:, 2] - a[:, 1], a[:, 1] - a[:, 0]])
    acc = hip_acc + height * a[:, 2] - 9.80665 * q[:, 2]
    acc_bend = (1 - lower_share) * (height * delta_a - 9.80665 * delta_q)
    pitch_bend = (1 - lower_share) * delta_v
    sternum_bend = -lower_share * delta_v
    return np.column_stack([acc, v[:, 2], acc_bend, pitch_bend, sternum_bend, delta_v])


def sufficient_statistics(observed, actual, scales):
    designs = [observed[:, 2:4], observed[:, 4:6], observed[:, 6:8]]
    offsets = [observed[:, 0], observed[:, 1], observed[:, 1]]
    covariance = np.zeros((2, 2))
    cross = np.zeros(2)
    for estimate, offset, target, scale in zip(designs, offsets, actual.T, scales):
        good = np.isfinite(target)
        if not good.any():
            continue
        x = estimate[good]
        weight = 1 / (scale ** 2 * good.sum())
        covariance += weight * (x.T @ x)
        cross += weight * (x.T @ (target[good] - offset[good]))
    return covariance, cross


def fit(statistics, columns=(0, 1)):
    covariance = np.mean([cov for cov, _ in statistics], axis=0)
    cross = np.mean([cross for _, cross in statistics], axis=0)
    penalty = .05 * np.trace(covariance) / 2 + 1e-6
    active = np.ix_(columns, columns)
    beta = np.zeros(2)
    beta[list(columns)] = np.linalg.solve(covariance[active] + penalty * np.eye(len(columns)), cross[list(columns)])
    return beta.clip(-2, 2)
