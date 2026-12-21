"""Joint linear Gaussian state-space model of forward–backward quiet standing (PLAN.md, "The model").

Per clip the state holds four coordinates, shin tilt θs, thigh tilt θt, mean trunk tilt m and unexplained
bend e, each with its angle, rate and angular acceleration (12 values, ordered coordinate by coordinate).
Every coordinate is an independent Matérn 5/2 process with inverse time scale λ and stationary angle SD σ.
The camera observes three forward displacements; training may add the permitted IMU channels. Bend
coefficients, time scales, angle SDs and noise levels are pooled over participants and fitted by maximizing
the Kalman-filter likelihood. Prediction smooths the camera observations only.
"""

import math

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

GRAVITY = 9.80665
COORDINATES = ('shin', 'thigh', 'trunk', 'bend')
CHANNELS = ('camera_shin', 'camera_pelvis', 'camera_upper', 'lumbar_acc', 'lumbar_pitch', 'sternum_pitch', 'thigh_pitch', 'shin_pitch')
GEOMETRY = ('shin_length', 'thigh_length', 'shin_patch_height', 'trunk_span', 'lumbar_height', 'lower_share')
CAMERA = (0, 1, 2)
ALL = tuple(range(len(CHANNELS)))
VARIANTS = {
    'A': dict(channels=CAMERA + (3, 4), beta=(False, False), bend=False),
    'B': dict(channels=CAMERA + (3, 4), beta=(True, True), bend=True),
    'C': dict(channels=ALL, beta=(True, True), bend=True),
    'C_hip_only': dict(channels=ALL, beta=(True, False), bend=True),
    'C_knee_only': dict(channels=ALL, beta=(False, True), bend=True),
}
NAMES = [f'log_rate_{c}' for c in COORDINATES] + [f'log_sd_{c}' for c in COORDINATES] + [f'log_noise_{c}' for c in CHANNELS] + ['beta_hip', 'beta_knee']
# Starting values: 0.9 Hz corner, 5 mrad sway, 0.3 px camera noise, Opal-scale IMU noise.
START = np.r_[np.log([2 * np.pi * .9] * 4), np.log([.005, .005, .005, .003]), np.log([.3, .3, .3, .05, .005, .01, .005, .005]), 0., 0.]


def index(coordinate, order):
    return 3 * coordinate + order


def free_parameters(variant):
    spec = VARIANTS[variant]
    coordinates = [0, 1, 2] + ([3] if spec['bend'] else [])
    free = np.zeros(len(NAMES), bool)
    free[coordinates] = True
    free[[4 + c for c in coordinates]] = True
    free[[8 + c for c in spec['channels']]] = True
    free[16:18] = spec['beta']
    return free


def unpack(theta):
    return dict(rate=torch.exp(theta[0:4]), sd=torch.exp(theta[4:8]), noise=torch.exp(theta[8:16]), beta=theta[16:18])


def matern(rate, sd, dt):
    """Discrete transition, process covariance and stationary covariance of one Matérn 5/2 coordinate."""
    zero, one = torch.zeros_like(rate), torch.ones_like(rate)
    generator = torch.stack([torch.stack([zero, one, zero]), torch.stack([zero, zero, one]), torch.stack([-rate ** 3, -3 * rate ** 2, -3 * rate])])
    transition = torch.linalg.matrix_exp(generator * dt)
    k = rate ** 2 / 3
    stationary = sd ** 2 * torch.stack([torch.stack([one, zero, -k]), torch.stack([zero, k, zero]), torch.stack([-k, zero, rate ** 4])])
    return transition, stationary - transition @ stationary @ transition.T, stationary


def prior(parameters, dt):
    blocks = [matern(parameters['rate'][c], parameters['sd'][c], dt) for c in range(4)]
    return [torch.block_diag(*parts) for parts in zip(*blocks)]


def bend_rows(beta, lower_share, bend):
    """Coefficients of lumbar tilt θL = m + (1−w)d and upper-trunk tilt θU = m − w·d on (θs, θt, m, e)."""
    hip, knee = beta[0], beta[1]
    e = torch.ones_like(hip) if bend else torch.zeros_like(hip)
    d = torch.stack([-knee, knee - hip, hip, e])
    trunk = torch.tensor([0., 0., 1., 0.])
    w = lower_share[:, None]
    return trunk + (1 - w) * d, trunk - w * d, d


def observation_matrix(beta, geometry, bend):
    """Rows follow CHANNELS; geometry columns follow GEOMETRY. Returns (clips, 8, 12)."""
    geometry = torch.as_tensor(geometry)
    shin, thigh, patch, span, height, share = geometry.T
    lumbar, upper, _ = bend_rows(beta, share, bend)
    n = len(geometry)
    zero = torch.zeros(n)
    q = lambda c: index(c, 0)
    v = lambda c: index(c, 1)
    a = lambda c: index(c, 2)
    rows = [[{} for _ in range(12)] for _ in CHANNELS]
    rows[0][q(0)] = patch
    rows[1][q(0)], rows[1][q(1)] = shin, thigh
    rows[2][q(0)], rows[2][q(1)], rows[2][q(2)] = shin, thigh, span
    for c in range(4):
        rows[3][a(c)] = height * lumbar[:, c] + (shin if c == 0 else thigh if c == 1 else zero)
        rows[3][q(c)] = -GRAVITY * lumbar[:, c]
        rows[4][v(c)] = lumbar[:, c]
        rows[5][v(c)] = upper[:, c]
    rows[6][v(1)] = torch.ones(n)
    rows[7][v(0)] = torch.ones(n)
    return torch.stack([torch.stack([cell if torch.is_tensor(cell) else zero for cell in row], dim=1) for row in rows], dim=1)


def batch(clips, channels=ALL, rate=30.):
    """Pad clips into tensors. Missing observations are zero with mask 0."""
    length = max(len(c['Y']) for c in clips)
    shape = (len(clips), length, len(CHANNELS))
    Y, mask, scale = np.zeros(shape), np.zeros(shape), np.ones(shape)
    for i, c in enumerate(clips):
        good = np.isfinite(c['Y'])
        good[:, [k for k in range(len(CHANNELS)) if k not in channels]] = False
        Y[i, :len(c['Y'])] = np.where(good, c['Y'], 0.)
        mask[i, :len(c['Y'])] = good
        scale[i, :len(c['Y'])] = np.where(good, c['scale2'], 1.)
    geometry = np.array([c['geometry'] for c in clips])
    return dict(Y=torch.tensor(Y), mask=torch.tensor(mask), scale2=torch.tensor(scale), geometry=torch.tensor(geometry), dt=1 / rate, active=torch.tensor(mask.any(axis=(0, 2))))


def log_likelihood(theta, data, variant):
    spec = VARIANTS[variant]
    channels = list(spec['channels'])
    p = unpack(theta)
    transition, process, stationary = prior(p, data['dt'])
    H = observation_matrix(p['beta'], data['geometry'], spec['bend'])[:, channels]
    noise = p['noise'][channels] ** 2
    Y, M, S2 = data['Y'][..., channels], data['mask'][..., channels], data['scale2'][..., channels]
    clips = len(Y)
    x = Y.new_zeros(clips, 12)
    P = stationary.expand(clips, 12, 12)
    total = 0.
    for t in range(Y.shape[1]):
        if t:
            x = x @ transition.T
            P = transition @ P @ transition.T + process
        if not data['active'][t]:
            continue
        m = M[:, t]
        Hm = H * m[..., None]
        HP = Hm @ P
        S = HP @ Hm.transpose(1, 2) + torch.diag_embed(noise * S2[:, t] * m + (1 - m))
        L = torch.linalg.cholesky(S)
        innovation = (Y[:, t] - (Hm @ x[..., None])[..., 0]) * m
        solved = torch.cholesky_solve(torch.cat([innovation[..., None], HP], dim=-1), L)
        x = x + (HP.transpose(1, 2) @ solved[..., :1])[..., 0]
        P = P - HP.transpose(1, 2) @ solved[..., 1:]
        P = .5 * (P + P.transpose(1, 2))
        total = total - torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum() - .5 * (innovation * solved[..., 0]).sum()
    return total - .5 * math.log(2 * math.pi) * M.sum()


def fit(data, variant, start=START, max_iter=200):
    """Maximum likelihood over the free parameters. Returns the full parameter vector and diagnostics."""
    free = torch.tensor(free_parameters(variant))
    base = torch.as_tensor(np.asarray(start, float)).clone()
    base[~free & (torch.arange(len(NAMES)) >= 16)] = 0.
    z = base[free].clone().requires_grad_(True)
    count = data['mask'][..., list(VARIANTS[variant]['channels'])].sum()
    optimizer = torch.optim.LBFGS([z], lr=1, max_iter=max_iter, tolerance_grad=1e-6, tolerance_change=1e-11, history_size=20, line_search_fn='strong_wolfe')
    evaluations = []

    def objective():
        optimizer.zero_grad()
        theta = base.masked_scatter(free, z)
        loss = -log_likelihood(theta, data, variant) / count
        loss.backward()
        evaluations.append(float(loss))
        return loss

    optimizer.step(objective)
    theta = base.masked_scatter(free, z.detach())
    with torch.no_grad():
        final = -float(log_likelihood(theta, data, variant))
    gradient = float(z.grad.abs().max()) if z.grad is not None else np.nan
    return theta.numpy(), dict(negative_log_likelihood=final, observations=float(count), evaluations=len(evaluations), max_gradient=gradient)


def standard_errors(theta, data, variant):
    """Observed-information standard errors of the free parameters (inverse Hessian of −log L)."""
    free = torch.tensor(free_parameters(variant))
    base = torch.as_tensor(theta)

    def negative(z):
        return -log_likelihood(base.masked_scatter(free, z), data, variant)

    hessian = torch.autograd.functional.hessian(negative, base[free].clone()).numpy()
    covariance = np.linalg.pinv(hessian)
    names = [n for n, f in zip(NAMES, free.numpy()) if f]
    return names, covariance


def smooth(theta, clip, variant, channels=CAMERA, rate=30.):
    """Rauch–Tung–Striebel smoother for one clip using only `channels`. Returns means (T, 12) and covariances."""
    spec = VARIANTS[variant]
    with torch.no_grad():
        p = unpack(torch.as_tensor(theta))
        transition, process, stationary = [m.numpy() for m in prior(p, 1 / rate)]
        H = observation_matrix(p['beta'], clip['geometry'][None], spec['bend'])[0].numpy()
        noise = p['noise'].numpy() ** 2
    channels = [c for c in channels if c in spec['channels'] or c in CAMERA]
    Y, scale2 = clip['Y'][:, channels], clip['scale2'][:, channels]
    H, noise = H[channels], noise[channels]
    n = len(Y)
    xf, Pf, xp, Pp = np.zeros((n, 12)), np.zeros((n, 12, 12)), np.zeros((n, 12)), np.zeros((n, 12, 12))
    x, P = np.zeros(12), stationary.copy()
    for t in range(n):
        if t:
            x, P = transition @ x, transition @ P @ transition.T + process
        xp[t], Pp[t] = x, P
        good = np.isfinite(Y[t])
        if good.any():
            h = H[good]
            S = h @ P @ h.T + np.diag(noise[good] * scale2[t, good])
            K = np.linalg.solve(S, h @ P).T
            x = x + K @ (Y[t, good] - h @ x)
            P = P - K @ h @ P
            P = .5 * (P + P.T)
        xf[t], Pf[t] = x, P
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(n - 2, -1, -1):
        G = np.linalg.solve(Pp[t + 1], transition @ Pf[t]).T
        xs[t] = xf[t] + G @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + G @ (Ps[t + 1] - Pp[t + 1]) @ G.T
    return xs, Ps


def lumbar_outputs(theta, geometry, variant, mean, covariance):
    """Predicted lumbar AP specific force, pitch rate and bend rate with their predictive SDs."""
    spec = VARIANTS[variant]
    with torch.no_grad():
        p = unpack(torch.as_tensor(theta))
        H = observation_matrix(p['beta'], np.asarray(geometry)[None], spec['bend'])[0].numpy()
        _, _, d = bend_rows(p['beta'], torch.tensor([geometry[5]]), False)
        noise = p['noise'].numpy()
    bend = np.zeros(12)
    bend[[index(c, 1) for c in range(4)]] = d.numpy()
    out = {}
    for name, row, sensor in [('acc', H[3], noise[3]), ('pitch', H[4], noise[4]), ('bend_rate', bend, 0.)]:
        out[name] = mean @ row
        out[name + '_sd'] = np.sqrt(np.einsum('i,tij,j->t', row, covariance, row) + sensor ** 2)
    return out
