# Astron Built this AP
# Project 131 | Kalman filtering and sensor fusion | Sounding-rocket trajectory reconstruction across a GPS outage
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Vertical-channel navigation for a sounding rocket from an accelerometer and
# GPS, with a Kalman filter for the real-time estimate and a
# Rauch-Tung-Striebel smoother for post-flight reconstruction.
#
# State z = [h, v, b, s]: altitude, vertical velocity, accelerometer bias and
# accelerometer scale-factor error. The accelerometer reads specific force f
# along the vertical, so the vehicle's true acceleration is
#
#     h'' = f_true - g(h),   f_meas = (f_true + b + n) / (1 - s)
#  => h'' = f_meas - s f_meas - b - n - g0 + (2 g0 / Re) h
#
# using the linear gravity gradient g(h) = g0 (1 - 2 h / Re). Every term is
# linear in z once f_meas is treated as a known input, so the model is affine
# time-varying and the Kalman filter and RTS smoother are exact (not extended).
# The 2 g0 / Re term is the classical unstable INS vertical channel.

import numpy as np
from scipy.linalg import expm, cho_factor, cho_solve

G0 = 9.80665          # m/s^2
RE = 6.371e6          # m, mean Earth radius
NX = 4


def continuous_model(f, gamma=2.0 * G0 / RE):
    """A, affine term c for one interval with constant measured specific force f."""
    A = np.zeros((NX, NX))
    A[0, 1] = 1.0
    A[1, 0] = gamma
    A[1, 2] = -1.0
    A[1, 3] = -f
    c = np.array([0.0, f - G0, 0.0, 0.0])
    return A, c


def discretize(A, c, Qc, dt):
    """Exact zero-order-hold discretization.

    Van Loan: expm of [[-A, Qc], [0, A^T]] dt gives Phi and Qd. The affine term
    comes from expm of [[A, c], [0, 0]] dt, whose last column is int e^{A t} c.
    """
    n = A.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = -A
    M[:n, n:] = Qc
    M[n:, n:] = A.T
    E = expm(M * dt)
    Phi = E[n:, n:].T
    Qd = Phi @ E[:n, n:]
    Qd = 0.5 * (Qd + Qd.T)
    N = np.zeros((n + 1, n + 1))
    N[:n, :n] = A
    N[:n, n] = c
    d = expm(N * dt)[:n, n]
    return Phi, d, Qd


class Model:
    """Discrete model for a measured specific-force profile f[k], k = 0..K-1.

    Interval k runs from t_k to t_{k+1} with f[k] held constant. Identical f
    values share one discretization, which keeps long coast and pad segments
    cheap.
    """

    def __init__(self, f, dt, q_acc, q_bias, q_scale=0.0, gamma=2.0 * G0 / RE):
        self.dt = dt
        self.f = np.asarray(f, float)
        self.K = len(self.f)
        Qc = np.diag([0.0, q_acc, q_bias, q_scale])
        cache = {}
        self.Phi = np.empty((self.K, NX, NX))
        self.d = np.empty((self.K, NX))
        self.Q = np.empty((self.K, NX, NX))
        for k, fk in enumerate(self.f):
            key = float(fk)
            if key not in cache:
                cache[key] = discretize(*continuous_model(fk, gamma), Qc, dt)
            self.Phi[k], self.d[k], self.Q[k] = cache[key]

    def simulate(self, z0, rng):
        """Truth states z[0..K] drawn from the same discrete model."""
        # Q_k is singular (no noise drives s), so factor it by eigh, not Cholesky.
        roots = {}
        z = np.empty((self.K + 1, NX))
        z[0] = z0
        for k in range(self.K):
            key = float(self.f[k])
            if key not in roots:
                lam, U = np.linalg.eigh(self.Q[k])
                roots[key] = U * np.sqrt(np.clip(lam, 0.0, None))
            w = roots[key] @ rng.standard_normal(NX)
            z[k + 1] = self.Phi[k] @ z[k] + self.d[k] + w
        return z


def kalman_filter(model, x0, P0, H, R, meas):
    """Forward filter.

    meas[k] is the measurement vector at t_k or None. Returns predicted and
    updated means and covariances for k = 0..K (predicted at k = 0 is the prior).
    Joseph-form update keeps P symmetric positive definite with precise GPS.
    """
    K = model.K
    xp = np.empty((K + 1, NX)); Pp = np.empty((K + 1, NX, NX))
    xf = np.empty((K + 1, NX)); Pf = np.empty((K + 1, NX, NX))
    x, P = np.array(x0, float), np.array(P0, float)
    I = np.eye(NX)
    for k in range(K + 1):
        xp[k], Pp[k] = x, P
        y = meas[k]
        if y is not None:
            S = H @ P @ H.T + R
            Kg = np.linalg.solve(S, H @ P).T
            x = x + Kg @ (y - H @ x)
            IKH = I - Kg @ H
            P = IKH @ P @ IKH.T + Kg @ R @ Kg.T
        xf[k], Pf[k] = x, P
        if k < K:
            x = model.Phi[k] @ x + model.d[k]
            P = model.Phi[k] @ P @ model.Phi[k].T + model.Q[k]
            P = 0.5 * (P + P.T)
    return xp, Pp, xf, Pf


def rts_smoother(model, xp, Pp, xf, Pf):
    """Rauch-Tung-Striebel backward pass.

    C_k = Pf_k Phi_k^T Pp_{k+1}^{-1}
    xs_k = xf_k + C_k (xs_{k+1} - xp_{k+1})
    Ps_k = Pf_k + C_k (Ps_{k+1} - Pp_{k+1}) C_k^T
    Pp_{k+1} can be singular in the scale-factor direction only if s was never
    uncertain; P0 always gives it a prior so a Cholesky solve is safe.
    """
    K = model.K
    xs = xf.copy(); Ps = Pf.copy()
    for k in range(K - 1, -1, -1):
        cf = cho_factor(Pp[k + 1])
        C = cho_solve(cf, model.Phi[k] @ Pf[k]).T
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        Ps[k] = 0.5 * (Ps[k] + Ps[k].T)
    return xs, Ps


def batch_solve(model, x0, P0, H, R, meas, want_cov=False):
    """Fixed-interval MAP estimate by stacked, whitened least squares.

    Unknowns are all states z_0..z_K. Residual blocks: prior on z_0, one
    dynamics residual z_{k+1} - Phi_k z_k - d_k per step whitened by Q_k, and
    every measurement. This is the same Gaussian problem the RTS smoother
    solves, so the two must agree to round-off. Solved by QR rather than
    normal equations because Q_k is nearly singular in the scale-factor
    direction. Dense, so only for checks on short records.
    """
    K = model.K
    n = NX * (K + 1)
    rows, rhs = [], []

    def whiten(C):
        # W with W^T W = C^{-1}
        return np.linalg.inv(np.linalg.cholesky(C))

    def block(entries, Wt, r0):
        J = np.zeros((Wt.shape[0], n))
        for i, Ji in entries:
            J[:, NX * i:NX * i + NX] = Wt @ Ji
        rows.append(J)
        rhs.append(Wt @ r0)

    I = np.eye(NX)
    block([(0, I)], whiten(P0), np.asarray(x0, float))
    for k in range(K):
        # Q_k must be full rank here (give s a tiny random walk for checks).
        block([(k, -model.Phi[k]), (k + 1, I)], whiten(model.Q[k]), model.d[k])
    WR = whiten(R)
    for k in range(K + 1):
        if meas[k] is not None:
            block([(k, H)], WR, meas[k])
    J = np.vstack(rows)
    y = np.concatenate(rhs)
    Qf, Rf = np.linalg.qr(J)
    z = np.linalg.solve(Rf, Qf.T @ y).reshape(K + 1, NX)
    if not want_cov:
        return z, None
    Ri = np.linalg.solve(Rf, np.eye(n))
    blocks = np.array([Ri[NX * k:NX * k + NX] @ Ri[NX * k:NX * k + NX].T for k in range(K + 1)])
    return z, blocks


def flight_profile(dt, t_pad, t_burn=12.0, f_burn=100.0, t_after_apogee=40.0):
    """Measured specific force for pad dwell, boost and ballistic coast.

    Pad: f = g0 (the pad pushes up). Boost: f_burn. Coast: 0, drag ignored
    above the sensible atmosphere (it would simply appear in f_meas). The
    record ends t_after_apogee past apogee, before chute deployment.
    Returns times t[0..K] and f[0..K-1]; mission time is t - t_pad.
    """
    v_bo = (f_burn - G0) * t_burn
    t_apo = t_burn + v_bo / G0
    T = t_pad + t_apo + t_after_apogee
    K = int(round(T / dt))
    t = np.arange(K + 1) * dt
    tm = t[:-1] + 0.5 * dt - t_pad           # mission time at interval midpoint
    f = np.where(tm < 0, G0, np.where(tm < t_burn, f_burn, 0.0))
    return t, f
