# Astron Built this AP
# Project 131 | Kalman filtering and sensor fusion | Sounding-rocket trajectory reconstruction across a GPS outage
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Run: python3 -m pytest -q test_rts.py

import numpy as np
from rts import (G0, RE, NX, Model, continuous_model, discretize, kalman_filter,
                 rts_smoother, batch_solve, flight_profile)

H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


def test_discretize_double_integrator():
    # gamma = 0, f = 0: Q for white acceleration of PSD q is q[[T^3/3, T^2/2],[T^2/2, T]]
    A, c = continuous_model(0.0, gamma=0.0)
    q, T = 2.5e-5, 0.7
    Phi, d, Qd = discretize(A, c, np.diag([0, q, 0, 0]), T)
    assert np.allclose(Qd[:2, :2], q * np.array([[T**3 / 3, T**2 / 2], [T**2 / 2, T]]),
                       rtol=1e-12, atol=0)
    # constant -g0 acceleration over T
    assert np.allclose(d[:2], [-G0 * T**2 / 2, -G0 * T], rtol=1e-12)
    # bias column: h <- -T^2/2 b, v <- -T b
    assert np.allclose(Phi[:2, 2], [-T**2 / 2, -T], rtol=1e-12)


def test_vertical_channel_instability():
    # with gravity gradient the h-v block is [[cosh, sinh/w],[w sinh, cosh]], w = sqrt(2 g0/Re)
    A, c = continuous_model(0.0)
    T = 300.0
    Phi, _, _ = discretize(A, c, np.zeros((NX, NX)), T)
    w = np.sqrt(2 * G0 / RE)
    ref = np.array([[np.cosh(w * T), np.sinh(w * T) / w], [w * np.sinh(w * T), np.cosh(w * T)]])
    assert np.allclose(Phi[:2, :2], ref, rtol=1e-11)


def _small_problem(seed=1):
    t, f = flight_profile(dt=0.5, t_pad=20.0, t_burn=12.0, f_burn=100.0, t_after_apogee=-60.0)
    m = Model(f, 0.5, q_acc=2.5e-5, q_bias=9e-10, q_scale=1e-14)
    P0 = np.diag([1.0, 0.01, 0.05**2, 0.003**2])
    x0 = np.zeros(NX)
    rng = np.random.default_rng(seed)
    z = m.simulate(x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(NX), rng)
    R = np.diag([8.0**2, 0.15**2])
    tm = t - 20.0
    meas = [None] * len(t)
    for k in range(0, len(t), 2):               # 1 Hz GPS, outage 3..60 s
        if not (3.0 <= tm[k] < 60.0):
            meas[k] = H @ z[k] + np.sqrt(np.diag(R)) * rng.standard_normal(2)
    return m, x0, P0, R, meas, z


def test_rts_equals_batch():
    m, x0, P0, R, meas, _ = _small_problem()
    xp, Pp, xf, Pf = kalman_filter(m, x0, P0, H, R, meas)
    xs, Ps = rts_smoother(m, xp, Pp, xf, Pf)
    zb, Pb = batch_solve(m, x0, P0, H, R, meas, want_cov=True)
    scale = np.sqrt(np.einsum('kii->ki', Ps))
    assert np.max(np.abs(xs - zb) / scale) < 1e-6
    sig_s = np.sqrt(np.einsum('kii->ki', Ps)); sig_b = np.sqrt(np.einsum('kii->ki', Pb))
    assert np.max(np.abs(sig_s / sig_b - 1)) < 1e-6
    # last smoothed sample is the last filtered sample
    assert np.allclose(xs[-1], xf[-1]) and np.allclose(Ps[-1], Pf[-1])


def test_smoother_never_worse_than_filter():
    m, x0, P0, R, meas, _ = _small_problem()
    xp, Pp, xf, Pf = kalman_filter(m, x0, P0, H, R, meas)
    _, Ps = rts_smoother(m, xp, Pp, xf, Pf)
    for k in range(len(Ps)):
        D = Pf[k] - Ps[k]
        sc = np.sqrt(np.outer(np.diag(Pf[k]), np.diag(Pf[k])))
        assert np.linalg.eigvalsh(D / sc).min() > -1e-9


def test_integrated_brownian_bridge():
    # Position and velocity pinned at both ends of a gap of length T with white
    # acceleration q: Var h(t) = q t^3 (T-t)^3 / (3 T^3), Var v(t) =
    # q t (T-t)(T^2 - 3 T t + 3 t^2) / T^3.
    dt, T, q = 0.25, 40.0, 1e-3
    K = int(T / dt)
    m = Model(np.zeros(K), dt, q_acc=q, q_bias=0.0, gamma=0.0)
    eps = 1e-10
    P0 = np.diag([eps, eps, eps, eps])
    meas = [None] * (K + 1)
    meas[K] = np.zeros(2)
    xp, Pp, xf, Pf = kalman_filter(m, np.zeros(NX), P0, H, np.diag([eps, eps]), meas)
    _, Ps = rts_smoother(m, xp, Pp, xf, Pf)
    t = np.arange(K + 1) * dt
    vh = q * t**3 * (T - t)**3 / (3 * T**3)
    vv = q * t * (T - t) * (T**2 - 3 * T * t + 3 * t**2) / T**3
    i = slice(4, K - 3)
    assert np.allclose(Ps[i, 0, 0], vh[i], rtol=1e-5)
    assert np.allclose(Ps[i, 1, 1], vv[i], rtol=1e-5)
    assert abs(Ps[K // 2, 0, 0] / (q * T**3 / 192) - 1) < 1e-6


def test_monte_carlo_consistency():
    # Average NEES over runs should be NX for both filter and smoother.
    m, x0, P0, R, _, _ = _small_problem()
    t = np.arange(m.K + 1) * m.dt - 20.0
    rng = np.random.default_rng(7)
    runs = 300
    nf = np.zeros(m.K + 1); ns = np.zeros(m.K + 1)
    for _ in range(runs):
        z = m.simulate(x0 + np.sqrt(np.diag(P0)) * rng.standard_normal(NX), rng)
        meas = [None] * (m.K + 1)
        for k in range(0, m.K + 1, 2):
            if not (3.0 <= t[k] < 60.0):
                meas[k] = H @ z[k] + np.sqrt(np.diag(R)) * rng.standard_normal(2)
        xp, Pp, xf, Pf = kalman_filter(m, x0, P0, H, R, meas)
        xs, Ps = rts_smoother(m, xp, Pp, xf, Pf)
        ef = z - xf; es = z - xs
        nf += np.einsum('ki,kij,kj->k', ef, np.linalg.inv(Pf), ef)
        ns += np.einsum('ki,kij,kj->k', es, np.linalg.inv(Ps), es)
    nf /= runs; ns /= runs
    # 99.9 % two-sided bounds for chi2(NX * runs) / runs are about NX +- 0.54
    for k in [0, 40, 60, 100, 150, m.K]:
        assert abs(nf[k] - NX) < 0.6, (k, nf[k])
        assert abs(ns[k] - NX) < 0.6, (k, ns[k])
    # Epochs are strongly correlated within a run, so the time average is only
    # about as tight as one epoch (sigma ~ sqrt(2 NX / runs) = 0.16).
    assert abs(nf.mean() - NX) < 0.5 and abs(ns.mean() - NX) < 0.5
