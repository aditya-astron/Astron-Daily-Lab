# Astron Built this AP
# Project 078 | Kalman filtering and sensor fusion | Gyro noise identification by Allan variance
# Author: Aditya (aditya-astron)
# Date: 2026-12-04 IST
"""Checks for allan.py. Run: python -m pytest -q"""
import numpy as np
from scipy.optimize import minimize_scalar

import allan as A

D, H = A.DEG, A.HOUR
T0 = 0.1
TRUTH = (0.001 * D / np.sqrt(H), 0.010 * D / H, 300.0, 0.003 * D / H / np.sqrt(H))


def test_unit_conversions():
    # 1 deg/sqrt(h) = (pi/180)/60 rad/sqrt(s)
    assert np.isclose(A.arw_to_deg_rthr(D / 60.0), 1.0)
    assert np.isclose(A.rate_to_deg_hr(D / 3600.0), 1.0)
    assert np.isclose(A.rrw_to_deg_hr_rthr(D / 3600.0 / 60.0), 1.0)


def test_overlapping_avar_matches_direct_loop():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(97)
    for m in (1, 3, 10, 30):
        sums = [y[k:k + m].sum() for k in range(len(y) - m + 1)]
        diffs = [(sums[k + m] - sums[k]) / m for k in range(len(y) - 2 * m + 1)]
        ref = 0.5 * np.mean(np.square(diffs))
        assert np.isclose(A.avar_overlapping(y, 1.0, [m])[0], ref, rtol=1e-12)


def test_rrw_hand_case():
    # m = 2: increment weights 1/2, 1, 1/2 -> sum of squares 1.5 = (2*4+1)/(3*2)
    q = 1.0
    assert np.isclose(A.avar_rrw(1.0, 1.0, 2), q * 1.5 / 2.0)
    m = np.array([1, 5, 50])
    tau = m * T0
    K = TRUTH[3]
    assert np.allclose(A.avar_rrw(K, T0, m), K * K * tau / 3 + K * K * T0**2 / (6 * tau), rtol=1e-13)


def test_gm_closed_form_vs_direct_sum():
    s, Tc = TRUTH[1], TRUTH[2]
    phi = np.exp(-T0 / Tc)
    for m in (1, 2, 7, 255, 256, 300, 4000, 50000):
        direct = A.avar_stationary(lambda k: s * s * phi ** k, m)
        assert np.isclose(float(A.avar_gm(s, Tc, T0, m)), direct, rtol=1e-11), m


def test_gm_continuous_limit_and_peak():
    s, Tc = 1.0, 300.0
    tau = np.array([300.0, 1000.0, 5000.0])
    for t0 in (0.1, 0.01):
        m = np.round(tau / t0)
        rel = A.avar_gm(s, Tc, t0, m) / A.avar_gm_continuous(s, Tc, tau) - 1
        assert np.all(np.abs(rel) < 2e-7 * (t0 / 0.1))
    r = minimize_scalar(lambda a: -A.avar_gm_continuous(1.0, 1.0, a), bounds=(0.5, 5), method="bounded")
    # textbook: peak ADEV ~0.618 sigma at tau ~1.89 Tc
    assert abs(r.x - 1.89) < 0.01
    assert abs(np.sqrt(-r.fun) - 0.618) < 0.001


def test_estimator_mean_is_model_exactly():
    p = (TRUTH[0], TRUTH[1], 3.0, TRUTH[3])
    C = A.rate_covariance(300, T0, *p)
    for m in (1, 3, 17, 60):
        mean, _, _ = A.estimator_moments(C, T0, m)
        assert np.isclose(mean, float(A.avar_model(p, T0, m)), rtol=1e-12)


def test_riley_edf_against_exact():
    n = 400
    Cw = A.rate_covariance(n, T0, TRUTH[0], 1e-30, 300.0, 0.0)
    Cr = A.rate_covariance(n, T0, 1e-30, 1e-30, 300.0, TRUTH[3])
    for m in (1, 4, 16, 64):
        assert abs(A.estimator_moments(Cw, T0, m)[2] / A.edf_white_fm(n + 1, m) - 1) < 0.05
        assert abs(A.estimator_moments(Cr, T0, m)[2] / A.edf_rw_fm(n + 1, m) - 1) < 0.10


def test_estimator_variance_monte_carlo():
    rng = np.random.default_rng(7)
    n, trials = 300, 8000
    p = (TRUTH[0], TRUTH[1], 3.0, 0.0)
    C = A.rate_covariance(n, T0, *p)
    L = np.linalg.cholesky(C)
    y = (L @ rng.standard_normal((n, trials))).T
    ms = [2, 20]
    est = A.avar_overlapping(y, T0, ms)
    for j, m in enumerate(ms):
        mean, var, edf = A.estimator_moments(C, T0, m)
        assert abs(est[:, j].mean() / mean - 1) < 5 * np.sqrt(var / trials) / mean
        # variance of a sample variance of a chi-square-like statistic: ~sqrt(2/trials) * (1 + 6/edf)
        assert abs(est[:, j].var() / var - 1) < 5 * np.sqrt(2.0 / trials) * (1 + 6.0 / edf)


def test_simulator_reproduces_exact_avar():
    rng = np.random.default_rng(3)
    n = 20000
    y = A.simulate(n, T0, *TRUTH, rng, shape=(40,))
    m = np.array([1, 30, 1000])
    est = A.avar_overlapping(y, T0, m).mean(axis=0)
    model = A.avar_model(TRUTH, T0, m)
    edf = A.edf_white_fm(n + 1, m) * 40
    assert np.all(np.abs(est / model - 1) < 5 * np.sqrt(2 / edf) + 0.05)


def test_outage_variance_limits_and_monte_carlo():
    N, s, Tc, K = TRUTH
    for T in (60.0, 1800.0):
        w, g, r = A.outage_angle_var(TRUTH, T0, int(T / T0))
        assert np.isclose(w, N * N * T, rtol=1e-12)
        assert np.isclose(r, K * K * T**3 / 3, rtol=2 * T0 / T)
        assert np.isclose(g, A.outage_gm_continuous(s, Tc, T), rtol=1e-3)
    rng = np.random.default_rng(5)
    Kn, trials = 3000, 3000
    w, x, rr = A.simulate(Kn + 1, T0, *TRUTH, rng, shape=(trials,), components=True)
    e = w[:, 1:] + (x[:, 1:] - x[:, :1]) + (rr[:, 1:] - rr[:, :1])
    th = e.sum(axis=1) * T0
    exact = sum(A.outage_angle_var(TRUTH, T0, Kn))
    assert abs(th.var() / exact - 1) < 4 * np.sqrt(2.0 / trials)


def test_fit_recovers_truth_on_long_record():
    rng = np.random.default_rng(11)
    n = int(48 * H / T0)
    y = A.simulate(n, T0, *TRUTH, rng)
    m = A.tau_grid(n)
    av = A.avar_overlapping(y, T0, m)
    p = A.fit_model(av, T0, m, n, (2 * TRUTH[0], 0.5 * TRUTH[1], 100.0, 2 * TRUTH[3]))
    assert abs(p[0] / TRUTH[0] - 1) < 0.01
    assert abs(p[1] / TRUTH[1] - 1) < 0.10
    assert abs(p[2] / TRUTH[2] - 1) < 0.30
    assert abs(p[3] / TRUTH[3] - 1) < 0.90
