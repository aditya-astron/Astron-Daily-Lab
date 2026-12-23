# Astron Built this AP
# Project 124 | Kalman filtering and sensor fusion | Schmidt consider filter for station-location errors in Doppler navigation
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""Run: python3 -m pytest -q test_consider.py"""
import math

import numpy as np
import pytest

from consider import (NC, NX, OMEGA, Scenario, batch_augmented, batch_consider,
                      gm_Q_closed_form, gm_transition, hm_doppler, hm_fit,
                      monte_carlo, run_filter, true_covariance)


def psd(M, tol):
    return np.min(np.linalg.eigvalsh(0.5 * (M + M.T))) > -tol


def test_van_loan_matches_integrated_ou():
    for dt in (60.0, 600.0, 57600.0, 5e5):
        Phi, Q = gm_transition(dt, 1e-9, 2 * 86400.0)
        Qc = gm_Q_closed_form(dt, 1e-9, 2 * 86400.0)
        assert np.allclose(Q[:2, :2], Qc, rtol=1e-9, atol=0)
        Pinv, _ = gm_transition(-dt, 1e-9, 2 * 86400.0)
        assert np.allclose(Pinv @ Phi, np.eye(NX), atol=1e-9)
    # stationary variance is preserved
    Phi, Q = gm_transition(3600.0, 1e-9, 86400.0)
    P = np.diag([0.0, 1e-18, 0, 0])
    P = Phi @ P @ Phi.T + Q
    assert P[1, 1] == pytest.approx(1e-18, rel=1e-12)


def test_partials_against_finite_differences():
    sc = Scenario()
    t = 40000.0
    H, Hc = sc.partials(t)
    base = dict(rdot=0.0, alpha=sc.alpha, dec=sc.dec, r_s=sc.r_s, lam=sc.lam)

    def f(**kw):
        d = dict(base, **kw)
        return hm_doppler(t, d["rdot"], d["alpha"], d["dec"], d["r_s"], d["lam"])

    def fd(name, h):
        return (f(**{name: base[name] + h}) - f(**{name: base[name] - h})) / (2 * h)

    assert H[0] == 1.0
    assert H[2] == pytest.approx(fd("alpha", 1e-7), rel=1e-7)
    assert H[3] == pytest.approx(fd("dec", 1e-7), rel=1e-7)
    assert Hc[0] == pytest.approx(fd("r_s", 1.0), rel=1e-7)
    assert Hc[1] == pytest.approx(fd("lam", 1e-7), rel=1e-7)
    # troposphere: rate of zenith / sin(el)
    dt = 1.0
    m = lambda tt: 1.0 / sc.sin_el(tt)
    assert Hc[2] == pytest.approx((m(t + dt) - m(t - dt)) / (2 * dt), rel=1e-7)


def test_hamilton_melbourne_full_rotation_information():
    """N equally spaced samples over a day, no mask: diagonal information.

    sigma_alpha = sigma sqrt(2/N) / (w r_s cos dec), sigma_dec = sigma sqrt(2/N) / (w r_s sin dec)
    """
    sc = Scenario(dec=math.radians(25.0))
    N = 144
    t = np.arange(N) * (2 * math.pi / OMEGA / N)
    A = np.array([sc.partials(tt)[0][[0, 2, 3]] for tt in t])
    P = np.linalg.inv(A.T @ A / sc.sigma_dop ** 2)
    s = sc.sigma_dop * math.sqrt(2.0 / N)
    assert math.sqrt(P[0, 0]) == pytest.approx(sc.sigma_dop / math.sqrt(N), rel=1e-12)
    assert math.sqrt(P[1, 1]) == pytest.approx(s / (OMEGA * sc.r_s * math.cos(sc.dec)), rel=1e-12)
    assert math.sqrt(P[2, 2]) == pytest.approx(s / (OMEGA * sc.r_s * math.sin(sc.dec)), rel=1e-12)
    assert abs(P[1, 2]) < 1e-12 * math.sqrt(P[1, 1] * P[2, 2])


@pytest.mark.parametrize("dec_deg", [3.0, 20.0, 55.0])
def test_consider_floor_is_exact_for_any_pass(dec_deg):
    """Spin radius and longitude lie in the span of dec and alpha: with no prior the
    consider errors are cot(dec) d r_s / r_s and d lam, whatever the sampling."""
    sc = Scenario(dec=math.radians(dec_deg), days=1.3, consider_on=(True, True, False))
    t = sc.sample_times()
    A, C = [], []
    for tt in t:
        H, Hc = sc.partials(tt)
        A.append(H[[0, 2, 3]])
        C.append(Hc)
    A, C = np.array(A), np.array(C)
    P = np.linalg.inv(A.T @ A)
    S = P @ A.T @ C
    assert S[2, 0] == pytest.approx(-1.0 / (sc.r_s * math.tan(sc.dec)), rel=1e-9)
    assert S[1, 1] == pytest.approx(-1.0, rel=1e-9)
    assert abs(S[2, 1]) < 1e-12 and abs(S[1, 0]) < 1e-9 / sc.r_s
    Pc = S @ sc.Pcc() @ S.T
    assert math.sqrt(Pc[2, 2]) == pytest.approx(sc.sigma_rs / (sc.r_s * math.tan(sc.dec)), rel=1e-9)


def test_nonlinear_fit_reproduces_exact_station_error_mapping():
    sc = Scenario(dec=math.radians(12.0))
    t = sc.sample_times()
    t = t[t < 86400.0]                                   # one pass
    d_rs, d_lam = 10.0, 2e-6
    y = hm_doppler(t, 3.0, sc.alpha, sc.dec, sc.r_s + d_rs, sc.lam + d_lam)
    p = hm_fit(t, y, sc.r_s, sc.lam, [2.9, sc.alpha + 1e-5, sc.dec + 1e-3])
    dec_exact = math.acos((sc.r_s + d_rs) * math.cos(sc.dec) / sc.r_s)
    assert p[0] == pytest.approx(3.0, abs=1e-12)
    assert p[1] == pytest.approx(sc.alpha - d_lam, abs=1e-13)
    assert p[2] == pytest.approx(dec_exact, abs=1e-13)
    # expansion in eps = d_rs / r_s: dec - eps cot(dec) - eps^2 cot^3(dec) / 2
    eps, cot = d_rs / sc.r_s, 1.0 / math.tan(sc.dec)
    lin = sc.dec - eps * cot
    assert abs(p[2] - lin) > 1e-10
    assert p[2] == pytest.approx(lin - 0.5 * eps ** 2 * cot ** 3, abs=5e-14)   # third order: ~1.5e-14


def _batch_scenario(**kw):
    # no process noise, but a prior on a so P0 is regular
    return Scenario(sigma_a=0.0, sigma_a0=1e-9, days=3.0, **kw)


def test_sequential_naive_equals_batch_consider():
    sc = _batch_scenario()
    gains, P = run_filter(sc, "naive")
    Pb, S, Pcons = batch_consider(sc)
    Ptrue = true_covariance(sc, gains)
    d = np.sqrt(np.diag(Pb))
    assert np.allclose(P / np.outer(d, d), Pb / np.outer(d, d), atol=1e-9)
    dc = np.sqrt(np.diag(Pcons))
    assert np.allclose(Ptrue[:NX, :NX] / np.outer(dc, dc), Pcons / np.outer(dc, dc), atol=1e-9)
    # sensitivity: E[e c^T] = S Pcc  (sign: e = x_hat - x and y carries + Hc c)
    assert np.allclose(Ptrue[:NX, NX:], S @ sc.Pcc(), rtol=1e-7, atol=1e-30)


def test_augmented_equals_gls_with_folded_noise():
    sc = _batch_scenario()
    _, P = run_filter(sc, "augmented")
    Pg = batch_augmented(sc)
    d = np.sqrt(np.diag(Pg))
    assert np.allclose(P[:NX, :NX] / np.outer(d, d), Pg / np.outer(d, d), atol=1e-8)


def test_schmidt_reports_its_true_covariance():
    sc = Scenario()
    rec_s, rec_t = [], []
    gains, P = run_filter(sc, "schmidt", record=rec_s)
    true_covariance(sc, gains, record=rec_t)
    # the filter's cross block is E[e_x (c_hat - c)^T] = -E[e_x c^T]
    D = np.diag([1.0] * NX + [-1.0] * NC)
    for (t1, A), (t2, B) in zip(rec_s, rec_t):
        A = D @ A @ D
        d = np.sqrt(np.diag(B))
        assert np.allclose(A / np.outer(d, d), B / np.outer(d, d), atol=1e-9)
    assert np.allclose(P[NX:, NX:], sc.Pcc())


def test_schmidt_gain_is_stepwise_optimal():
    """Perturbing any Schmidt gain at the last update can only add a PSD term."""
    sc = Scenario(days=2.0)
    gains, _ = run_filter(sc, "schmidt")
    P0 = true_covariance(sc, gains)[:NX, :NX]
    rng = np.random.default_rng(0)
    scale = np.abs(gains[-1][1])
    for _ in range(20):
        g = list(gains)
        t, K, dt = g[-1]
        g[-1] = (t, K + 1e-2 * scale * rng.standard_normal(NX), dt)
        P1 = true_covariance(sc, g)[:NX, :NX]
        d = np.sqrt(np.diag(P0))
        assert psd((P1 - P0) / np.outer(d, d), 1e-10)


def test_augmented_dominates_both():
    sc = Scenario()
    P = {}
    for k in ("naive", "schmidt"):
        P[k] = true_covariance(sc, run_filter(sc, k)[0])[:NX, :NX]
    Pa = run_filter(sc, "augmented")[1][:NX, :NX]
    d = np.sqrt(np.diag(Pa))
    for k in P:
        assert psd((P[k] - Pa) / np.outer(d, d), 1e-9)


def test_monte_carlo_matches_true_covariances():
    sc = Scenario(days=3.0)
    runs = 6000
    E = monte_carlo(sc, runs, seed=11)
    for k, e in E.items():
        g, P = run_filter(sc, k)
        Pt = P[:NX, :NX] if k == "augmented" else true_covariance(sc, g)[:NX, :NX]
        ratio = np.mean(e ** 2, axis=0) / np.diag(Pt)
        # variance ratio of 6000 Gaussian samples: sd sqrt(2/6000) = 1.8 %
        assert np.all(np.abs(ratio - 1.0) < 0.075), (k, ratio)
    # the naive filter's own covariance is badly optimistic in declination
    _, Pn = run_filter(sc, "naive")
    assert np.mean(E["naive"][:, 3] ** 2) / Pn[3, 3] > 20.0
