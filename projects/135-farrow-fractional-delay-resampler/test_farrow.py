# Astron Built this AP
# Project 135 | Signal processing | Farrow fractional-delay resampler: Lagrange vs least-squares design
# Author: Aditya (aditya-astron)
# Date: 2026-12-29 IST
#
# Run: python3 -m pytest -q test_farrow.py

import math

import numpy as np
import pytest

import farrow as fr

PI = np.pi


@pytest.mark.parametrize("n", [2, 4, 6, 8, 12])
def test_lagrange_farrow_matches_product_form(n):
    C = fr.lagrange_farrow(n)
    for mu in np.linspace(0, 1, 37):
        assert np.allclose(fr.taps(C, mu), fr.lagrange_taps_direct(n, mu), atol=1e-13, rtol=0)


@pytest.mark.parametrize("n", [2, 4, 6])
def test_lagrange_reproduces_polynomials_and_samples(n):
    L = 64
    k = np.arange(L, dtype=float)
    rng = np.random.default_rng(n)
    c = rng.standard_normal(n)                     # degree n-1
    C = fr.lagrange_farrow(n)
    # Interior points only, so the periodic wrap never touches the taps.
    t = 10.0 + 30.0 * rng.random(200)
    y = fr.resample(np.polyval(c, k), t, C)
    assert np.allclose(y, np.polyval(c, t), rtol=1e-10, atol=1e-9)
    # mu = 0 returns the sample itself.
    x = rng.standard_normal(L) + 1j * rng.standard_normal(L)
    assert np.allclose(fr.resample(x, np.arange(L, dtype=float), C), x, atol=1e-14)


def test_linear_interp_hand_formula():
    # E ~ -mu (1 - mu) w^2 / 2, int mu^2 (1-mu)^2 = 1/30, band average of w^4 is wp^4/5.
    wp = 0.02 * PI
    J = fr.error_power(fr.lagrange_farrow(2), wp)
    assert J == pytest.approx(wp ** 4 / 600, rel=1e-3)


@pytest.mark.parametrize("n", [4, 6])
def test_lagrange_asymptotic_error(n):
    wp = 0.02 * PI
    x = fr.tap_offsets(n)
    mu, wm = fr._gl(64, 0.0, 1.0)
    P2 = wm @ np.prod(mu[:, None] - x[None, :], axis=1) ** 2
    J_asym = wp ** (2 * n) / ((2 * n + 1) * math.factorial(n) ** 2) * P2
    assert fr.error_power(fr.lagrange_farrow(n), wp) == pytest.approx(J_asym, rel=2e-3)


def test_quadrature_converged():
    wp = 0.5 * PI
    C = fr.ls_farrow(8, 4, wp)
    J1 = fr.error_power(C, wp)
    J2 = fr.error_power(C, wp, n_w=192, n_mu=96)
    assert abs(J1 - J2) / J2 < 1e-9


@pytest.mark.parametrize("wp", [0.25 * PI, 0.5 * PI, 0.675 * PI])
@pytest.mark.parametrize("n", [4, 6, 8])
def test_ls_beats_lagrange_in_same_structure(wp, n):
    J_lag = fr.error_power(fr.lagrange_farrow(n), wp)
    J_ls = fr.error_power(fr.ls_farrow(n, n - 1, wp), wp)
    assert J_ls <= J_lag * (1 + 1e-9)


def test_ls_is_stationary():
    # Any coefficient perturbation raises J (quadratic objective at its minimum).
    wp = 0.5 * PI
    C = fr.ls_farrow(6, 3, wp)
    J0 = fr.error_power(C, wp)
    rng = np.random.default_rng(1)
    for _ in range(20):
        dC = 1e-4 * rng.standard_normal(C.shape)
        Jp, Jm = fr.error_power(C + dC, wp), fr.error_power(C - dC, wp)
        assert Jp > J0 and Jm > J0
        # Symmetric second difference equals the quadratic form; first-order term vanishes.
        assert abs(Jp - Jm) < 1e-6 * (Jp + Jm - 2 * J0)


def test_ls_design_is_time_symmetric():
    # Problem is invariant under mu -> 1 - mu with taps reversed, so the unique
    # LS optimum satisfies h_k(mu) = h_{N-1-k}(1 - mu).
    wp = 0.5 * PI
    C = fr.ls_farrow(8, 4, wp)
    for mu in np.linspace(0, 1, 11):
        assert np.allclose(fr.taps(C, mu), fr.taps(C, 1 - mu)[::-1], atol=1e-9)


def test_exact_bandlimited_reference():
    rng = np.random.default_rng(3)
    sig = fr.PeriodicBandlimited(1024, 0.4 * PI, rng)
    x = sig.samples()
    X = np.fft.fft(x)
    assert np.abs(sig.w).max() < 0.4 * PI
    out_of_band = np.ones(1024, bool)
    out_of_band[sig.k % 1024] = False
    assert np.abs(X[out_of_band]).max() < 1e-10
    assert sig(np.array([1024.0 + 5.0]))[0] == pytest.approx(x[5], abs=1e-11)


def test_single_tone_error_is_exact():
    # A tone at fixed mu must give |E(w, mu)|^2 sample for sample.
    L, kk = 512, 120
    w = 2 * PI * kk / L
    x = np.exp(1j * w * np.arange(L))
    C = fr.ls_farrow(6, 3, 0.5 * PI)
    for mu in (0.0, 0.17, 0.5, 0.93):
        t = np.arange(L, dtype=float) + mu
        err = fr.resample(x, t, C) - np.exp(1j * w * t)
        E = fr.response(C, [w], [mu])[0, 0] - np.exp(1j * w * mu)
        assert np.allclose(np.abs(err) ** 2, abs(E) ** 2, rtol=1e-9, atol=1e-30)


@pytest.mark.parametrize("design", [(2, None), (4, None), (6, 3), (8, 4)])
def test_resampling_matches_prediction(design):
    rng = np.random.default_rng(7)
    wp = 1.35 * PI / 4
    sig = fr.PeriodicBandlimited(4096, wp, rng)
    n, m = design
    C = fr.lagrange_farrow(n) if m is None else fr.ls_farrow(n, m, wp)
    ratio = 10.0e6 / (4 * 2.3456e6)
    t = 0.3 + ratio * np.arange(int(3 * 4096 / ratio))
    ref = sig(t)
    y = fr.resample(sig.samples(), t, C)
    meas = np.sum(np.abs(y - ref) ** 2) / np.sum(np.abs(ref) ** 2)
    assert 10 * np.log10(meas / sig.predicted_error(C)) == pytest.approx(0.0, abs=0.15)


@pytest.mark.parametrize("m", [3, 4])
def test_mu_order_bound(m):
    # The mu-averaged order limit bounds J for every N; LS designs converge to it
    # pointwise as N grows, and it peaks at the sample instants mu = 0, 1.
    wp = 1.35 * PI / 4
    mus = np.linspace(0, 1, 9)
    bound = fr.mu_order_bound(m, wp, mus)
    assert bound[0] > bound[4] and bound[-1] == pytest.approx(bound[0], rel=1e-9)
    mq, wq = fr._gl(48, 0.0, 1.0)
    J_bound = float(fr.mu_order_bound(m, wp, mq) @ wq)
    for n in (6, 8, 12):
        assert fr.error_power(fr.ls_farrow(n, m, wp), wp) >= J_bound * (1 - 1e-9)
    e16 = fr.error_vs_mu(fr.ls_farrow(16, m, wp), wp, mus)
    assert np.allclose(e16, bound, rtol=1e-6)
