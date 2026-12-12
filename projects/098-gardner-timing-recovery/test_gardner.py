# Astron Built this AP
# Project 098 | Signal Processing | Gardner symbol timing recovery for a QPSK telemetry demodulator
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""Checks of the closed forms against independent computations and of the
simulated loop against the closed forms. Run: python -m pytest -q"""
import math

import numpy as np
import pytest

import gardner as g

ZETA = 1 / math.sqrt(2)


def kd_qpsk(a):
    return 4 * math.pi * g.scurve_amp_closed(a)


@pytest.mark.parametrize("a", [0.2, 0.35, 0.5])
def test_rrc_squared_is_rc_and_nyquist(a):
    sps = 16
    t = np.arange(-40 * sps, 40 * sps + 1) / sps
    h = g.rrc_pulse(t, a)
    rc = np.convolve(h, h) / sps
    rc /= rc[len(rc) // 2]
    mid = len(rc) // 2
    for k in range(-5, 6):
        assert rc[mid + k * sps] == pytest.approx(g.rc_pulse(k, a), abs=2e-4)
    assert np.allclose(g.rc_pulse(np.arange(1, 30), a), 0, atol=1e-15)


@pytest.mark.parametrize("a", [0.2, 0.35, 0.5, 1.0])
def test_scurve_closed_quad_and_sum(a):
    amp = g.scurve_amp_closed(a)
    assert g.scurve_amp_quad(a) == pytest.approx(amp, rel=1e-12)
    e = np.linspace(-0.5, 0.5, 21)
    assert np.max(np.abs(g.scurve_sum(e, a) + amp * np.sin(2 * np.pi * e))) < 1e-13


@pytest.mark.parametrize("a", [0.2, 0.35, 0.5, 1.0])
def test_mcrb_xi(a):
    assert g.mcrb_xi_quad(a) == pytest.approx(g.mcrb_xi_closed(a), rel=1e-12)


@pytest.mark.parametrize("a", [0.2, 0.35, 0.5])
def test_self_noise_two_ways_and_dc_null(a):
    R1 = g.self_noise_acf(a, 10)
    R2 = g.TedForms(a, 80).s_acf(10)
    assert np.allclose(R1, R2, atol=1e-12)
    assert R1[0] == pytest.approx(g.ted_var_lock_closed(a, 0.0, J=60), rel=1e-6)
    R = g.self_noise_acf(a, 80)
    assert abs(R[0] + 2 * R[1:].sum()) < 1e-8 * R[0]
    assert g.self_noise_acf(1.0, 5) == pytest.approx(np.zeros(6), abs=1e-14)


@pytest.mark.parametrize("a", [0.2, 0.5])
def test_sensitivity_matches_scurve_slope(a):
    assert g.TedForms(a).gain() == pytest.approx(-2 * math.pi * g.scurve_amp_closed(a), rel=1e-8)


@pytest.mark.parametrize("esn0", [None, 10.0, 3.0])
def test_open_loop_ted_variance(esn0):
    a, sps = 0.35, 4
    rng = np.random.default_rng(2)
    y, _, tn = g.make_signal(300060, a, sps, esn0, rng, tau0=0.0)
    e = g.ted_open_loop(y, sps, tn[20:300020] * sps)
    s2 = 0.0 if esn0 is None else 10 ** (-esn0 / 10)
    rho1 = g.noise_rho(a, sps, 1.0)
    ref = 2 * g.ted_var_lock_closed(a, s2, rho1=rho1)
    assert abs(e.mean()) < 0.01 * math.sqrt(ref)
    assert e.var() == pytest.approx(ref, rel=0.015)


def test_alpha1_noise_psd_closed_form():
    """alpha = 1, exact strobes: per-rail DC PSD of the TED is 1.5 sigma^2."""
    a, sps, es = 1.0, 4, 30.0
    rng = np.random.default_rng(4)
    y, _, tn = g.make_signal(600060, a, sps, es, rng, tau0=0.0)
    e = g.ted_open_loop(y, sps, tn[20:600020] * sps)
    B = 200                                   # batch means; correlation length is 2 symbols
    m = e[: len(e) // B * B].reshape(-1, B).mean(axis=1)
    S0 = B * m.var() / 2 / 10 ** (-es / 10)
    assert S0 == pytest.approx(1.5, rel=0.05)


@pytest.mark.parametrize("blt", [0.02, 0.005])
def test_loop_noise_bandwidth(blt):
    kd = kd_qpsk(0.35)
    k1, k2 = g.loop_gains(blt, ZETA, kd)
    assert g.loop_blt(k1, k2, kd) == pytest.approx(blt, rel=0.025)


def _closed(a, esn0, blt, nsym, ppm=0.0, sps=4, seed=7):
    rng = np.random.default_rng(seed)
    y, _, tn = g.make_signal(nsym + 400, a, sps, esn0, rng, tau0=0.37, ppm=ppm)
    kd = kd_qpsk(a)
    k1, k2 = g.loop_gains(blt, ZETA, kd)
    tk = g.run_loop(y, sps, (20 + 0.37 + 0.15) * sps, k1, k2, nsym)
    eps = tk / sps - tn[20:20 + len(tk)]
    return eps[int(30 / blt):], k1, k2, kd


def test_noise_free_loop_jitter_and_bias():
    a, blt = 0.35, 0.005
    eps, k1, k2, kd = _closed(a, None, blt, 150000, ppm=100.0)
    h = g.loop_impulse(k1, k2, kd, 40000)
    pred = math.sqrt(g.predicted_var(2 * g.self_noise_acf(a, 80), h))
    assert eps.std() == pytest.approx(pred, rel=0.06)
    assert eps.mean() == pytest.approx(g.self_noise_bias(a, h, kd), rel=0.06)


def test_noisy_loop_matches_linear_model():
    a, blt, es = 0.5, 0.01, 10.0
    rng = np.random.default_rng(11)
    y, _, tn = g.make_signal(200060, a, 4, es, rng, tau0=0.37)
    e = g.ted_open_loop(y, 4, tn[20:200020] * 4)
    e -= e.mean()
    n = len(e) - 40
    R = np.array([np.mean(e[:n] * e[l:n + l]) for l in range(41)])
    eps, k1, k2, kd = _closed(a, es, blt, 100000)
    pred = math.sqrt(g.predicted_var(R, g.loop_impulse(k1, k2, kd, 20000)))
    assert eps.std() == pytest.approx(pred, rel=0.08)
    assert eps.std() > math.sqrt(g.mcrb(blt, 10 ** (es / 10), a))


def test_cubic_beats_linear_interpolation():
    a, sps = 0.35, 4
    rng = np.random.default_rng(5)
    y, sym, _ = g.make_signal(4000, a, sps, None, rng, tau0=0.0)
    t = rng.uniform(40, 3960, 5000)
    k = (np.round(t)[:, None] + np.arange(-20, 21)[None, :]).astype(int)
    exact = np.sum(sym[k] * g.rc_pulse(t[:, None] - k, a), axis=1)
    mse = {f.__name__: np.mean(np.abs(f(y, t * sps) - exact) ** 2) for f in
           (g.interp_linear, g.interp_parabolic, g.interp_cubic)}
    assert mse["interp_cubic"] < mse["interp_parabolic"] < mse["interp_linear"]
    assert 10 * math.log10(2 * (1 - a / 4) / mse["interp_cubic"]) > 50
