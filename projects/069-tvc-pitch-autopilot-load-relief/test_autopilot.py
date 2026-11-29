# Astron Built this AP
# Project 069 | PID and control systems | Launch vehicle TVC pitch autopilot: drift-minimum vs load relief
# Author: Aditya (aditya-astron)
# Date: 2026-11-29 IST
"""Hand values, three independent margin computations, the drift-minimum
condition, the quasi-static drift pole and RK4 against the matrix exponential.
Run `pytest -q`."""
from dataclasses import replace

import numpy as np
import pytest

import autopilot as ap

V = ap.Vehicle()
SRV = ap.Servo()
NODELAY = replace(SRV, delay=0.0)
S, KD = ap.stiffness_design(V)
GDM = ap.drift_min_gains(V)
STEP10 = lambda t: 10.0 * np.ones_like(np.asarray(t, float))


def test_hand_values():
    # N_a = 35e3 * 10.2 * 3 = 1.071e6; mu_a = 1.071e6 * 8 / 5e7; mu_c = 4.5e6 * 20 / 5e7
    assert V.mu_a == pytest.approx(0.17136, rel=1e-12)
    assert V.mu_c == pytest.approx(1.8, rel=1e-12)
    assert V.a_x == pytest.approx(16.4) and V.L_a == pytest.approx(4.284) and V.a_c == pytest.approx(18.0)
    assert S == pytest.approx((1.6 ** 2 + 0.17136) / 1.8, rel=1e-12)
    assert KD == pytest.approx(2 * 0.7 * 1.6 / 1.8, rel=1e-12)
    c, r = ap.drift_ratio(V)
    assert GDM.ka == pytest.approx(c + r * GDM.kp, rel=1e-12)
    assert GDM.kp + GDM.ka == pytest.approx(S, rel=1e-12)


def test_pade_matches_delay_at_low_frequency():
    T = 0.04
    for n, tol in [(2, 1e-4), (4, 1e-9), (8, 1e-14)]:
        A, B, C, D = ap.pade(T, n)
        for w in [0.5, 2.0, 5.0]:
            H = (C @ np.linalg.solve(1j * w * np.eye(n) - A, B) + D)[0, 0]
            assert abs(H - np.exp(-1j * w * T)) < tol
            assert abs(H) == pytest.approx(1.0, abs=1e-12)     # all-pass


def test_short_term_poles_with_ideal_servo_match_design():
    fast = replace(NODELAY, wa=1e4, za=0.7)
    A, _ = ap.closed_loop(V, fast, GDM, drift=False)
    ev = np.linalg.eigvals(A)
    pair = ev[(ev.imag > 0) & (np.abs(ev) < 10)][0]
    assert abs(pair) == pytest.approx(1.6, rel=2e-3)
    assert -pair.real / abs(pair) == pytest.approx(0.7, rel=2e-3)


def test_margins_routh_eig_bode_agree_without_delay():
    kr = ap.routh_short_term(V, NODELAY, GDM)
    ke = ap.gain_margins_eig(V, NODELAY, GDM)
    mf = ap.margins_freq(V, NODELAY, GDM)
    assert kr[0] == pytest.approx(V.mu_a / (V.mu_c * S), rel=1e-12)
    for k in (ke[0], mf["k_lo"]):
        assert k == pytest.approx(kr[0], rel=1e-9)
    for k in (ke[1], mf["k_hi"]):
        assert k == pytest.approx(kr[1], rel=1e-9)


def test_delay_margins_pade_vs_exact_and_delay_margin_hits_axis():
    ke = ap.gain_margins_eig(V, replace(SRV, pade=8), GDM)
    mf = ap.margins_freq(V, SRV, GDM)
    assert ke[1] == pytest.approx(mf["k_hi"], rel=1e-6)
    # without delay the same crossover; delay only rotates the phase
    m0 = ap.margins_freq(V, NODELAY, GDM)
    assert mf["wc"] == pytest.approx(m0["wc"], rel=1e-10)
    assert mf["pm"] == pytest.approx(m0["pm"] - mf["wc"] * SRV.delay, rel=1e-10)
    s = replace(SRV, delay=SRV.delay + mf["delay_margin"], pade=10)
    ev = np.linalg.eigvals(ap.closed_loop(V, s, GDM, drift=False)[0])
    i = np.argmax(ev.real)
    assert abs(ev[i].real) < 1e-8
    assert abs(ev[i].imag) == pytest.approx(mf["wc"], rel=1e-6)


def test_drift_minimum_puts_drift_pole_at_origin():
    for s in (NODELAY, replace(SRV, pade=8)):
        ev = np.linalg.eigvals(ap.closed_loop(V, s, GDM, drift=True)[0])
        assert np.min(np.abs(ev)) < 1e-10
    # steady lateral acceleration under constant wind is zero
    x = ap.step_wind_exact(V, NODELAY, GDM, 10.0, [60.0])[0]
    alpha = x[1] - x[0] / V.speed + 10.0 / V.speed
    zdd = V.a_x * x[1] + V.L_a * alpha + V.a_c * x[3]
    assert abs(zdd) < 1e-12
    assert x[3] / alpha == pytest.approx(V.mu_a / V.mu_c, rel=1e-9)


def test_drift_pole_sign_change_and_quasistatic_estimate():
    prev = -np.inf
    for f in [1.0, 0.8, 0.5, 0.25, 0.0]:
        g = ap.family(V, f * S)
        ev = np.linalg.eigvals(ap.closed_loop(V, NODELAY, g, drift=True)[0])
        real = ev[np.abs(ev.imag) < 1e-9]
        lam = real[np.argmin(np.abs(real))].real
        assert lam > prev            # drift pole moves right as Kp shrinks
        prev = lam
        assert lam == pytest.approx(ap.drift_pole_quasistatic(V, g), rel=0.05)
    # load-minimum limit: lambda = a_x / V exactly in the quasi-static model
    assert ap.drift_pole_quasistatic(V, ap.family(V, 0.0)) == pytest.approx(V.a_x / V.speed, rel=1e-12)
    assert ap.drift_pole_quasistatic(V, GDM) == pytest.approx(0.0, abs=1e-15)


def test_load_minimum_nulls_alpha_in_short_term_model():
    g = ap.family(V, 0.0)
    A, Bw = ap.closed_loop(V, NODELAY, g, drift=False)
    x = -np.linalg.solve(A, Bw * 10.0)
    assert abs(x[0] + 10.0 / V.speed) < 1e-14      # alpha = theta + vw/V = 0
    g = ap.family(V, S)
    A, Bw = ap.closed_loop(V, NODELAY, g, drift=False)
    x = -np.linalg.solve(A, Bw * 10.0)
    # attitude hold: theta = c alpha / Kp, alpha = theta + vw/V
    c = V.mu_a / V.mu_c
    alpha = (10.0 / V.speed) / (1 - c / S)
    assert x[0] + 10.0 / V.speed == pytest.approx(alpha, rel=1e-12)


def test_rk4_matches_matrix_exponential():
    for g in [ap.family(V, S), GDM, ap.family(V, 0.0)]:
        sim = ap.simulate(V, NODELAY, g, STEP10, t_end=20.0, limits=False)
        x = ap.step_wind_exact(V, NODELAY, g, 10.0, [5.0, 20.0])
        i5 = 5000
        for xe, i in zip(x, [i5, -1]):
            assert sim["zdot"][i] == pytest.approx(xe[0], abs=1e-10)
            assert sim["theta"][i] == pytest.approx(xe[1], abs=1e-12)
            assert sim["delta"][i] == pytest.approx(xe[3], abs=1e-12)
        # z is the integral of zdot
        assert sim["z"][-1] == pytest.approx(np.trapezoid(sim["zdot"], sim["t"]), abs=1e-4)


def test_servo_limits_hold_under_a_severe_gust():
    # trim gimbal is only c = 0.095 deg per deg of alpha, so shrink the servo
    # envelope to make both limits bite
    s = replace(SRV, limit=1.0 * ap.D2R, rate=2.0 * ap.D2R)
    big = lambda t: 150.0 * np.clip(np.asarray(t, float), 0, 1)
    sim = ap.simulate(V, s, ap.family(V, S), big, t_end=3.0)
    rate = np.abs(np.diff(sim["delta"])) / np.diff(sim["t"])
    assert np.max(np.abs(sim["delta"])) <= s.limit + 1e-12
    assert np.max(rate) <= s.rate * (1 + 1e-9)
    assert np.max(np.abs(sim["delta"])) > 0.999 * s.limit
    assert np.max(rate) > 0.999 * s.rate


def test_wind_profile_shape():
    w = ap.wind_profile
    assert w(0.0) == 0.0 and w(3.0) == pytest.approx(10.0) and w(6.0) == pytest.approx(20.0)
    assert w(9.5) == pytest.approx(29.0) and w(11.0) == pytest.approx(20.0)
