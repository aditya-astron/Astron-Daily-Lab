# Astron Built this AP
# Project 086 | Electronics and circuit analysis | Photodiode transimpedance amplifier: bandwidth, stability and noise
# Author: Aditya (aditya-astron)
# Date: 2026-12-07 IST
"""Checks of the TIA closed forms against hand values and independent methods."""
import numpy as np
import pytest
from scipy import integrate
from tia import (AMPS, Photodiode, OpAmp, c_in, second_order, f3db, butterworth_design,
                 design, noise_terms, noise_lyapunov, noise_quadrature, nodal_tia, nodal_f3,
                 zt, step_overshoot, q_for_ber, sensitivity_dbm, K_B, Q_E, Nodal)

PD = Photodiode()


def test_normalised_noise_integrals():
    # int 1/((1-x^2)^2 + 4 z^2 x^2) = int x^2/(...) = pi / (4 z) for any damping
    for z in (0.3, 1 / np.sqrt(2), 1.0, 2.5):
        d = lambda x: (1 - x * x) ** 2 + 4 * z * z * x * x
        a = integrate.quad(lambda x: 1 / d(x), 0, np.inf, limit=400)[0]
        b = integrate.quad(lambda x: x * x / d(x), 0, np.inf, limit=400)[0]
        assert a == pytest.approx(np.pi / (4 * z), rel=1e-8)
        assert b == pytest.approx(np.pi / (4 * z), rel=1e-8)


def test_butterworth_f3_factor_and_overshoot():
    assert f3db(1.0, 1 / np.sqrt(2)) * 2 * np.pi == pytest.approx(1.0, rel=1e-14)
    assert f3db(1.0, 1.0) * 2 * np.pi == pytest.approx(np.sqrt(np.sqrt(2) - 1), rel=1e-14)
    a = AMPS[1]
    rf, cf = butterworth_design(17.5e6, a.wt, c_in(a, PD))
    assert step_overshoot(rf, cf, a, PD) == pytest.approx(np.exp(-np.pi), rel=1e-4)


def test_design_hand_values():
    # Hand calc, JFET stage: wt = 2 pi 1.6e9, w0 = 2 pi 17.5e6, Cin = 11 pF
    wt, w0, cin = 2 * np.pi * 1.6e9, 2 * np.pi * 17.5e6, 11e-12
    rf_hand = (wt / w0**2 - np.sqrt(2) / w0 + 1 / wt) / cin
    assert rf_hand == pytest.approx(74.43e3, rel=1e-4)
    rf, cf = butterworth_design(17.5e6, wt, cin)
    assert rf == pytest.approx(rf_hand, rel=1e-14)
    # textbook approximation Cf ~ sqrt(2 Cin / (wt Rf)) within a few percent
    assert cf == pytest.approx(np.sqrt(2 * cin / (wt * rf)), rel=0.05)
    w, z = second_order(rf, cf, cin, wt)
    assert w == pytest.approx(w0, rel=1e-12) and z == pytest.approx(1 / np.sqrt(2), rel=1e-12)


def test_nodal_matches_closed_form_and_en_identity():
    for a in AMPS:
        rf, cf, _ = design(17.5e6, a, PD, 0.1e-12)
        cin = c_in(a, PD)
        f = np.logspace(3, 10, 200)
        h = zt(f, rf, cf, cin, a.wt)
        assert np.allclose(nodal_tia(f, rf, cf, a, PD, ideal=True), h, rtol=1e-11, atol=0)
        g = nodal_tia(f, rf, cf, a, PD, ideal=True, source="en")
        assert np.allclose(g, -h * (1 / rf + 2j * np.pi * f * (cin + cf)), rtol=1e-11, atol=0)


def test_nodal_solver_on_a_divider():
    # 1 V across 1k + 3k with 1 mA injected at the mid node: V = 0.75 + 0.75
    ck = Nodal(2)
    ck.V(1, 0, 1.0); ck.R(1, 2, 1e3); ck.R(2, 0, 3e3); ck.I(0, 2, 1e-3)
    x = ck.solve(1j)
    assert x[1].real == pytest.approx(1.5, rel=1e-14)


def test_noise_three_ways():
    for a in AMPS:
        for br in (3e6, 25e6):
            rf, cf, _ = design(0.7 * br, a, PD, 0.1e-12)
            tot = noise_terms(rf, cf, a, PD)["total"]
            assert noise_lyapunov(rf, cf, a, PD) == pytest.approx(tot, rel=1e-10)
            assert noise_quadrature(rf, cf, a, PD) == pytest.approx(tot, rel=1e-7)


def test_noise_hand_value_rf_thermal():
    # Butterworth: noise bandwidth = pi f0 / (2 sqrt 2) = 1.1107 f3
    a = AMPS[0]
    rf, cf = butterworth_design(17.5e6, a.wt, c_in(a, PD))
    nz = noise_terms(rf, cf, a, PD)
    hand = np.sqrt(4 * K_B * 300 / rf * np.pi / (2 * np.sqrt(2)) * 17.5e6)
    assert nz["Rf thermal"] == pytest.approx(hand, rel=1e-12)
    assert nz["dark shot"] == pytest.approx(np.sqrt(2 * Q_E * 1e-9 * 1.1107207345 * 17.5e6), rel=1e-9)


def test_q_and_sensitivity():
    assert q_for_ber(1e-9) == pytest.approx(5.9978, abs=1e-4)
    # 100 nA rms, R = 1 A/W, Q = 6 -> 0.6 uW = -32.2 dBm
    pd = Photodiode(resp=1.0)
    assert sensitivity_dbm(1e-7, pd) == pytest.approx(10 * np.log10(5.9978e-7 / 1e-3), abs=1e-3)


def test_cf_floor_keeps_bandwidth():
    a = AMPS[1]
    rf, cf, floored = design(0.7e6, a, PD, 0.1e-12)
    assert floored and cf == 0.1e-12
    w0, z = second_order(rf, cf, c_in(a, PD), a.wt)
    assert z > 1 / np.sqrt(2)
    assert f3db(w0, z) == pytest.approx(0.7e6, rel=1e-9)
    assert nodal_f3(rf, cf, a, PD, ideal=True) == pytest.approx(0.7e6, rel=1e-6)
