# Astron Built this AP
# Project 130 | Electronics and circuit analysis | LDO output-capacitor ESR stability tunnel
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Verification: hand calculations, analytic loop gain vs an independent MNA
# netlist, margin-based edges vs closed-loop pole edges, and the nonlinear
# simulator vs the linear closed-loop output impedance.

import numpy as np
import pytest
from numpy.polynomial import polynomial as P
from scipy import signal

import ldo

D = ldo.DESIGN


def test_hand_operating_point_300mA():
    # ip = 0.3 + 1.8/150k = 0.300012 A, Vsd = 1.5 V, (1 + lam Vsd) = 1.075
    ip = 0.300012
    vov = np.sqrt(2 * ip / (2.0 * 1.075))
    op = ldo.op_point(0.3)
    assert op["vov"] == pytest.approx(vov, rel=1e-12)
    assert vov == pytest.approx(0.52827, rel=1e-4)
    assert op["gm_p"] == pytest.approx(2.0 * vov * 1.075, rel=1e-12)   # 1.1358 S
    assert op["ro"] == pytest.approx(1 / (0.5 * 2.0 * vov**2 * 0.05), rel=1e-12)
    # Rp = 71.67 || 6 || 150k
    assert op["Rp"] == pytest.approx(1 / (1 / op["ro"] + 1 / 6.0 + 1 / 150e3), rel=1e-12)
    assert op["Rp"] == pytest.approx(5.5364, rel=1e-4)


def test_hand_pole_frequencies_and_dc_gain():
    fe = 1 / (2 * np.pi * 1e6 * 10e-12)
    fb = 1e-3 / (2 * np.pi * 100e-12)
    fm = 100e-6 / (2 * np.pi * 4e-12)
    assert fe == pytest.approx(15915.494, rel=1e-6)
    assert fb == pytest.approx(1.5915494e6, rel=1e-6)
    assert fm == pytest.approx(3.9788736e6, rel=1e-6)
    op = ldo.op_point(0.1)
    t0 = 200 * op["gm_p"] * op["Rp"] * (2 / 3)
    assert abs(ldo.loop_gain(1e-3, 0.1, 0.3)) == pytest.approx(t0, rel=1e-8)
    num, den = ldo.loop_poly(0.1, 0.3)
    roots = np.sort(-P.polyroots(den).real / (2 * np.pi))
    fl = 1 / (2 * np.pi * (op["Rp"] + 0.3) * D["Cout"])
    assert roots == pytest.approx(np.sort([fl, fe, fb, fm]), rel=1e-9)


@pytest.mark.parametrize("iload,esr", [(1e-4, 0.01), (0.01, 0.3), (0.1, 2.0), (0.3, 0.05)])
def test_loop_gain_matches_mna(iload, esr):
    f = np.logspace(0, 8, 41)
    a = ldo.loop_gain(f, iload, esr)
    b = ldo.mna_loop_gain(f, iload, esr)
    assert np.max(np.abs(a / b - 1)) < 1e-9   # MNA matrix cond ~ 2e11


@pytest.mark.parametrize("iload,esr", [(1e-3, 0.02), (0.05, 0.4), (0.3, 6.0)])
def test_closed_loop_poles_match_mna(iload, esr):
    a = np.sort_complex(ldo.closed_loop_poles(iload, esr))
    b = ldo.mna_poles(iload, esr)
    assert len(a) == len(b) == 4
    err = [np.min(np.abs(b - x)) / abs(x) for x in a]   # nearest-pole match
    assert max(err) < 1e-8


def test_margin_definition():
    m = ldo.margins(0.1, 0.3)
    fc = m["fc"][-1]
    T = ldo.loop_gain(fc, 0.1, 0.3)
    assert abs(T) == pytest.approx(1.0, abs=1e-12)
    assert m["pm"][-1] == pytest.approx(180 + np.degrees(np.angle(T)), abs=1e-9)


@pytest.mark.parametrize("iload", [0.01, 0.05, 0.1, 0.3])
def test_margin_edges_equal_pole_edges(iload):
    a = ldo.esr_window(iload, 0.0)
    b = ldo.stability_edges(iload)
    assert a[0] == pytest.approx(b[0], rel=1e-8)
    assert a[1] == pytest.approx(b[1], rel=1e-8)


def test_light_load_needs_no_esr():
    # load pole far below the EA pole: stable with a near-ideal ceramic
    assert ldo.is_stable(1e-4, 1e-6)
    assert ldo.is_stable(1e-3, 1e-6)
    assert not ldo.is_stable(0.3, 1e-3)


def test_approximation_close_at_mid_load():
    lo, hi = ldo.esr_window(0.01, 0.0)
    alo, ahi = ldo.approx_edges(0.01)
    assert ahi == pytest.approx(hi, rel=0.15)


def test_nonlinear_dc_regulates():
    d = ldo.with_bias()
    for i in (1e-3, 0.1, 0.3):
        vo = ldo.dc_state(i, d)[3]
        assert abs(vo - 1.8) < 5e-3


@pytest.mark.parametrize("iload,esr", [(0.1, 0.3), (0.01, 1.0), (0.3, 0.1)])
def test_nonlinear_small_step_matches_linear(iload, esr):
    d = ldo.with_bias()
    di, ts = iload * 1e-3, 1e-6
    t, vo, _ = ldo.simulate(lambda t: iload if t < ts else iload + di, esr, 40e-6, d=d)
    op = ldo.linearize(iload, d)
    zn, zd = ldo.zout_closed_poly(iload, esr, d, op=op)
    tt = np.linspace(1e-8, 39e-6, 3901)
    _, y = signal.step(signal.lti(zn[::-1], zd[::-1]), T=np.r_[0.0, tt])
    lin = -y[1:] * di / d["vout"] * op["vo"]
    dv = np.interp(tt + ts, t, vo) - vo[0]
    assert np.max(np.abs(dv - lin)) / np.max(np.abs(lin)) < 5e-3


def test_unstable_case_oscillates_and_stable_case_settles():
    d = ldo.with_bias()
    step = lambda t: 1e-3 if t < 2e-6 else 0.3
    t, vo, _ = ldo.simulate(step, 0.005, 60e-6, d=d, cout=10e-6)
    late = vo[t > 40e-6]
    assert late.max() - late.min() > 10e-3
    t, vo, _ = ldo.simulate(step, 0.3, 60e-6, d=d, cout=10e-6)
    late = vo[t > 40e-6]
    assert late.max() - late.min() < 1e-6
