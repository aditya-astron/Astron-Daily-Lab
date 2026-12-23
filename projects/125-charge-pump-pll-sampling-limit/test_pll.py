# Astron Built this AP
# Project 125 | Electronics and circuit analysis | Charge-pump PLL sampling limit for a frequency synthesizer
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""Verification of the charge-pump PLL models. Run: python3 -m pytest -q"""

import numpy as np
import pytest
from scipy.optimize import brentq

from pll import (design_second, design_third, gardner_limit_wn, margin,
                 phase_step_linear, phase_step_continuous, PFDSim,
                 stability_boundary)
from study import pm_loss_estimate

T = 1e-6
WI = 2 * np.pi / T
ICP, KV, N = 2e-3, 2 * np.pi * 40e6, 2200


def third(r, pm=50.0):
    return design_third(r * WI, pm, ICP, KV, N, T)


def second(r, pm=50.0):
    return design_second(r * WI, pm, ICP, KV, N, T)


def tf_third(loop, s):
    p = loop.parts
    Ct = p['C1'] + p['C2']
    return ICP * KV * (1 + s * p['tau2']) / (2 * np.pi * N * Ct * s**2 * (1 + s * p['tau1']))


def tf_second(loop, s):
    p = loop.parts
    return ICP * KV * (1 + s * p['tau2']) / (2 * np.pi * N * p['C'] * s**2)


@pytest.mark.parametrize("pm", [35.0, 50.0, 65.0])
def test_continuous_design(pm):
    # unit gain at wc, requested margin, and (3rd order) phase peak at wc
    for mk in (third, second):
        L = mk(0.1, pm)
        wc, pmc = margin(L.L, 0.01 * WI, 1.0 * WI)
        assert wc == pytest.approx(0.1 * WI, rel=1e-10)
        assert pmc == pytest.approx(pm, abs=1e-9)
    L = third(0.1, pm)
    ph = lambda w: np.angle(L.L(w)[0])
    h = 1e-4 * 0.1 * WI
    assert abs(ph(0.1 * WI + h) - ph(0.1 * WI - h)) / (2 * h) * 0.1 * WI < 1e-7


def test_state_space_matches_transfer_function():
    w = np.logspace(3, 7, 9)
    for mk, tf in ((third, tf_third), (second, tf_second)):
        L = mk(0.1)
        np.testing.assert_allclose(L.L(w), tf(L, 1j * w), rtol=1e-11)


@pytest.mark.parametrize("r", [0.05, 0.2])
def test_poisson_aliasing_sum(r):
    # L_d(e^{jwT}) = sum_k L(j(w + k w_ref)) - K1 c b / 2
    K = 200000
    k = np.arange(-K, K + 1)
    for mk, tf in ((third, tf_third), (second, tf_second)):
        L = mk(r)
        for w in (0.3 * r * WI, r * WI, 0.45 * WI):
            alias = tf(L, 1j * (w + k * WI)).sum() - L.K1 * (L.c @ L.b) / 2
            assert abs(L.Ld(w)[0] - alias) < 2e-5 * abs(L.Ld(w)[0])


def test_second_order_char_poly_and_gardner():
    for r in (0.05, 0.15, 0.24):
        L = second(r)
        Kc = KV * ICP / (2 * np.pi * N * L.parts['C'])
        a = Kc * L.parts['tau2'] * T
        b = Kc * T**2
        np.testing.assert_allclose(np.poly(L.M()), [1, a + b - 2, 1 - a],
                                   rtol=1e-10, atol=1e-12)
    for pm in (30.0, 50.0, 70.0):
        rb = stability_boundary(lambda r: second(r, pm), 0.05, 0.99)
        L = second(rb, pm)
        wn = np.sqrt(KV * ICP / (2 * np.pi * N * L.parts['C']))
        assert wn == pytest.approx(gardner_limit_wn(T, L.parts['tau2']), rel=1e-9)
        # Jury edge 2a + b = 4 reached with the z = -1 root
        assert min(abs(np.linalg.eigvals(L.M()) + 1)) < 1e-8


def test_pm_loss_quadratic_asymptote():
    errs = []
    for r in (1 / 160, 1 / 80, 1 / 40):
        L = third(r)
        _, pmd = margin(L.Ld, 0.2 * r * WI, 0.49 * WI)
        errs.append(abs((50 - pmd) / pm_loss_estimate(r) - 1))
    assert errs[0] < 2e-3
    # relative error of the asymptote itself shrinks as r^2
    assert errs[1] / errs[0] == pytest.approx(4, rel=0.05)
    assert errs[2] / errs[1] == pytest.approx(4, rel=0.05)


def test_sampled_and_continuous_agree_at_low_rate():
    L = third(1 / 400)
    _, pmd = margin(L.Ld, 0.2 / 400 * WI, 0.49 * WI)
    assert pmd == pytest.approx(50.0, abs=0.003)


def test_type_two_zero_steady_state():
    for mk in (third, second):
        e = phase_step_linear(mk(0.1), 1e-3, 400)
        assert abs(e[-1]) < 1e-15
        e = phase_step_continuous(mk(0.1), 1e-3, 400)
        assert abs(e[-1]) < 1e-15


def test_event_simulation_converges_to_sampled_model():
    L = third(0.1)
    sim = PFDSim(L)
    dev = []
    for th in (1e-2, 1e-3):
        dev.append(np.max(abs(sim.run(th, 30) - phase_step_linear(L, th, 30))) / th)
    assert dev[1] < 2e-4
    # deviation is second order in the error: relative error drops 10x per decade
    assert dev[0] / dev[1] == pytest.approx(10, rel=0.05)


def test_rc_filter_up_pulse_self_shortens():
    # R-C filter: an UP pulse lifts the divided frequency by a factor (1 + a),
    # a = 2 pi r sin(PM), so it ends after lag/(1 + a); a DN pulse ends on the
    # fixed reference edge and keeps its full width. The loop is piecewise
    # linear, so the impulse model is off at any amplitude.
    for r in (0.05, 0.1):
        L = second(r)
        a = 2 * np.pi * r * np.sin(np.radians(50))
        Kc = KV * ICP / (2 * np.pi * N * L.parts['C'])
        assert a == pytest.approx(Kc * L.parts['tau2'] * T, rel=1e-12)
        sim = PFDSim(L)
        th = 1e-6
        assert sim.run(th, 1)[0] / th == pytest.approx(1 / (1 + a), rel=1e-5)
        assert sim.run(-th, 1)[0] / -th == pytest.approx(1.0, rel=1e-9)
        d = [np.max(abs(sim.run(t, 20) - phase_step_linear(L, t, 20))) / t
             for t in (1e-3, 1e-5)]
        assert d[1] > 0.05 and d[0] / d[1] == pytest.approx(1, rel=0.02)


def test_event_simulation_growth_near_boundary():
    rb = stability_boundary(third, 0.05, 0.49)
    for f in (0.97, 1.03):
        L = third(rb * f)
        e = PFDSim(L).run(1e-7, 50)
        k = np.arange(20, 50)
        rate = np.exp(np.polyfit(k, np.log(abs(e[k])), 1)[0])
        assert rate == pytest.approx(L.spectral_radius(), rel=2e-3)
    assert third(rb * 0.999).spectral_radius() < 1 < third(rb * 1.001).spectral_radius()
