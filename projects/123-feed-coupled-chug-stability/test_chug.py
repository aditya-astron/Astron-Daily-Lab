# Astron Built this AP
# Project 123 | Rocket propulsion and staging | Feed-coupled chug stability of a pressure-fed engine
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""Run: python3 -m pytest -q test_chug.py"""
import math

import numpy as np
import pytest

from chug import (Engine, char_eq, critical_delta, fit_mode, line_impedance,
                  nyquist_count, rigid_boundary, rigid_root_lambert, rightmost,
                  roots_in_box, simulate)

TG, TAU, TM, ZC = 1.6304e-3, 2.5e-3, 81e-6, 6.79


def eng(delta, line="rigid", length=2.0, delta_l=0.03, **kw):
    return Engine(TG, TAU, delta, line, TM, ZC, length / 1000.0, delta_l).with_(**kw)


@pytest.mark.parametrize("line", ["rigid", "lumped", "distributed"])
def test_derivative_matches_finite_difference(line):
    e = eng(0.15, line, 3.0)
    for s in (120 + 800j, -300 + 2500j, 40 + 60j):
        h = 1e-4
        fd = (char_eq(e, s + h)[0] - char_eq(e, s - h)[0]) / (2 * h)
        assert abs(char_eq(e, s)[1] - fd) < 1e-7 * abs(fd)


def test_distributed_line_tends_to_lumped():
    # z_c T fixed, T -> 0: z_c tanh(sT) -> theta_l s
    theta_l = 0.0136
    s = 1j * 2 * math.pi * 50
    for T, tol in ((1e-4, 2e-3), (1e-5, 2e-5)):
        d = Engine(TG, TAU, 0.2, "distributed", TM, theta_l / T, T, 0.0)
        l = Engine(TG, TAU, 0.2, "lumped", TM, theta_l / T, T, 0.0)
        Zd, Zl = line_impedance(d, s)[0], line_impedance(l, s)[0]
        assert abs(Zd - Zl) < tol * abs(Zl)
    # zero frequency: line looks like the tank-end resistance
    e = eng(0.2, "distributed", delta_l=0.05)
    assert abs(line_impedance(e, 0j)[0] - 0.1) < 1e-12


def test_lambert_root_is_rightmost_and_a_root():
    for d in (0.08, 0.15, 0.3, 0.45):
        e = eng(d)
        sl = rigid_root_lambert(e)
        assert abs(char_eq(e, sl)[0]) < 1e-9
        sn = rightmost(e)
        assert abs(sl - sn) < 1e-6 * abs(sl)


def test_rigid_boundary_closed_form():
    for k in (0.3, 1.0, 1.5334, 3.0):
        dc, x = rigid_boundary(k)
        e = Engine(1.0, k, dc)
        assert abs(char_eq(e, 1j * x)[0]) < 1e-9          # root on the axis
        assert abs(critical_delta(Engine(1.0, k, 0.3), lo=0.005) - dc) < 1e-5
    assert rigid_boundary(1e4)[0] == pytest.approx(0.5, abs=1e-4)
    assert rigid_boundary(1e-3)[0] < 0.001


@pytest.mark.parametrize("e", [eng(0.15), eng(0.05, "distributed"), eng(0.15, "distributed"),
                               eng(0.2, "distributed", 4.0), eng(0.1, "lumped", 0.25),
                               eng(0.15, "distributed", 4.0, delta_l=0.0)])
def test_nyquist_count_equals_rhp_roots(e):
    roots = roots_in_box(e, w_max=20.0 / TG)
    rhp = sum((1 if abs(s.imag) < 1e-9 else 2) for s in roots if s.real > 0)
    assert nyquist_count(e) == rhp


def test_boundary_root_on_axis():
    for e in (eng(0.15, "distributed", 4.0), eng(0.15, "distributed", 3.0)):
        dc = critical_delta(e)
        s = rightmost(e.with_(delta=dc))
        assert abs(s.real) < 0.05


def test_passive_feed_cannot_destabilise_half_drop():
    rng = np.random.default_rng(7)
    for _ in range(60):
        e = Engine(TG * rng.uniform(0.3, 3), TAU * rng.uniform(0.2, 5), 0.5,
                   str(rng.choice(["lumped", "distributed"])), TM * 10 ** rng.uniform(-1, 3),
                   ZC * rng.uniform(0.2, 5), rng.uniform(0.1, 8) / 1000, rng.uniform(0, 0.3))
        assert nyquist_count(e) == 0


@pytest.mark.parametrize("e,t_end", [(eng(0.15), 0.06), (eng(0.2, "distributed", 4.0), 0.25)])
def test_nonlinear_sim_matches_linear_root(e, t_end):
    s = rightmost(e)
    t, x = simulate(e, t_end, 1e-5, kick=1e-9)
    sg, w = fit_mode(t, x, 0.3 * t_end)
    assert abs(sg - s.real) < 2e-5 * abs(s) + 0.05
    assert abs(w - s.imag) < 1e-3 * s.imag
