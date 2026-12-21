# Astron Built this AP
# Project 121 | Orbital mechanics | Optimal plane-change split for LEO to GEO transfers
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""Checks for transfer.py and propagate.py. Run: python3 -m pytest -q"""
import math
import numpy as np
import pytest

import transfer as T
from propagate import fly, elements

R1 = T.RE + 300.0
R2 = T.R_GEO
R = math.radians


def test_hohmann_hand_calc():
    # v1 = sqrt(mu/r1) = 7.7258, vp = v1 sqrt(2 r2/(r1+r2)), va = vp r1/r2
    v1 = math.sqrt(T.MU / R1)
    vp = v1 * math.sqrt(2 * R2 / (R1 + R2))
    va = vp * R1 / R2
    d1, d2 = T.hohmann(R1, R2)
    assert v1 == pytest.approx(7.72576, abs=1e-5)
    assert d1 == pytest.approx(vp - v1, rel=1e-13)
    assert d2 == pytest.approx(math.sqrt(T.MU / R2) - va, rel=1e-13)
    assert d1 + d2 == pytest.approx(3.8926, abs=1e-4)


def test_bielliptic_crossovers_textbook():
    # Vallado / Escobal: 11.93876 and 15.58172
    Ri, Ra = T.bielliptic_crossovers()
    assert Ri == pytest.approx(11.938765, abs=2e-6)
    assert Ra == pytest.approx(15.58172, abs=2e-5)


def test_apogee_only_plane_change_hand_calc():
    # dv2 = sqrt(1.6078^2 + 3.0747^2 - 2(1.6078)(3.0747) cos 28.5) = 1.8302
    tot = sum(T.two_impulse_cost(R1, R2, R(28.5), 0.0))
    assert tot == pytest.approx(2.4257 + 1.8302, abs=2e-4)


def test_two_impulse_optimum_is_stationary_and_global():
    for deg in (5.2, 28.5, 45.6, 62.8):
        di = R(deg)
        a1, best = T.two_impulse_optimum(R1, R2, di)
        assert abs(T.two_impulse_stationarity(R1, R2, di, a1)) < 1e-6
        grid = np.linspace(0, di, 20001)
        brute = min(sum(T.two_impulse_cost(R1, R2, di, a)) for a in grid)
        assert best <= brute + 1e-9
    # classic result: about 2.2 deg at perigee for a Canaveral launch
    assert math.degrees(T.two_impulse_optimum(R1, R2, R(28.5))[0]) == pytest.approx(2.20, abs=0.01)


def test_three_impulse_reduces_to_two_impulse_at_rb_equal_r2():
    for deg in (10, 28.5, 50):
        di = R(deg)
        _, c3 = T.three_impulse_angles(R1, R2, R2, di)
        assert c3 == pytest.approx(T.two_impulse_optimum(R1, R2, di)[1], abs=1e-6)  # kink at a3 = 0


def test_three_impulse_infinite_apoapsis_limit():
    lim = (math.sqrt(2) - 1) * (T.vcirc(R1) + T.vcirc(R2))
    for deg in (20, 60):
        _, c = T.three_impulse_angles(R1, R2, 1e9, R(deg))
        assert c == pytest.approx(lim, abs=2e-3)


def test_three_impulse_angles_match_brute_force():
    di, rb = R(62.8), 100_000.0
    ang, c = T.three_impulse_angles(R1, R2, rb, di)
    a1 = np.linspace(0, R(5), 201)
    a2 = np.linspace(R(50), di, 401)
    A1, A2 = np.meshgrid(a1, a2)
    best = np.inf
    for x, y in zip(A1.ravel(), A2.ravel()):
        if x + y <= di:
            best = min(best, sum(T.three_impulse_cost(R1, R2, rb, di, x, y)))
    assert c <= best + 1e-9
    assert c == pytest.approx(best, abs=2e-5)


def test_slope_crossover_converged_and_bounds_inf_tie():
    a = T.slope_crossover_inclination(R1, R2)
    b = T.brentq(lambda d: T.slope_at_geo(R1, R2, d, 1e-5), R(10), R(80))
    assert math.degrees(abs(a - b)) < 0.01
    # unlike the coplanar case, the local criterion comes first
    assert a < T.crossover_inclination_inf(R1, R2)


def test_flight_two_impulse():
    di = R(28.5)
    a1, best = T.two_impulse_optimum(R1, R2, di)
    v1, vp, va, v2 = T.two_impulse_speeds(R1, R2)
    dvs, s, arr = fly([R1, R2], [vp, v2], [a1, di - a1], di)
    a, e, inc = elements(s)
    assert dvs.sum() == pytest.approx(best, abs=1e-10)
    assert arr[0] == pytest.approx(R2, abs=1e-5)
    assert a == pytest.approx(R2, abs=1e-5) and e < 1e-9 and inc < 1e-9


def test_flight_three_impulse():
    di, rb = R(62.8), 100_000.0
    ang, c = T.three_impulse_angles(R1, R2, rb, di)
    _, vp1, _, va2, _, v2 = T.three_impulse_speeds(R1, R2, rb)
    dvs, s, arr = fly([R1, rb, R2], [vp1, va2, v2],
                      [ang[0], ang[1], di - ang.sum()], di)
    a, e, inc = elements(s)
    assert dvs.sum() == pytest.approx(c, abs=1e-10)
    assert arr == pytest.approx([rb, R2], abs=1e-4)
    assert a == pytest.approx(R2, abs=1e-4) and e < 1e-9 and inc < 1e-9
