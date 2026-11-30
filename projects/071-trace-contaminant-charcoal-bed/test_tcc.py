# Astron Built this AP
# Project 071 | ECLSS | Trace contaminant control: charcoal bed breakthrough and catalytic oxidizer sizing
# Author: Aditya (aditya-astron)
# Date: 2026-11-30 IST
"""Checks against exact solutions, mass balance and hand calculations. Run: python3 -m pytest -q"""
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from tcc import (_solve_y, anzelius, breakthrough_tau, cabin_steady, cabin_transient,
                 constant_pattern_tau, ergun_dp, kfa_wakao_funazkri, solve_bed,
                 time_to_limit_no_removal, x_star)


def test_isotherm_inverse_and_quadratic():
    # x*(y) inverts y = x / (r + (1-r) x); _solve_y solves y + c x*(y) = e
    for r in (0.05, 0.3, 1.0):
        x = np.linspace(0.0, 1.0, 11)
        y = x / (r + (1 - r) * x)
        assert np.allclose(x_star(y, r), x)
        e = np.array([0.0, 0.2, 0.9, 1.7])
        yy = _solve_y(r, 0.4, e)
        assert np.allclose(yy + 0.4 * x_star(yy, r), e, atol=1e-13)


def test_anzelius_limits():
    # front arrival on a clean bed: x = exp(-xi); far behind the front: x -> 1
    assert anzelius(3.0, 0.0) == pytest.approx(np.exp(-3.0))
    assert anzelius(3.0, 1e-12) == pytest.approx(np.exp(-3.0), rel=1e-9)
    assert anzelius(5.0, 60.0) == pytest.approx(1.0, abs=1e-12)
    # symmetry of the linear problem: int_0^inf (1 - x) dtau = xi (stoichiometric)
    area, _ = quad(lambda t: 1.0 - anzelius(6.0, t), 0.0, 80.0, limit=200)
    assert area == pytest.approx(6.0, rel=1e-8)


def test_box_scheme_matches_anzelius_second_order():
    errs = []
    for h in (0.2, 0.1, 0.05):
        _, tau, x, _ = solve_bed(1.0, 10.0, 25.0, h, h)
        idx = range(0, len(tau), max(1, len(tau) // 60))
        errs.append(max(abs(x[-1, j] - anzelius(10.0, tau[j])) for j in idx))
    assert errs[-1] < 2e-5
    order = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(order > 1.9)


@pytest.mark.parametrize("r", [0.1, 0.3])
def test_box_scheme_reaches_constant_pattern(r):
    xi_len = 40.0
    _, tau, x, _ = solve_bed(r, xi_len, xi_len + 1 + 12 / (1 - r), 0.05, 0.05)
    xs = np.linspace(0.05, 0.95, 19)
    tn = np.array([breakthrough_tau(tau, x[-1], v) for v in xs])
    assert np.max(abs(tn - constant_pattern_tau(xs, r, xi_len))) < 2e-3


def test_pattern_develops_slower_as_isotherm_flattens():
    # r = 0.6 has not reached its pattern at 20 transfer units but has by 160
    r = 0.6
    errs = []
    for L in (20.0, 160.0):
        _, tau, x, _ = solve_bed(r, L, L + 1 + 12 / (1 - r), 0.1, 0.1)
        xs = np.linspace(0.05, 0.95, 19)
        tn = np.array([breakthrough_tau(tau, x[-1], v) for v in xs])
        errs.append(np.max(abs(tn - constant_pattern_tau(xs, r, L))))
    assert errs[0] > 0.3 and errs[1] < 2e-3


def test_constant_pattern_mass_balance_and_irreversible_limit():
    for r in (0.0, 0.2, 0.7):
        tau_s, _ = quad(lambda x: constant_pattern_tau(x, r, 15.0), 0.0, 1.0, limit=200)
        assert tau_s == pytest.approx(15.0, abs=1e-9)
    # r = 0: exponential leading edge x = exp(tau - xi - 1)
    assert constant_pattern_tau(np.exp(-2.0), 0.0, 10.0) == pytest.approx(9.0)


def test_bed_conserves_mass_with_varying_inlet():
    # inventory in the solid = integral of (in - out); box scheme is exactly conservative
    inlet = lambda t: 0.6 + 0.4 * np.sin(0.3 * t) ** 2
    xi, tau, x, y = solve_bed(0.4, 12.0, 30.0, 0.1, 0.1, inlet)
    held = np.trapezoid(y[:, -1], xi) - np.trapezoid(y[:, 0], xi)
    passed = np.trapezoid(x[0] - x[-1], tau)
    assert held == pytest.approx(passed, abs=1e-9)


def test_wakao_funazkri_and_ergun_hand_values():
    # u = 0.15 m/s, dp = 3 mm, eps = 0.4, D = 1e-5: Re = 28.125, Sc = 1.6
    Re, Sc = 0.15 * 3e-3 / 1.6e-5, 1.6
    Sh = 2 + 1.1 * Re ** 0.6 * Sc ** (1 / 3)
    assert kfa_wakao_funazkri(0.15, 3e-3, 0.4, 1e-5) == pytest.approx(Sh * 1e-5 / 3e-3 * 1200.0)
    # by hand: Re^0.6 = 7.40, Sc^(1/3) = 1.170, Sh = 11.53, kf = 0.0384 m/s, a = 1200 1/m
    assert kfa_wakao_funazkri(0.15, 3e-3, 0.4, 1e-5) == pytest.approx(46.1, abs=0.05)
    # Ergun at 0.15 m/s through 0.1 m: viscous 150*1.85e-5*0.36/(0.064*9e-6)*0.15 = 260.2 Pa/m
    visc = 150 * 1.85e-5 * 0.36 / (0.064 * 9e-6) * 0.15
    iner = 1.75 * 1.18 * 0.6 / (0.064 * 3e-3) * 0.0225
    assert ergun_dp(0.15, 0.1, 3e-3, 0.4) == pytest.approx(0.1 * (visc + iner))


def test_cabin_balance_against_ode_and_hand_calc():
    # ammonia, 200 mg/day into 120 m^3 with a 12 m^3/h bed: 200/288 mg/m^3
    assert cabin_steady(200.0, 288.0) == pytest.approx(0.69444, rel=1e-4)
    V, G, S = 120.0, 200.0, 288.0
    sol = solve_ivp(lambda t, c: (G - S * c) / V, (0, 2.0), [3.0], rtol=1e-11, atol=1e-13,
                    dense_output=True)
    t = np.linspace(0, 2.0, 9)
    assert np.allclose(sol.sol(t)[0], cabin_transient(t, 3.0, G, S, V), atol=1e-9)
    # sinks off: (7 - 0.6944) mg/m^3 * 120 m^3 / 200 mg/day = 3.78 days
    assert time_to_limit_no_removal(G / S, G, V, 7.0) == pytest.approx(3.7833, rel=1e-4)


def test_design_bed_life_matches_stoichiometric_hand_calc():
    # Ammonia at the design point (r = 0.224, N = 54.7): unused bed at 5 % breakthrough
    # = ((ln 20 + r ln 0.95) / (1 - r) - 1) / N = 2.846 / 54.7 = 5.2 %, as the study prints
    r, N, xb = 0.224, 54.7, 0.05
    tau_b = constant_pattern_tau(xb, r, N)
    assert 1 - tau_b / N == pytest.approx(0.052, abs=0.001)
    _, tau, x, _ = solve_bed(r, N, N + 20, 0.1, 0.1)
    assert breakthrough_tau(tau, x[-1], xb) == pytest.approx(tau_b, abs=0.02)
