# Astron Built this AP
# Project 133 | Thermal analysis | Lunar-night survival: RHU count vs heater battery with a thermal switch
# Author: Aditya (aditya-astron)
# Date: 2026-12-28 IST
#
# Run: python3 -m pytest -q test_survive.py

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from survive import (Lander, NIGHT_S, SIGMA, L_env, day_rhu_limit,
                     min_area_for, night_hold_power, rad_temp,
                     radiative_cool_time, rhu_needed, simulate_night,
                     simulate_thermostat, steady_T1, web_loss)

P = Lander()


@pytest.mark.parametrize("Q", [0.0, 5.0])
def test_radiative_cooling_closed_form(Q):
    # single node C dT/dt = Q - a T^4, cooling from 300 K to 240 K (Te = 220 K at 5 W)
    C, a = 18e3, 0.025 * SIGMA * 1.5
    T0, T1 = 300.0, 240.0
    t_cf = radiative_cool_time(C, a, Q, T0, T1)
    ev = lambda t, y: y[0] - T1
    ev.terminal = True
    sol = solve_ivp(lambda t, y: [(Q - a * y[0]**4) / C], (0, 1e8), [T0],
                    method="DOP853", events=ev, rtol=1e-12, atol=1e-12)
    assert sol.t_events[0][0] == pytest.approx(t_cf, rel=1e-9)


def test_closed_form_reduces_to_q0_limit():
    C, a = 18e3, 0.025 * SIGMA * 1.5
    t0 = radiative_cool_time(C, a, 0.0, 300.0, 240.0)
    t_small = radiative_cool_time(C, a, 1e-6, 300.0, 240.0)
    assert t_small == pytest.approx(t0, rel=1e-6)


def test_night_loss_by_hand():
    # MLI: 0.025 * 5.670374419e-8 * 1.5 * (263^4 - 100^4) = 9.9608 W
    mli = 0.025 * 5.670374419e-8 * 1.5 * (263.0**4 - 100.0**4)
    assert mli == pytest.approx(9.9608, abs=1e-4)
    assert L_env(P, 263.0, 100.0) == pytest.approx(mli + 0.05 * 163.0, rel=1e-14)


def test_radiator_balance_and_limits():
    for G in (P.G_off, P.G_on):
        T2 = rad_temp(P, 263.0, G, P.Ts_night)
        resid = G * (263.0 - T2) - P.eps_r * SIGMA * P.A_r * (T2**4 - P.Ts_night**4)
        assert abs(resid) < 1e-9
        assert P.Ts_night < T2 < 263.0
    # infinite switch conductance: radiator sits at T1
    T2 = rad_temp(P, 300.0, 1e9, P.Ts_day)
    assert T2 == pytest.approx(300.0, abs=1e-5)


def test_day_limit_and_min_area_consistent():
    for n in (0, 7, 16):
        A = min_area_for(P, n)
        q = replace(P, A_r=A)
        assert day_rhu_limit(q) == pytest.approx(n * P.q_rhu, abs=1e-8)
        # at that area the noon equilibrium is exactly T_max
        assert steady_T1(q, q.Q_day + n, q.G_on, q.Ts_day, q.Te_day) == \
            pytest.approx(q.T_max, abs=1e-7)


def test_steady_state_matches_long_integration():
    # two nodes, switch fixed open, no heater: integrate to equilibrium
    n = 6
    q_in = P.Q_night + n
    G = P.G_off

    def f(t, y):
        sw = G * (y[0] - y[1])
        return [(q_in - sw - L_env(P, y[0], P.Te_night)) / P.C1,
                (sw - P.eps_r * SIGMA * P.A_r * (y[1]**4 - P.Ts_night**4)) / P.C2]

    sol = solve_ivp(f, (0, 5e7), [290.0, 200.0], method="LSODA",
                    rtol=1e-12, atol=1e-10)
    T1_ss = steady_T1(P, q_in, G, P.Ts_night, P.Te_night)
    assert sol.y[0, -1] == pytest.approx(T1_ss, abs=1e-6)
    assert sol.y[1, -1] == pytest.approx(rad_temp(P, T1_ss, G, P.Ts_night), abs=1e-6)


@pytest.mark.parametrize("n", [0, 9, 16])
def test_energy_ledger_closes(n):
    r = simulate_night(P, n)
    T1, T2, E_heat, E_rad, E_env = r["final"]
    dU = P.C1 * (T1 - r["T1_0"]) + P.C2 * (T2 - r["T2_0"])
    E_in = r["q_in"] * NIGHT_S + E_heat
    assert dU == pytest.approx(E_in - E_rad - E_env, rel=1e-8, abs=1e-2)


def test_hold_phase_approaches_steady_power():
    # once holding, heater power tends to the steady hold power; the energy
    # differs from P_hold * t only by the radiator's stored-heat transient
    n = 4
    r = simulate_night(P, n)
    E_est = night_hold_power(P, n) * (NIGHT_S - r["t_hold"])
    assert r["E_heat"] == pytest.approx(E_est, rel=2e-3)
    assert r["final"][0] == pytest.approx(P.T_min, abs=1e-9)


def test_rhu_needed_is_the_threshold():
    n = rhu_needed(P)
    assert night_hold_power(P, n) == 0.0
    assert night_hold_power(P, n - 1) > 0.0
    assert steady_T1(P, P.Q_night + n, P.G_off, P.Ts_night, P.Te_night) >= P.T_min
    assert steady_T1(P, P.Q_night + n - 1, P.G_off, P.Ts_night, P.Te_night) < P.T_min
    assert simulate_night(P, n)["t_hold"] is None


def test_thermostat_converges_to_ideal_hold():
    n = 8
    r = simulate_night(P, n)
    i = np.searchsorted(r["t"], r["t_hold"])
    T1h, T2h = r["y"][i][0], r["y"][i][1]
    errs = []
    for band in (2.0, 0.5):
        E = simulate_thermostat(P, n, 30.0, band, T1h, T2h, NIGHT_S - r["t_hold"])
        errs.append(E / r["E_heat"] - 1.0)
    assert errs[0] > errs[1] > 0.0
    assert errs[1] < 0.01


def test_switch_cuts_night_loss():
    open_loss = web_loss(P, P.T_min, P.G_off, P.Ts_night, P.Te_night)
    closed_loss = web_loss(P, P.T_min, P.G_on, P.Ts_night, P.Te_night)
    assert closed_loss > 3.0 * open_loss
