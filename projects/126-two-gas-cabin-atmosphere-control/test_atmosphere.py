# Astron Built this AP
# Project 126 | ECLSS | Two-gas atmosphere control for an 8.2 psia / 34 % O2 exploration cabin
# Author: Aditya (aditya-astron)
# Date: 2026-12-25 IST
"""Verification of the cabin atmosphere model. Run: python3 -m pytest -q"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from atmosphere import (Cabin, TwoGasController, simulate_two_gas, o2_cycle_period,
                        time_to, alveolar_po2, isa_pressure, isa_altitude,
                        equivalent_air_altitude, premix_required_fraction,
                        premix_equilibrium_fraction, premix_fraction_history,
                        simulate_premix, PSI, MMHG, DAY, M_O2)
from study import controller, P0, X0


def test_isa_reference_points():
    # ISA tables: 1000 m 89874.6 Pa, 5000 m 54019.9 Pa, 11000 m 22632.1 Pa
    assert isa_pressure(1000.0) == pytest.approx(89874.6, rel=2e-5)
    assert isa_pressure(5000.0) == pytest.approx(54019.9, rel=2e-5)
    # tropopause differs by 0.5 Pa between the 1976 table's constants and these
    assert isa_pressure(11000.0) == pytest.approx(22632.1, rel=3e-5)
    assert isa_altitude(isa_pressure(3456.0)) == pytest.approx(3456.0, abs=1e-8)


def test_alveolar_gas_equation_by_hand():
    # Sea level: 0.2095 (760 - 47) - 40 / 0.8 = 99.37 mmHg (textbook ~100)
    assert alveolar_po2(760 * MMHG, 0.2095) / MMHG == pytest.approx(99.3735, abs=1e-4)
    # 8.2 psia = 424.13 mmHg: 0.34 (424.13 - 47) - 50 = 78.22 mmHg
    pb = 8.2 * PSI / MMHG
    assert alveolar_po2(8.2 * PSI, 0.34) / MMHG == pytest.approx(0.34 * (pb - 47) - 50, abs=1e-9)
    assert equivalent_air_altitude(101325.0, 0.2095) == pytest.approx(0.0, abs=1e-6)


def test_time_to_edge_cases():
    lam = 1e-3
    assert math.isinf(time_to(5.0, 10.0, 6.0, lam))      # asymptote above target
    assert math.isinf(time_to(12.0, 10.0, 0.0, lam))     # wrong direction
    t = time_to(5.0, 10.0, 0.0, lam)
    assert t == pytest.approx(math.log(2) / lam, rel=1e-14)
    assert time_to(10.0, 10.0, 0.0, lam) == 0.0


def hybrid_reference(cab, ctl, p0, f0, t_end):
    """Independent hybrid integration with DOP853 and event location."""
    k, lam, m = cab.k, cab.lam, cab.m
    y = np.array([f0 * p0 / k, (1 - f0) * p0 / k])
    vo, vn, t = 0, 0, 0.0
    events_t = []
    while t < t_end:
        def rhs(_, s):
            return [vo * ctl.q_o2 - m - lam * s[0], vn * ctl.q_n2 - lam * s[1]]

        def ev_o(_, s):
            return k * s[0] - (ctl.ppo2_high if vo else ctl.ppo2_low)

        def ev_n(_, s):
            return k * (s[0] + s[1]) - (ctl.p_high if vn else ctl.p_low)

        ev_o.terminal = ev_n.terminal = True
        sol = solve_ivp(rhs, (t, t_end), y, method='DOP853', events=(ev_o, ev_n),
                        rtol=1e-12, atol=1e-9, max_step=600.0)
        t, y = sol.t[-1], sol.y[:, -1]
        if sol.status == 1:
            events_t.append(t)
            if sol.t_events[0].size:
                vo = 1 - vo
            if sol.t_events[1].size:
                vn = 1 - vn
    return np.array(events_t), y


def test_exact_simulation_matches_numerical_integration():
    cab = Cabin(leak_per_day=2e-2)            # very leaky, so N2 events occur often
    ctl = controller()
    t_end = 6 * DAY
    res = simulate_two_gas(cab, ctl, P0, X0, t_end)
    ev_exact = np.array(res.t[1:-1])
    ev_ref, y_ref = hybrid_reference(cab, ctl, P0, X0, t_end)
    assert len(ev_exact) == len(ev_ref)
    assert sum('N2' in k for k in res.kind) >= 4
    assert np.max(np.abs(ev_exact - ev_ref)) < 1e-3      # seconds
    assert res.no[-1] == pytest.approx(y_ref[0], rel=1e-9)
    assert res.nn[-1] == pytest.approx(y_ref[1], rel=1e-9)


def test_mass_balance_closes():
    cab = Cabin()
    res = simulate_two_gas(cab, controller(), P0, X0, 30 * DAY)
    L = res.ledger
    assert res.no[-1] - res.no[0] == pytest.approx(L.o2_added - L.o2_consumed - L.o2_leaked,
                                                    abs=1e-7)
    assert res.nn[-1] - res.nn[0] == pytest.approx(L.n2_added - L.n2_leaked, abs=1e-7)
    # metabolic O2 by hand: 4 crew x 0.84 kg x 30 d = 100.8 kg
    assert L.o2_consumed * M_O2 == pytest.approx(100.8, rel=1e-12)


def test_o2_limit_cycle_period_is_exact():
    cab, ctl = Cabin(), controller()
    t_dec, t_inj = o2_cycle_period(cab, ctl)
    # hand estimate with the O2 leak frozen at the band midpoint
    dn = (ctl.ppo2_high - ctl.ppo2_low) / cab.k
    leak_mid = cab.lam * X0 * P0 / cab.k
    assert t_dec == pytest.approx(dn / (cab.m + leak_mid), rel=1e-5)
    assert t_inj == pytest.approx(dn / (ctl.q_o2 - cab.m - leak_mid), rel=1e-5)
    res = simulate_two_gas(cab, ctl, P0, X0, 30 * DAY)
    opens = np.array([t for t, k in zip(res.t, res.kind) if 'O2open' in k])
    assert np.max(np.abs(np.diff(opens) - (t_dec + t_inj))) < 1e-6


def test_envelope_stays_in_corridor():
    cab, ctl = Cabin(), controller()
    res = simulate_two_gas(cab, ctl, P0, X0, 30 * DAY)
    k = cab.k
    for no, nn in zip(res.no, res.nn):
        assert ctl.ppo2_low - 1e-6 <= k * no <= ctl.ppo2_high + 1e-6
    assert res.p_min >= ctl.p_low - 1e-6
    # O2 injection can push P above the N2 band by at most the ppO2 band width
    assert res.p_max <= ctl.p_high + (ctl.ppo2_high - ctl.ppo2_low) + 1e-6
    assert res.fo2_max <= ctl.ppo2_high / ctl.p_low + 1e-12
    assert res.fo2_max < 0.35


def test_premix_fraction_roundtrip_and_formula():
    cab = Cabin()
    f = premix_required_fraction(cab, P0, X0)
    assert premix_equilibrium_fraction(cab, P0, f) == pytest.approx(X0, abs=1e-13)
    # without crew, the cabin simply tends to the makeup composition
    assert premix_equilibrium_fraction(Cabin(crew=0), P0, 0.3) == pytest.approx(0.3)


def test_premix_bang_bang_converges_to_equilibrium():
    cab = Cabin(leak_per_day=2e-3)
    f = premix_required_fraction(Cabin(), P0, X0)
    xs = premix_equilibrium_fraction(cab, P0, f)
    ctl = controller()
    assert xs == pytest.approx(0.6657, abs=1e-4)
    # x rides the band ripple: compare with x* at the instantaneous pressure
    for days in (6000.0, 6000.5, 6001.0, 6003.0):
        _, no, nn = simulate_premix(cab, f, ctl.p_low, ctl.p_high, P0, X0, days * DAY)
        x_here = premix_equilibrium_fraction(cab, cab.k * (no + nn), f)
        assert no / (no + nn) == pytest.approx(x_here, abs=1e-3)
    # and follows the closed-form lag at an intermediate time
    _, no, nn = simulate_premix(cab, f, ctl.p_low, ctl.p_high, P0, X0, 300 * DAY)
    assert no / (no + nn) == pytest.approx(premix_fraction_history(cab, P0, f, X0, 300 * DAY),
                                           abs=3e-3)


def test_premix_tight_cabin_runs_out_of_o2():
    cab = Cabin(leak_per_day=0.5e-3)
    f = premix_required_fraction(Cabin(), P0, X0)
    assert premix_equilibrium_fraction(cab, P0, f) < 0
    ctl = controller()
    with pytest.raises(RuntimeError):
        simulate_premix(cab, f, ctl.p_low, ctl.p_high, P0, X0, 20000 * DAY)
