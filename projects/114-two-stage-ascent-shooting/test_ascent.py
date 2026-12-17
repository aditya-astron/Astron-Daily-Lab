# Astron Built this AP
# Project 114 | Rocket propulsion and staging | Two-stage ascent to a 200 km circular orbit
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""Verification of the ascent model. Run: python3 -m pytest -q test_ascent.py"""
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from ascent import (G0, MU, RE, Launch, atmosphere, gravity_turn_closed_form,
                    gravity_turn_numeric, reference_vehicle, summarize)

R0_GEOPOT = 6356766.0


def geometric(h):
    return R0_GEOPOT * h / (R0_GEOPOT - h)


# US Standard Atmosphere 1976 (NOAA-S/T 76-1562, Table I), geopotential km.
US76 = [  # h_km, T_K, p_Pa
    (0.0, 288.150, 101325.0),
    (11.0, 216.650, 22632.06),
    (20.0, 216.650, 5474.889),
    (32.0, 228.650, 868.0187),
    (47.0, 270.650, 110.9063),
    (51.0, 270.650, 66.93887),
    (71.0, 214.650, 3.956420),
]


@pytest.mark.parametrize("h_km,T_ref,p_ref", US76)
def test_us76_layer_bases(h_km, T_ref, p_ref):
    T, p, rho = atmosphere(geometric(h_km * 1e3))
    assert T == pytest.approx(T_ref, abs=1e-3)
    assert p == pytest.approx(p_ref, rel=2e-6)


def test_us76_sea_level_density():
    assert atmosphere(0.0)[2] == pytest.approx(1.2250, abs=1e-4)


@pytest.mark.parametrize("n", [1.5, 2.0, 3.0])
def test_gravity_turn_matches_closed_form(n):
    """Flat-Earth, drag-free turn at constant T/W: v = C tan^n(b/2)/sin b and
    t = int v / (g sin b) db."""
    v0, b0, b1 = 50.0, np.radians(2.0), np.radians(80.0)
    t_num, (v_num, _) = gravity_turn_numeric(n, v0, b0, b1)
    v_ref = gravity_turn_closed_form(b1, n, v0, b0)
    t_ref = quad(lambda b: gravity_turn_closed_form(b, n, v0, b0) / (G0 * np.sin(b)),
                 b0, b1, epsabs=0, epsrel=1e-13)[0]
    assert v_num == pytest.approx(v_ref, rel=1e-9)
    assert t_num == pytest.approx(t_ref, rel=1e-9)


def test_vacuum_coast_conserves_energy_and_momentum():
    """Unpowered motion high above the model atmosphere is a Kepler orbit:
    energy and angular momentum stay constant and the period is 2 pi sqrt(a^3/mu)."""
    launch = Launch(reference_vehicle())
    r0 = RE + 2000e3
    vt0 = 1.05 * np.sqrt(MU / r0)
    y0 = np.zeros(10)
    y0[0], y0[3], y0[4] = r0, vt0, 1000.0
    a = 1 / (2 / r0 - vt0 ** 2 / MU)
    period = 2 * np.pi * np.sqrt(a ** 3 / MU)
    sol = solve_ivp(launch._rhs, (0, period), y0, args=(None, None),
                    method="DOP853", rtol=1e-12, atol=1e-9)
    r, phi, vr, vt = sol.y[:4, -1]
    eps0 = vt0 ** 2 / 2 - MU / r0
    eps1 = (vr ** 2 + vt ** 2) / 2 - MU / r
    assert eps1 == pytest.approx(eps0, rel=1e-10)
    assert r * vt == pytest.approx(r0 * vt0, rel=1e-10)
    assert phi == pytest.approx(2 * np.pi, rel=1e-8)
    assert r == pytest.approx(r0, rel=1e-8)
    assert sol.y[8, -1] < 1e-100  # density underflows far above the atmosphere


@pytest.fixture(scope="module")
def nominal():
    launch = Launch(reference_vehicle(18000.0))
    x, f, _ = launch.solve_upper_stage(3.872, (0.5, 0.002, 315.0))
    phases = launch.fly(3.872, *x)
    return launch, x, phases, summarize(launch, phases)


def test_shooting_hits_circular_target(nominal):
    launch, x, phases, s = nominal
    assert s["perigee"] == pytest.approx(200e3, abs=1e-2)
    assert s["apogee"] == pytest.approx(200e3, abs=1e-2)
    assert s["ecc"] < 1e-9


def test_ideal_dv_equals_tsiolkovsky(nominal):
    launch, x, _, s = nominal
    assert s["ideal"] == pytest.approx(launch.veh.tsiolkovsky(x[2]), abs=1e-5)


def test_loss_budget_closes(nominal):
    *_, s = nominal
    assert abs(s["budget_residual"]) < 1e-6
    for k in ("grav", "steer", "drag", "press"):
        assert s[k] > 0


def test_mass_bookkeeping(nominal):
    launch, x, phases, s = nominal
    veh = launch.veh
    m_ign2 = veh.m0 - veh.s1.m_prop - veh.s1.m_dry
    assert phases[3][1].y[4, 0] == pytest.approx(m_ign2, rel=1e-12)
    assert s["m_final"] == pytest.approx(m_ign2 - veh.s2.mdot * x[2], rel=1e-12)
    assert 0 < s["residual_prop"] < veh.s2.m_prop


def test_pitchover_hands_over_with_zero_alpha(nominal):
    launch, _, phases, _ = nominal
    y = phases[1][1].y[:, -1]
    ur, ut = launch._air(y)
    assert np.degrees(np.arctan2(ut, ur)) == pytest.approx(3.872, abs=1e-8)


def test_pressure_loss_matches_back_pressure_integral(nominal):
    """L_press = Ae * int p_a / m dt over stage 1, recomputed from dense output."""
    launch, x, _, s = nominal
    phases = launch.fly(3.872, *x, dense=True)
    ae = launch.veh.s1.ae
    total = 0.0
    for name, sol in phases[:3]:
        f = lambda t: ae * atmosphere(sol.sol(t)[0] - RE)[1] / sol.sol(t)[4]
        total += quad(f, sol.t[0], sol.t[-1], limit=200, epsrel=1e-10)[0]
    assert s["press"] == pytest.approx(total, rel=1e-7)
