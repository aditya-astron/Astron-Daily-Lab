# Astron Built this AP
# Project 142 | Rocket propulsion and staging | Gridded ion thruster Isp selection for a power-limited cargo tug
# Author: Aditya (aditya-astron)
# Date: 2027-01-02 IST
#
# Run: python3 -m pytest -q test_ion.py

import math
import numpy as np
import pytest
from ion import (Thruster, Mission, sccm_to_kgs, sccm_to_amps, stuhlinger_payload,
                 stuhlinger_limit, doubles_thrust_factor, doubles_mass_factor,
                 E, M_XE)

YEAR = 3.15576e7


def test_sccm_conversion():
    # Standard value: 1 sccm of singly ionised gas is 71.7 mA equivalent.
    assert sccm_to_amps(1.0) == pytest.approx(0.07174, rel=1e-4)
    # NSTAR full power, 29.5 sccm total, quoted as 2.9 mg/s.
    assert sccm_to_kgs(29.5) * 1e6 == pytest.approx(2.88, abs=0.01)


def test_beam_velocity_hand():
    # v = sqrt(2 e V / M) at 1100 V for Xe: 2*1.602e-19*1100/2.180e-25 = 1.617e9
    v = Thruster().beam_velocity(1100.0)
    assert v == pytest.approx(40213.0, rel=2e-4)


def test_doubles_factors():
    assert doubles_thrust_factor(0.0) == 1.0
    assert doubles_mass_factor(0.0) == 1.0
    # All doubles: each ion has sqrt2 times the speed but counts as two charges.
    assert doubles_thrust_factor(1e12) == pytest.approx(1 / math.sqrt(2), rel=1e-9)
    assert doubles_mass_factor(1e12) == pytest.approx(0.5, rel=1e-9)


def test_nstar_full_power():
    op = Thruster().operate(1.76, 1100.0, sccm_to_kgs(29.5))
    assert op["thrust"] * 1e3 == pytest.approx(92.5, abs=1.5)     # 92-93 mN
    assert 3110 <= op["isp"] <= 3300
    assert 0.62 <= op["eta"] <= 0.66
    assert op["p_in"] == pytest.approx(2310.0, rel=0.02)


def test_efficiency_identity():
    # eta = T^2/(2 mdot P) must equal gamma^2 * (mass-weighted) beam power fraction.
    thr = Thruster()
    for vb in (400.0, 1100.0, 2500.0):
        op = thr.full(vb)
        ions = op["ib"] * M_XE / E * doubles_mass_factor(thr.r_dd)
        jet = 0.5 * op["mdot"] * op["c"] ** 2
        assert jet / op["p_in"] == pytest.approx(op["eta"], rel=1e-12)
        assert op["mdot"] == pytest.approx(ions / thr.eta_m, rel=1e-12)


def test_loss_velocity_form_exact():
    thr = Thruster(p_fixed=0.0)
    em, vl = thr.eta_max(), thr.loss_velocity()
    for vb in np.geomspace(100, 5000, 17):
        op = thr.operate(1.3, vb)
        assert op["eta"] == pytest.approx(em / (1 + (vl / op["c"]) ** 2), rel=1e-12)


def test_perveance_knee():
    thr = Thruster()
    knee = (thr.i_dis / thr.perveance) ** (2 / 3) * thr.r_min
    assert knee == pytest.approx(1280 * 0.70, rel=1e-12)
    assert thr.max_beam_current(0.5 * knee) == pytest.approx(1.76 * 0.5 ** 1.5, rel=1e-12)
    assert thr.max_beam_current(2 * knee) == 1.76


def test_stuhlinger_limit_classical():
    g, u = stuhlinger_limit()
    assert g == pytest.approx(0.805, abs=5e-4)
    assert u == pytest.approx(0.505, abs=5e-4)
    # Brute force on the payload function: at dv slightly below the limit a
    # positive payload exists, slightly above none does.
    us = np.linspace(0.2, 1.5, 20001)
    f_below = max(stuhlinger_payload(x, g - 1e-3, 1.0) for x in us)
    f_above = max(stuhlinger_payload(x, g + 1e-3, 1.0) for x in us)
    assert f_below > 0 > f_above


def test_mission_const_eta_matches_stuhlinger():
    m = Mission(1000.0, 5000.0, 2 * YEAR, 20e-3, k_tank=0.0)
    eta = 0.6
    vc = math.sqrt(2 * eta * m.t / m.alpha)
    for c in (15e3, 30e3, 60e3):
        r = m.size_const_eta(c, eta)
        assert r["mpl"] / m.m0 == pytest.approx(stuhlinger_payload(c, m.dv, vc), rel=1e-12)


def test_power_consistent_with_flow():
    # Continuous count: total power equals thrusters times per-thruster power,
    # and the propellant burned over t is the rocket-equation mass.
    thr = Thruster()
    m = Mission(3000.0, 7000.0, YEAR, 35e-3)
    for vb in (500.0, 1100.0, 2000.0):
        r = m.size(thr, vb, integer=False)
        op = thr.full(vb)
        assert r["power"] == pytest.approx(r["n"] * op["p_in"], rel=1e-12)
        assert r["n"] * op["mdot"] * m.t == pytest.approx(
            m.m0 * (1 - math.exp(-m.dv / op["c"])), rel=1e-12)


def test_integer_throttling_conserves_flow():
    thr = Thruster()
    m = Mission(3000.0, 7000.0, YEAR, 35e-3)
    r = m.size(thr, 700.0)
    op = thr.full(700.0)
    ib = op["ib"] * r["n_cont"] / r["n"]
    assert r["n"] * thr.operate(ib, 700.0)["mdot"] * m.t == pytest.approx(r["mp"], rel=1e-12)
    assert ib <= op["ib"] * (1 + 1e-12)


@pytest.mark.parametrize("kw", [dict(), dict(integer=False),
                                dict(integer=False, thruster_mass=False)])
def test_optimiser_against_dense_scan(kw):
    thr = Thruster()
    m = Mission(3000.0, 7000.0, YEAR, 35e-3)
    best = m.best(thr, **kw)
    scan = max(m.size(thr, v, **kw)["mpl"] for v in np.linspace(200, 6000, 60001))
    assert best["mpl"] >= scan - 1e-3


def test_optimum_shift_ordering():
    # Loss model and string mass both push the optimum Isp up.
    thr = Thruster()
    m = Mission(3000.0, 7000.0, YEAR, 35e-3)
    a = m.best_const_eta(thr.full(1100.0)["eta"])
    b = m.best(thr, integer=False, thruster_mass=False)
    c = m.best(thr, integer=False)
    assert a["isp"] < b["isp"] < c["isp"]
