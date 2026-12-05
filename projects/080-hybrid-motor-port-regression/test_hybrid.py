# Astron Built this AP
# Project 080 | Rocket propulsion | Hybrid motor port regression and O/F shift
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
import numpy as np
import pytest

from hybrid import Grain, length_for_of, mdot_fuel_closed, r0_for_burnout, r_closed

A, N, RHO, MOX = 5.6e-5, 0.62, 920.0, 1.2
const = lambda m: (lambda t: m)


def test_closed_form_hand_values_n_half():
    # n = 1/2: R^2 - R0^2 = 2 a sqrt(mdot/pi) t, fuel flow constant in time
    a, R0, m, t = 1.0e-4, 0.02, 1.0, 10.0
    R = r_closed(t, R0, m, a, 0.5)
    assert R ** 2 - R0 ** 2 == pytest.approx(2 * a * np.sqrt(m / np.pi) * t, rel=1e-13)
    f0 = mdot_fuel_closed(R0, 0.4, 920.0, m, a, 0.5)
    f1 = mdot_fuel_closed(R, 0.4, 920.0, m, a, 0.5)
    assert f0 == pytest.approx(f1, rel=1e-13)
    # 2 rho L a sqrt(pi m) by hand
    assert f0 == pytest.approx(2 * 920.0 * 0.4 * a * np.sqrt(np.pi * m), rel=1e-13)


def test_r0_and_length_invert_closed_form():
    R0 = r0_for_burnout(0.05, 12.0, MOX, A, N)
    assert r_closed(12.0, R0, MOX, A, N) == pytest.approx(0.05, rel=1e-14)
    L = length_for_of(R0, 0.05, 12.0, MOX, RHO, 7.0)
    assert MOX * 12.0 / (RHO * np.pi * (0.05 ** 2 - R0 ** 2) * L) == pytest.approx(7.0, rel=1e-14)
    with pytest.raises(ValueError):
        r0_for_burnout(0.01, 12.0, MOX, A, N)


def test_rk4_matches_closed_form_ox_law():
    g = Grain(0.03, 0.4, 1.0, RHO, A, N, "ox", 11)
    res = g.burn(const(MOX), 12.0, 0.01)
    assert np.allclose(res["R"], r_closed(12.0, 0.03, MOX, A, N), rtol=1e-11, atol=0)
    # O/F history follows R^(2n-1)
    R_t = r_closed(res["t"], 0.03, MOX, A, N)
    of_cf = MOX / mdot_fuel_closed(R_t, 0.4, RHO, MOX, A, N)
    assert np.allclose(res["of"], of_cf, rtol=1e-10)


def test_total_law_reduces_to_ox_law_with_negligible_fuel_density():
    rho = 1e-9
    a = Grain(0.03, 0.4, 1.0, rho, A, N, "total", 21).burn(const(MOX), 6.0, 0.01)
    assert np.allclose(a["R"], r_closed(6.0, 0.03, MOX, A, N), rtol=1e-10)


def test_head_end_follows_closed_form_under_total_law():
    g = Grain(0.03, 0.45, 1.0, RHO, A, N, "total", 41)
    res = g.burn(const(MOX), 12.0, 0.01)
    assert res["R"][0] == pytest.approx(r_closed(12.0, 0.03, MOX, A, N), rel=1e-12)
    # fuel added upstream makes every downstream station regress faster
    assert np.all(np.diff(res["R"]) > 0)


def test_mass_balance_integrated_vs_geometric():
    for law in ("ox", "total"):
        g = Grain(0.03, 0.45, 1.0, RHO, A, N, law, 41)
        res = g.burn(const(MOX), 8.0, 0.01)
        assert res["fuel_integrated"] == pytest.approx(res["fuel_geometric"], rel=1e-9)


def test_mass_balance_survives_burnthrough_clipping():
    R0 = r0_for_burnout(0.05, 12.0, MOX, A, N)
    g = Grain(R0, 0.45, 0.05, RHO, A, N, "total", 41)
    res = g.burn(const(MOX), 12.0, 0.004)
    assert res["t_burnthrough"] < 12.0
    assert res["fuel_integrated"] == pytest.approx(res["fuel_geometric"], rel=1e-7)
    # whole web gone, so the consumed mass is the loaded mass
    assert res["fuel_geometric"] == pytest.approx(res["fuel_loaded"], rel=1e-12)


def test_spatial_convergence_is_second_order():
    # fuel flow at ignition; trapezoid march error should fall ~4x per halving
    vals = []
    for nx in (6, 11, 21, 41, 81):
        g = Grain(0.02, 0.6, 1.0, RHO, 3e-4, N, "total", nx)
        vals.append(g._rate(np.full(nx, 0.02), MOX, True)[1])
    ref = Grain(0.02, 0.6, 1.0, RHO, 3e-4, N, "total", 1281)
    fref = ref._rate(np.full(1281, 0.02), MOX, True)[1]
    err = np.abs(np.array(vals) - fref)
    order = np.log2(err[:-1] / err[1:])
    assert np.all(order > 1.9) and np.all(order < 2.1)


def test_uniform_burnout_profile_round_trip():
    R0 = r0_for_burnout(0.05, 12.0, MOX, A, N)
    g = Grain(R0, 0.43, 0.05, RHO, A, N, "total", 41)
    P = g.uniform_burnout_profile(const(MOX), 12.0, 0.004)
    assert P[0] == pytest.approx(R0, rel=1e-12)
    assert np.all(np.diff(P) < 0)          # aft end starts narrower
    free = Grain(R0, 0.43, 1.0, RHO, A, N, "total", 41).burn(const(MOX), 12.0, 0.004, R_init=P)
    assert np.max(np.abs(free["R"] - 0.05)) < 1e-11


def test_throttle_sqrt_rule_n_half():
    a, R0, L = 1e-4, 0.03, 0.4
    ofs = []
    for m in (1.2, 0.84, 0.6):
        g = Grain(R0, L, 1.0, RHO, a, 0.5, "ox", 21)
        ofs.append(m / g._rate(np.full(21, R0), m, True)[1])
    assert ofs[1] / ofs[0] == pytest.approx(np.sqrt(0.7), rel=1e-12)
    assert ofs[2] / ofs[0] == pytest.approx(np.sqrt(0.5), rel=1e-12)


def test_stop_at_burnthrough_leaves_sliver():
    R0 = r0_for_burnout(0.05, 12.0, MOX, A, N)
    g = Grain(R0, 0.45, 0.05, RHO, A, N, "total", 41)
    res = g.burn(const(MOX), 12.0, 0.004, stop_at_burnthrough=True)
    assert res["t_end"] == pytest.approx(res["t_burnthrough"])
    assert np.max(res["R"]) == pytest.approx(0.05, abs=1e-12)
    assert 0 < 1 - res["fuel_geometric"] / res["fuel_loaded"] < 0.1
    assert res["ox_total"] == pytest.approx(MOX * res["t_end"], rel=1e-12)
