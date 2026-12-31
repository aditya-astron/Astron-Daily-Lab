# Astron Built this AP
# Project 138 | Orbital mechanics | Powered gravity assist: v-infinity matching and burn placement
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Run: python3 -m pytest -q

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import flyby as F

MU_MARS, R_MARS, SOI_MARS = F.PLANETS["mars"]
MU_VEN, R_VEN, SOI_VEN = F.PLANETS["venus"]


def rot_z(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def venus_vectors():
    vin = np.array([-3.10, 4.60, 1.20])
    s = F.unit(vin)
    n = F.unit(np.cross(vin, np.array([0.3, 0.2, 1.0])))
    t = np.radians(42.0)
    return vin, 6.20 * (np.cos(t) * s + np.sin(t) * np.cross(n, s))


def test_mars_max_turn_hand_calc():
    # e = 1 + 3596.19 * 25 / 42828.37 = 3.09920; 2 asin(1/e) = 37.648 deg
    e = F.ecc(R_MARS + 200.0, 5.0, MU_MARS)
    assert e == pytest.approx(1 + 3596.19 * 25 / 42828.37, rel=1e-12)
    assert np.degrees(F.max_unpowered_turn(R_MARS + 200.0, 5.0, MU_MARS)) == \
        pytest.approx(37.648, abs=5e-4)


def test_unpowered_symmetric_closed_form():
    # Equal speeds: rp = mu / v^2 (1 / sin(delta/2) - 1), no burn.
    v, delta = 4.0, np.radians(70.0)
    sol = F.periapsis_burn_solution(np.array([v, 0, 0]),
                                    rot_z(np.array([v, 0, 0]), delta), MU_VEN)
    assert sol["rp"] == pytest.approx(MU_VEN / v**2 * (1 / np.sin(delta / 2) - 1), rel=1e-12)
    assert sol["dv"] == pytest.approx(0.0, abs=1e-12)


def test_powered_solution_hits_turn_and_energy():
    vin, vout = venus_vectors()
    sol = F.periapsis_burn_solution(vin, vout, MU_VEN)
    assert F.turn_angle(sol["rp"], np.linalg.norm(vin), np.linalg.norm(vout), MU_VEN) == \
        pytest.approx(np.radians(42.0), abs=1e-12)
    for vp, vi in ((sol["vp_in"], vin), (sol["vp_out"], vout)):
        assert vp**2 / 2 - MU_VEN / sol["rp"] == pytest.approx(np.dot(vi, vi) / 2, rel=1e-12)
    # Oberth: the burn at periapsis is cheaper than the same |v_inf| change far away.
    assert sol["dv"] < np.linalg.norm(vout) - np.linalg.norm(vin)


def test_outgoing_asymptote_matches_analytic_along_orbit():
    vin, vout = venus_vectors()
    S, h = F.incoming_frame(vin, vout)
    rp = 12000.0
    _, _, P, Q = F.incoming_periapsis_state(vin, h, rp, MU_VEN)
    ref = None
    for nu in np.linspace(-1.5, 1.5, 7):
        r, v = F.state_on_hyperbola(P, Q, rp, np.linalg.norm(vin), MU_VEN, nu)
        a = F.outgoing_asymptote(r, v, MU_VEN)
        assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(vin), rel=1e-12)
        ref = a if ref is None else ref
        assert np.allclose(a, ref, atol=1e-12)
    # The incoming asymptote of the same hyperbola is the given v_inf_in.
    r, v = F.state_on_hyperbola(P, Q, rp, np.linalg.norm(vin), MU_VEN, -0.4)
    assert np.allclose(-F.outgoing_asymptote(r, -v, MU_VEN), vin, atol=1e-12)


def test_integration_reproduces_target_vectors():
    vin, vout = venus_vectors()
    sol = F.periapsis_burn_solution(vin, vout, MU_VEN)
    _, h = F.incoming_frame(vin, vout)
    r0, v0, _, _ = F.incoming_periapsis_state(vin, h, sol["rp"], MU_VEN)
    rb, vb, _ = F.propagate_to_radius(r0, v0, MU_VEN, SOI_VEN, direction=-1)
    assert np.linalg.norm(-F.outgoing_asymptote(rb, -vb, MU_VEN) - vin) < 1e-9
    va = v0 * sol["vp_out"] / sol["vp_in"]
    ra, vf, _ = F.propagate_to_radius(r0, va, MU_VEN, SOI_VEN)
    assert np.linalg.norm(F.outgoing_asymptote(ra, vf, MU_VEN) - vout) < 1e-9
    # Far out, the raw velocity itself converges on v_inf_out.
    ra, vf, _ = F.propagate_to_radius(r0, va, MU_VEN, 1e4 * SOI_VEN)
    assert np.linalg.norm(vf - vout) < 2e-3


def test_bplane_magnitude_is_h_over_vinf():
    vin, vout = venus_vectors()
    sol = F.periapsis_burn_solution(vin, vout, MU_VEN)
    _, h = F.incoming_frame(vin, vout)
    Bmag, BT, BR = F.bplane(vin, h, sol["rp"], MU_VEN)
    assert Bmag == pytest.approx(sol["rp"] * sol["vp_in"] / np.linalg.norm(vin), rel=1e-12)
    assert np.hypot(BT, BR) == pytest.approx(Bmag, rel=1e-12)


def test_impulse_at_periapsis_recovers_tangential_burn():
    vin, vout = venus_vectors()
    sol = F.periapsis_burn_solution(vin, vout, MU_VEN)
    _, h = F.incoming_frame(vin, vout)
    _, _, P, Q = F.incoming_periapsis_state(vin, h, sol["rp"], MU_VEN)
    dv, ok, _, _, roots = F.impulse_at(P, Q, sol["rp"], vin, MU_VEN, 0.0, vout, h)
    assert ok and len(roots) >= 1
    assert np.allclose(dv, sol["dv"] * Q, atol=1e-9)


def test_two_impulse_against_brute_force():
    vin, vout, delta, rp = 5.0, 4.0, np.radians(60.0), R_MARS + 200.0
    res = F.periapsis_plus_far_field(vin, vout, delta, MU_MARS, rp)
    vp = np.sqrt(vin**2 + 2 * MU_MARS / rp)
    best = np.inf
    for dv1 in np.linspace(-2.0, 2.0, 400001):
        v1 = np.sqrt((vp + dv1)**2 - 2 * MU_MARS / rp)
        t = F.half_turn(rp, vin, MU_MARS) + F.half_turn(rp, v1, MU_MARS)
        best = min(best, abs(dv1) + np.sqrt(v1**2 + vout**2 - 2 * v1 * vout * np.cos(delta - t)))
    assert res["dv"] == pytest.approx(best, abs=1e-8)
    assert res["dv"] <= best + 1e-12


@pytest.fixture(scope="module")
def mars_slowdown():
    vin = np.array([5.0, 0.0, 0.0])
    vout = 4.0 * np.array([np.cos(np.radians(60)), np.sin(np.radians(60)), 0.0])
    return vin, vout, F.constrained_flyby(vin, vout, MU_MARS, R_MARS + 200.0,
                                          SOI_MARS, n_scan=121)


def test_constrained_strategy_ordering(mars_slowdown):
    _, _, c = mars_slowdown
    assert c["delta"] > c["max_turn"]
    # Lone periapsis burn violates the floor; the scanned single burn beats
    # both the far-field fix and periapsis + far-field.
    assert c["rp_after_peri_burn"] < c["rp_min"]
    assert c["dv_opt"] < c["two_impulse"]["dv"] < c["dv_far"]
    assert c["dv_opt"] == pytest.approx(1.5004, abs=2e-4)


def test_constrained_best_burn_by_integration(mars_slowdown):
    vin, vout, c = mars_slowdown
    rp_min = c["rp_min"]
    r1, v1 = c["pos_opt"], c["vel_opt"] + c["dv_opt_vec"]

    def f(t, y):
        return np.concatenate([y[3:], -MU_MARS * y[:3] / np.linalg.norm(y[:3])**3])

    # Incoming leg from the SOI to the burn point, then outgoing to the SOI.
    rb, vb, tb = F.propagate_to_radius(c["pos_opt"], c["vel_opt"], MU_MARS, SOI_MARS, -1)
    assert np.linalg.norm(-F.outgoing_asymptote(rb, -vb, MU_MARS) - vin) < 1e-9
    ra, va, ta = F.propagate_to_radius(r1, v1, MU_MARS, SOI_MARS)
    assert np.linalg.norm(F.outgoing_asymptote(ra, va, MU_MARS) - vout) < 1e-9
    rmin = np.inf
    for y0, T in ((np.concatenate([rb, vb]), abs(tb)), (np.concatenate([r1, v1]), ta)):
        s = solve_ivp(f, (0, T), y0, method="DOP853", rtol=1e-12, atol=1e-9,
                      dense_output=True)
        tt = np.linspace(0, T, 200001)
        rmin = min(rmin, np.linalg.norm(s.sol(tt)[:3], axis=0).min())
    assert rmin >= rp_min * (1 - 1e-8)
