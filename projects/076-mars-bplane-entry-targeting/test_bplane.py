# Astron Built this AP
# Project 076 | Navigation / Orbital mechanics | Mars approach B-plane targeting for an entry corridor
# Author: Aditya (aditya-astron)
# Date: 2026-12-02 IST
import numpy as np
import pytest

import bplane as bp
import targeting as tg

VINF = bp.vinf_vector(3.0, np.radians(140), np.radians(-20))
R_EI = bp.R_EQ + 125.0
GAMMA = np.radians(-15.5)
INC = np.radians(40.0)


# ---------------------------------------------------------- B-plane geometry

@pytest.mark.parametrize("bt, br", [(3000, 5000), (-4000, 2000), (6529, -100), (-50, -9000)])
@pytest.mark.parametrize("r0", [1.0e4, 1.0e5, 5.0e5])
def test_bplane_round_trip(bt, br, r0):
    r, v = bp.bplane_to_state(VINF, bt, br, r0)
    assert np.linalg.norm(r) == pytest.approx(r0, rel=1e-13)
    assert r @ v < 0                         # incoming leg
    out = bp.state_to_bplane(r, v)
    assert out["BT"] == pytest.approx(bt, abs=1e-8)
    assert out["BR"] == pytest.approx(br, abs=1e-8)
    assert np.allclose(out["vinf"], VINF, atol=1e-13)


def test_bplane_frame_is_right_handed_with_t_in_equator():
    s, t, r = bp.bplane_frame(VINF)
    M = np.array([s, t, r])
    assert np.allclose(M @ M.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(M) == pytest.approx(1.0)
    assert t[2] == pytest.approx(0.0, abs=1e-15)


def test_b_magnitude_identities():
    r, v = bp.bplane_to_state(VINF, 2500.0, 4100.0, 2e5)
    out = bp.state_to_bplane(r, v)
    b = np.hypot(2500.0, 4100.0)
    a = bp.MU / 9.0
    assert b == pytest.approx(a * np.sqrt(out["e"] ** 2 - 1), rel=1e-12)
    assert np.linalg.norm(np.cross(r, v)) == pytest.approx(b * 3.0, rel=1e-12)
    # periapsis on the side B points to
    h, e_vec, _ = bp.conic_elements(r, v)
    assert e_vec @ out["B"] > 0
    assert bp.periapsis_radius(3.0, b) == pytest.approx(a * (out["e"] - 1), rel=1e-12)


# --------------------------------------------------------- entry closed forms

def test_entry_numbers_by_hand():
    # v_EI^2 = 9 + 2*42828.37/3521.19 = 33.3262 ; |B| = 3521.19 * 5.77289 * cos 15.5 / 3
    v_ei = np.sqrt(9 + 2 * 42828.37 / 3521.19)
    assert bp.entry_speed(3.0, R_EI) == pytest.approx(5.77287, abs=2e-5)
    assert bp.b_for_entry_angle(3.0, R_EI, GAMMA) == pytest.approx(
        3521.19 * v_ei * 0.963630453 / 3, rel=1e-8)
    assert bp.b_for_entry_angle(3.0, R_EI, GAMMA) == pytest.approx(6529.4, abs=0.1)
    km_per_deg = abs(1 / bp.dgamma_db(3.0, R_EI, GAMMA)) * np.pi / 180
    assert km_per_deg == pytest.approx(31.60, abs=0.01)


def test_dgamma_db_matches_finite_difference():
    b = bp.b_for_entry_angle(3.0, R_EI, GAMMA)
    h = 1e-3
    fd = (bp.entry_angle_for_b(3.0, R_EI, b + h) - bp.entry_angle_for_b(3.0, R_EI, b - h)) / (2 * h)
    assert fd == pytest.approx(bp.dgamma_db(3.0, R_EI, GAMMA), rel=1e-7)
    assert bp.entry_angle_for_b(3.0, R_EI, b) == pytest.approx(GAMMA, abs=1e-14)
    assert np.isnan(bp.entry_angle_for_b(3.0, R_EI, 1.01 * bp.b_for_entry_angle(3.0, R_EI, 0.0)))


def test_two_body_propagation_reproduces_closed_forms():
    aim = tg.conic_aim(VINF, R_EI, GAMMA, INC)
    ap = tg.Approach(VINF, 5e5, R_EI, j2=False)
    en = ap.fly(*aim)
    assert en["gamma"] == pytest.approx(GAMMA, abs=1e-9)
    assert en["inc"] == pytest.approx(INC, abs=1e-11)
    assert en["v"] == pytest.approx(bp.entry_speed(3.0, R_EI), rel=1e-9)
    a = bp.MU / 9.0
    e = np.sqrt(1 + (np.linalg.norm(aim) / a) ** 2)
    tof = bp.time_from_periapsis(5e5, e, a) - bp.time_from_periapsis(R_EI, e, a)
    assert en["tof"] == pytest.approx(tof, rel=1e-10)


@pytest.mark.parametrize("inc_deg", [20.0, 40.0, 75.0, 120.0, 160.0])
@pytest.mark.parametrize("branch", [+1, -1])
def test_inclination_formula(inc_deg, branch):
    th = bp.theta_for_inclination(VINF, np.radians(inc_deg), branch)
    b = 6000.0
    r, v = bp.bplane_to_state(VINF, b * np.cos(th), b * np.sin(th), 1e5)
    h = np.cross(r, v)
    assert np.degrees(np.arccos(h[2] / np.linalg.norm(h))) == pytest.approx(inc_deg, abs=1e-10)


def test_unreachable_inclination_raises():
    with pytest.raises(ValueError):
        bp.theta_for_inclination(VINF, np.radians(15.0))   # |dec| = 20 deg


def test_flyby_turn_angle():
    rp = bp.R_EQ + 300.0
    b = np.sqrt(rp ** 2 + 2 * bp.MU * rp / 9.0)
    r0, v0 = bp.bplane_to_state(VINF, b, 0.0, 2e5)
    a = bp.MU / 9.0
    e = 1 + rp / a
    t_peri = bp.time_from_periapsis(2e5, e, a)
    r1, v1 = tg.propagate(r0, v0, 2 * t_peri)
    assert np.linalg.norm(r1) == pytest.approx(2e5, rel=1e-8)   # symmetric exit
    out = bp.state_to_bplane(r1, v1)
    turn = np.arccos(bp.unit(out["vinf_out"]) @ bp.unit(VINF))
    assert turn == pytest.approx(2 * np.arcsin(1 / e), abs=1e-10)
    assert np.linalg.norm(out["vinf_out"]) == pytest.approx(3.0, rel=1e-9)


# --------------------------------------------------------------- force model

def test_j2_acceleration_is_gradient_of_potential():
    def U(r):
        rn = np.linalg.norm(r)
        s = r[2] / rn
        return bp.MU / rn * (1 - bp.J2 * (bp.R_EQ / rn) ** 2 * (1.5 * s * s - 0.5))
    r = np.array([2100.0, -3300.0, 1800.0])
    h = 1e-3
    g = np.array([(U(r + h * e) - U(r - h * e)) / (2 * h) for e in np.eye(3)])
    assert np.allclose(bp.accel(0.0, r, j2=True), g, rtol=1e-8, atol=0)


def test_energy_conserved_under_j2():
    r0, v0 = bp.bplane_to_state(VINF, 4000.0, 3000.0, 5e4)
    def energy(r, v):
        rn = np.linalg.norm(r)
        s = r[2] / rn
        return v @ v / 2 - bp.MU / rn * (1 - bp.J2 * (bp.R_EQ / rn) ** 2 * (1.5 * s * s - 0.5))
    r1, v1 = tg.propagate(r0, v0, 30000.0, j2=True)
    assert energy(r1, v1) == pytest.approx(energy(r0, v0), rel=1e-9)


def test_sun_tide_matches_quadrupole_limit():
    r = np.array([3e5, -2e5, 1e5])
    a_tide = bp.accel(0.0, r, j2=False, sun_lon0=0.4) + bp.MU * r / np.linalg.norm(r) ** 3
    s = bp.sun_position(0.0, 0.4)
    sh, d = bp.unit(s), np.linalg.norm(s)
    quad = bp.MU_SUN / d ** 3 * (3 * (r @ sh) * sh - r)
    # next term is O(r/d) ~ 2e-3
    assert np.allclose(a_tide, quad, rtol=0, atol=5e-3 * np.linalg.norm(quad))


# ---------------------------------------------------------------- targeting

def test_newton_targeting_full_force():
    aim0 = tg.conic_aim(VINF, R_EI, GAMMA, INC)
    ap = tg.Approach(VINF, 5e5, R_EI, j2=True, sun_lon0=np.radians(40))
    aim, hist = ap.solve(aim0, GAMMA, INC)
    en = ap.fly(*aim)
    assert en["gamma"] == pytest.approx(GAMMA, abs=1e-11)
    assert en["inc"] == pytest.approx(INC, abs=1e-11)
    assert len(hist) <= 6
    assert hist[0] > 1e-3                     # the conic aim really misses
    assert np.linalg.norm(aim - aim0) > 10.0


def test_j2_only_shift_is_small():
    aim0 = tg.conic_aim(VINF, R_EI, GAMMA, INC)
    ap = tg.Approach(VINF, 5e5, R_EI, j2=True)
    aim, _ = ap.solve(aim0, GAMMA, INC)
    assert 0.5 < np.linalg.norm(aim - aim0) < 10.0


def test_full_force_jacobian_close_to_conic_gradient():
    aim0 = tg.conic_aim(VINF, R_EI, GAMMA, INC)
    ap = tg.Approach(VINF, 5e5, R_EI, j2=True, sun_lon0=np.radians(40))
    aim, _ = ap.solve(aim0, GAMMA, INC)
    J = ap.jacobian(aim)
    g = bp.dgamma_db(3.0, R_EI, GAMMA) * aim0 / np.linalg.norm(aim0)
    assert np.allclose(J[0], g, rtol=5e-3)


def test_monte_carlo_matches_linear_sigma():
    aim0 = tg.conic_aim(VINF, R_EI, GAMMA, INC)
    P = np.array([[9.0, 2.0], [2.0, 4.0]])
    g = bp.dgamma_db(3.0, R_EI, GAMMA) * aim0 / np.linalg.norm(aim0)
    sig = np.sqrt(g @ P @ g)
    rng = np.random.default_rng(1)
    dB = rng.multivariate_normal([0, 0], P, 200_000)
    gam = bp.entry_angle_for_b(3.0, R_EI, np.linalg.norm(aim0 + dB, axis=1))
    assert gam.std() == pytest.approx(sig, rel=0.01)
    assert gam.mean() == pytest.approx(GAMMA, abs=0.01 * sig)
