# Astron Built this AP
# Project 083 | Orbital mechanics | LEO drag decay and orbit lifetime
# Author: Aditya (aditya-astron)
# Date: 2026-12-06 IST
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from decay import (MU, RE, H0, density, circular_lifetime, circular_lifetime_quad,
                   per_rev_quad, per_rev_king_hele, propagate_averaged,
                   rotation_factor, elements_to_state, state_to_ae)

B = 0.022


def test_table_is_nearly_continuous():
    # each layer's exponential should land on the next base density
    for h in H0[1:]:
        assert density(h - 1e-3) == pytest.approx(density(h), rel=0.02)


def test_dawson_matches_trapezoid():
    for h in (200e3, 350e3, 600e3):
        assert circular_lifetime(h, B) == pytest.approx(circular_lifetime_quad(h, B), rel=1e-8)


def test_lifetime_scales_with_inverse_b():
    assert circular_lifetime(400e3, B / 3) == pytest.approx(3 * circular_lifetime(400e3, B), rel=1e-12)


def test_single_layer_hand_formula():
    # 300 -> 250 km lies in one layer; freezing sqrt(a) at mid-band is good to ~1e-3
    H, r = 45.546e3, 7.248e-11
    hand = H * (np.exp(50e3 / H) - 1) / (B * r * np.sqrt(MU * (RE + 275e3)))
    assert circular_lifetime(300e3, B, 250e3) == pytest.approx(hand, rel=2e-3)


def test_circular_per_rev_and_no_e_change():
    a = RE + 400e3
    da, de = per_rev_quad(a, 0.0, B)
    assert da == pytest.approx(-2 * np.pi * B * a * a * density(400e3), rel=1e-12)
    assert abs(de) < 1e-20


def test_king_hele_series_converges_in_pure_exponential(monkeypatch):
    # put the series and the quadrature on the same single-layer atmosphere
    import decay
    hp, H = 350e3, 60e3
    rp = RE + hp
    rho_p = density(hp)
    f = lambda h: rho_p * np.exp(-(np.asarray(h, float) - hp) / H)
    monkeypatch.setattr(decay, "density", f)
    monkeypatch.setattr(decay, "scale_height", lambda h: H)
    for e, tol in [(0.001, 1e-9), (0.01, 1e-6), (0.05, 2e-4)]:
        a = rp / (1 - e)
        dq = per_rev_quad(a, e, B, rho_fn=f)
        dk = per_rev_king_hele(a, e, B)
        assert dk[0] == pytest.approx(dq[0], rel=tol)
        assert dk[1] == pytest.approx(dq[1], rel=50 * tol)


def test_per_rev_matches_one_revolution_of_cartesian():
    # start at perigee, integrate exactly one osculating period with drag
    hp, ha = 250e3, 600e3
    rp, ra = RE + hp, RE + ha
    a, e = (rp + ra) / 2, (ra - rp) / (ra + rp)
    r0, v0 = elements_to_state(a, e, 0.3)

    def rhs(t, y):
        r, v = y[:3], y[3:]
        rn = np.linalg.norm(r)
        return np.concatenate((v, -MU * r / rn**3 - 0.5 * B * density(rn - RE) * np.linalg.norm(v) * v))
    T = 2 * np.pi * np.sqrt(a**3 / MU)
    s = solve_ivp(rhs, [0, T], np.concatenate((r0, v0)), method="DOP853", rtol=1e-12, atol=1e-7)
    a1, e1 = state_to_ae(s.y[:3, -1], s.y[3:, -1])
    da, de = per_rev_quad(a, e, B)
    assert a1 - a == pytest.approx(da, rel=2e-3)
    assert e1 - e == pytest.approx(de, rel=2e-3)


def test_averaged_ode_reproduces_closed_form():
    t, a, e = propagate_averaged(350e3, 350e3, B)
    assert t[-1] == pytest.approx(circular_lifetime(350e3, B), rel=1e-6)


def test_rotation_factor_direction():
    a = RE + 400e3
    assert rotation_factor(a, 0.0) < rotation_factor(a, np.radians(51.6)) < 1.0
    assert rotation_factor(a, np.radians(90.0)) == pytest.approx(1.0)
    assert rotation_factor(a, np.radians(98.0)) > 1.0


def test_elements_round_trip():
    a, e = RE + 500e3, 0.03
    r, v = elements_to_state(a, e, 1.1, 0.4, 2.0, 1.7)
    a2, e2 = state_to_ae(r, v)
    assert a2 == pytest.approx(a, rel=1e-12) and e2 == pytest.approx(e, rel=1e-10)
