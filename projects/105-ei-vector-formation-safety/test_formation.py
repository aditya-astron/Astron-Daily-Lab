# Astron Built this AP
# Project 105 | Orbital mechanics | E/I-vector separation for passively safe formation flying under J2
# Author: Aditya (aditya-astron)
# Date: 2026-12-14 IST
"""Checks: closed form vs search and hand values, element round trips,
linear RTN map vs exact Kepler, J2 rates vs hand numbers and propagation."""

import numpy as np
import formation as f

A = f.RE + 700e3
INC = np.radians(98.19)
CHIEF = np.array([A, 0.001, INC, 0.5, 1.2, 0.3])


def test_closed_form_matches_search():
    rng = np.random.default_rng(1)
    for _ in range(40):
        de, di = rng.uniform(-500, 500, (2, 2)) / A
        assert abs(f.dmin_rn(A, de, di) - f.dmin_rn_bruteforce(A, de, di)) < 1e-5


def test_hand_values():
    d = 300.0 / A
    assert np.isclose(f.dmin_rn(A, [0, d], [0, d]), 300.0)          # circle of radius a*d
    assert f.dmin_rn(A, [d, 0], [0, d]) < 1e-9                       # perpendicular: unsafe
    # unequal parallel: ellipse with semi-axes a|de|, a|di| -> min is the smaller one
    assert np.isclose(f.dmin_rn(A, [0, 2 * d], [0, d]), 300.0)
    for D in np.radians([10, 37, 62.73, 120]):
        de = d * np.array([np.cos(D), np.sin(D)])
        assert np.isclose(f.dmin_rn(A, de, [d, 0]), 300 * np.sqrt(1 - abs(np.sin(D))))


def test_round_trips():
    r, v = f.oe_to_rv(CHIEF)
    back = f.rv_to_oe(r, v)
    assert abs(back[0] - CHIEF[0]) < 1e-6                       # metres
    assert np.allclose(back[1:], CHIEF[1:], rtol=0, atol=1e-12)  # e and angles
    roe = np.array([1e-6, -2e-5, 3e-5, 4e-5, -1e-5, 4e-5])
    assert np.allclose(f.oe_to_roe(CHIEF, f.roe_to_oe(CHIEF, roe)), roe, atol=1e-15)


def test_linear_map_vs_kepler():
    roe = np.array([0.0, 5e-5, -2e-5, 4e-5, 1e-5, 3e-5])   # 100-350 m scale
    od = f.roe_to_oe(CHIEF, roe)
    P = 2 * np.pi * np.sqrt(A**3 / f.MU)
    t = np.linspace(0, P, 50)
    (rc, vc), (rd, _) = f.keplerian_pair(CHIEF, od, t)
    truth = f.rtn_relative(rc, vc, rd)
    # chief mean argument of latitude drives the linear model
    u = CHIEF[4] + CHIEF[5] + 2 * np.pi * t / P
    lin = np.array([f.roe_to_rtn(A, roe, uk) for uk in u])
    # errors are O(e_c * rho) + O(rho^2 / a): well under a metre here
    assert np.max(np.abs(truth - lin)) < 1.0


def test_j2_rates_hand_values():
    # sun-synchronous: node advances 360 deg per tropical year
    assert abs(np.degrees(f.nodal_rate(A, INC)) * 86400 * 365.2422 - 360) < 1.0
    n = np.sqrt(f.MU / A**3)
    hand = 0.75 * n * f.J2 * (f.RE / A) ** 2 * (5 * np.cos(INC) ** 2 - 1)
    assert np.isclose(f.apsidal_rate(A, INC), hand)
    assert -3.12 < np.degrees(hand) * 86400 < -3.10


def test_days_to_threshold():
    # sqrt(1 - sin D) = 1/3 -> sin D = 8/9
    D = np.arcsin(8 / 9)
    expect = D / abs(f.apsidal_rate(A, INC)) / 86400
    assert np.isclose(f.days_to_threshold(A, 300 / A, 100.0, INC), expect)
    assert 20.0 < expect < 20.4


def test_propagated_de_rotation():
    d = 300 / A
    roe = np.array([0, 0, 0, d, 0, d])
    P = 2 * np.pi * np.sqrt(A**3 / f.MU)
    t = np.arange(0, 3 * 86400, P / 40)
    rc, vc = f.propagate_j2(CHIEF, t)
    rd, vd = f.propagate_j2(f.roe_to_oe(CHIEF, roe), t)
    roes = np.array([f.oe_to_roe(f.rv_to_oe(rc[k], vc[k]), f.rv_to_oe(rd[k], vd[k]))
                     for k in range(len(t))])
    orbit = np.floor(t / P).astype(int)
    m = np.array([roes[orbit == j].mean(0) for j in range(orbit.max())])
    tm = np.array([t[orbit == j].mean() for j in range(orbit.max())])
    rate = np.polyfit(tm, np.unwrap(np.arctan2(m[:, 3], m[:, 2])), 1)[0]
    assert abs(rate / f.apsidal_rate(A, INC) - 1) < 0.02
    # dix = 0 means no differential nodal drift: di_y stays put to < 1 m
    assert abs(m[-1, 5] - m[0, 5]) * A < 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
