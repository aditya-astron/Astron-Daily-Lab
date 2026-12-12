# Astron Built this AP
# Project 099 | Attitude control | Magnetic momentum unloading of reaction wheels in LEO
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""Checks for the unloading model. Run: python3 -m pytest -q"""
import numpy as np

import unloading as U

SSO = np.radians(97.79)


def test_average_closed_form_matches_quadrature():
    for d in (0.0, 28.5, 51.6, 97.8):
        for o in (0.0, 1.3):
            i = np.radians(d)
            assert np.allclose(U.avg_matrix_closed(i, o), U.avg_matrix_quad(i, o), atol=1e-13)


def test_polar_hand_values_and_field_energy():
    assert np.allclose(U.avg_matrix_closed(np.pi / 2), np.diag([11 / 8, 5 / 2, 9 / 8]), atol=1e-15)
    # <|B|^2> = 1 + 3 <sin^2 lat> = 1 + 1.5 sin^2 i, and tr Abar = 2 <|B|^2>
    for d in (10.0, 63.4, 97.8):
        i = np.radians(d)
        assert np.isclose(np.trace(U.avg_matrix_closed(i)), 2 * (1 + 1.5 * np.sin(i) ** 2))


def test_equatorial_orbit_cannot_unload_orbit_normal():
    lam, V = np.linalg.eigh(U.avg_matrix_closed(0.0))
    assert abs(lam[0]) < 1e-15 and abs(abs(V[2, 0]) - 1) < 1e-12


def test_high_gain_coefficient_polar_closed_form():
    # G = <(x+2)^2/x^3>, x = 1 + 3 sin^2 u  ->  1/2 + 4(5/16) + 4(59/256) = 171/64
    assert abs(U.high_gain_coefficient(np.pi / 2) - 171 / 64) < 1e-12


def test_floquet_limits():
    lam_min = np.linalg.eigvalsh(U.avg_matrix_closed(SSO))[0]
    eps = 0.003
    assert abs(U.floquet_rates(eps, SSO)[0] / (eps * lam_min) - 1) < 2e-3
    eps = 50.0
    G = U.high_gain_coefficient(SSO)
    assert abs(U.floquet_rates(eps, SSO)[0] / (G / eps) - 1) < 3e-3


def test_monodromy_determinant_liouville():
    # det Phi = exp(-eps * int tr S du) = exp(-eps * 2 pi * 2 <|B|^2>)
    eps = 0.4
    det = np.linalg.det(U.monodromy(eps, SSO))
    expect = np.exp(-eps * 2 * np.pi * 2 * (1 + 1.5 * np.sin(SSO) ** 2))
    assert abs(det / expect - 1) < 1e-8


def test_magnus_converges_fourth_order():
    ref = U.monodromy(2.0, SSO, steps=4000)
    e1 = np.abs(U.monodromy(2.0, SSO, steps=100) - ref).max()
    e2 = np.abs(U.monodromy(2.0, SSO, steps=200) - ref).max()
    assert 3.6 < np.log2(e1 / e2) < 4.4


def test_periodic_steady_state_closes_and_approaches_average():
    tau = np.array([1.0, -0.5, 0.8])
    Ab = U.avg_matrix_closed(SSO)
    errs = []
    for eps in (0.01, 0.02):
        u, h = U.periodic_steady_state(eps, SSO, tau)
        assert np.abs(h[:, -1] - h[:, 0]).max() < 1e-7 * np.abs(h).max()
        pred = np.linalg.solve(eps * Ab, tau)
        errs.append(np.linalg.norm(U.orbit_mean(u, h) - pred) / np.linalg.norm(pred))
    assert errs[0] < 6e-3 and 1.8 < errs[1] / errs[0] < 2.2   # O(eps)


def test_control_torque_perpendicular_to_field_and_saturation():
    sc = U.Spacecraft(600e3, SSO, 0.0, np.eye(3), np.zeros(3), k=1e8, m_max=5.0)
    B = sc.field(1234.0)
    m = sc.dipole(np.array([0.05, -0.02, 0.01]), B)
    assert abs(np.max(np.abs(m)) - 5.0) < 1e-12
    assert abs(np.dot(np.cross(m, B), B)) < 1e-12 * np.linalg.norm(B) ** 2


def test_gravity_gradient_mean_and_uncontrolled_growth():
    J = np.array([[12.0, 0.4, -0.3], [0.4, 15.0, 0.2], [-0.3, 0.2, 9.0]])
    sc = U.Spacecraft(600e3, SSO, 0.0, J, [3e-6, -2e-6, 1e-6], k=0.0, m_max=5.0)
    T = 2 * np.pi / sc.n
    t, h, _ = sc.simulate(np.zeros(3), 5 * T, n_out=6, control=False)
    mean = 1.5 * sc.n ** 2 * (np.cross(sc.p, J @ sc.p) + np.cross(sc.q, J @ sc.q)) + sc.tau_solar
    assert np.allclose(h[:, -1], mean * 5 * T, rtol=1e-7, atol=1e-12)
