# Astron Built this AP
# Project 100 | Rocket propulsion | Combustion chamber acoustic modes, temperature stratification and injector baffles
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""Run: python3 -m pytest -q test_chamber_modes.py"""
import numpy as np
import pytest

import chamber_modes as C


def test_bessel_derivative_zeros_match_tables():
    # Abramowitz & Stegun table 9.5
    assert C.jnp_zero(1, 1) == pytest.approx(1.841183781, abs=1e-9)
    assert C.jnp_zero(2, 1) == pytest.approx(3.054236928, abs=1e-9)
    assert C.jnp_zero(0, 1) == pytest.approx(3.831705970, abs=1e-9)
    assert C.jnp_zero(1, 2) == pytest.approx(5.331442774, abs=1e-9)


def test_cylinder_frequencies_by_hand():
    # 1L = c/2L, 1T = 1.8412 c/(2 pi R)
    assert C.cylinder_freq(0, 0, 1, 0.15, 0.35, 1250) == pytest.approx(1250 / 0.7)
    assert C.cylinder_freq(1, 1, 0, 0.15, 0.35, 1250) == pytest.approx(
        1.841183781 * 1250 / (2 * np.pi * 0.15), rel=1e-9)


def test_operator_symmetric_and_conservative():
    g = C.Grid3(0.1, 0.2, 5, 12, 6)
    K, M = C.assemble_3d(g, lambda z: 1 + z, n_blades=3, Lb=g.dz * 3)
    Kd = K.toarray()
    assert np.abs(Kd - Kd.T).max() < 1e-12 * np.abs(Kd).max()
    assert np.abs(Kd.sum(axis=1)).max() < 1e-12 * np.abs(Kd).max()   # constant is a null mode
    assert M.diagonal().sum() == pytest.approx(np.pi * 0.1**2 * 0.2)


def test_rz_second_order_against_bessel():
    a = C.jnp_zero(1, 1)
    e = []
    for N in (16, 32):
        K, M = C.assemble_rz(1.0, 1.0, N, N, 1.0)
        lam, _ = C.lowest_modes(K, M, 2)
        e.append(abs(np.sqrt(lam[0]) - a))
    assert 3.7 < e[0] / e[1] < 4.3


def test_3d_equals_2d_with_discrete_theta():
    g = C.Grid3(1.0, 1.0, 6, 8, 5)
    lam3, _ = C.lowest_modes(*C.assemble_3d(g), 10)
    pool = []
    for m in range(5):
        m2 = (2 - 2 * np.cos(m * g.dth)) / g.dth**2
        l2, _ = C.lowest_modes(*C.assemble_rz(1.0, 1.0, 6, 5, m2), 6)
        pool += list(l2) * (1 if m in (0, 4) else 2)
    assert np.allclose(lam3, np.sort(pool)[:10], atol=1e-10)


def test_full_length_blades_give_sector_modes():
    # three blades -> 120 deg sectors -> J'_{3/2}
    g = C.Grid3(1.0, 1.0, 32, 48, 1)
    lam, _ = C.lowest_modes(*C.assemble_3d(g, n_blades=3, Lb=1.0), 4)
    assert np.all(lam[:3] < 1e-8)                 # three sealed sectors
    assert np.sqrt(lam[3]) == pytest.approx(C.jnp_zero(1.5, 1), abs=4e-3)


def test_linear_temperature_exact_shooting_and_fv_agree():
    prof = C.Profile(600.0, 1200.0, 0.3)
    ex = C.longitudinal_exact(prof, 0.3, 100, 40000)[:2]
    sh = C.axial_shooting(prof, 0.3, 0.0, 100, 40000)[:2]
    lam, _, _ = C.axial_fv(prof, 0.3, 0.0, 600, 3)
    assert np.allclose(sh, ex, rtol=1e-10)
    assert np.allclose(np.sqrt(lam[1:3]), ex, rtol=1e-5)
    # uniform limit: profile with c0 = c1 has no Bessel form; FV must give c/2L
    lam, _, _ = C.axial_fv(C.Profile(1200.0, 1200.0, 0.0), 0.3, 0.0, 300, 2)
    assert np.sqrt(lam[1]) / (2 * np.pi) == pytest.approx(2000.0, rel=1e-4)


def test_cold_face_lowers_and_traps_1T():
    kT = C.jnp_zero(1, 1) / 0.15
    lam0, _, _ = C.axial_fv(C.Profile(1250, 1250, 0.0), 0.35, kT, 700, 1)
    lam1, v, _ = C.axial_fv(C.Profile(625, 1250, 0.1), 0.35, kT, 700, 1)
    assert np.sqrt(lam0[0]) == pytest.approx(kT * 1250, rel=1e-9)
    assert np.sqrt(lam1[0]) < 0.95 * np.sqrt(lam0[0])
    Z = np.abs(v[:, 0])
    assert Z[0] == Z.max() and Z[-1] < 0.5 * Z[0]


def test_face_velocity_metric_and_short_baffle_shift():
    g = C.Grid3(0.15, 0.35, 10, 24, 28)
    c2 = lambda z: 1250.0**2 + 0 * z
    K, M = C.assemble_3d(g, c2)
    lam, v = C.lowest_modes(K, M, 4, (1250 / 0.15)**2)
    i = 2                                         # 0: constant, 1: 1L, 2-3: 1T pair
    m, am, ez, face = C.mode_metrics(g, v[:, i], C.blade_mask(g, 0, 0.0), 0.0)
    assert m == 1 and am > 0.99 and face == pytest.approx(1.0, abs=1e-9)
    f1T = np.sqrt(lam[i]) / (2 * np.pi)
    Lb = 0.05
    K, M = C.assemble_3d(g, c2, 4, Lb)
    lamb, vb = C.lowest_modes(K, M, 4, (1250 / 0.15)**2)
    m, am, ez, face = C.mode_metrics(g, vb[:, 2], C.blade_mask(g, 4, Lb), Lb)
    fb = np.sqrt(lamb[2]) / (2 * np.pi)
    assert m == 1 and 0.90 * f1T < fb < 0.98 * f1T   # baffles pull 1T down
    assert face < 0.8                               # and cut face transverse velocity
