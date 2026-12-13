# Astron Built this AP
# Project 102 | Orbital mechanics / Numerical methods | Spherical harmonic gravity: pole-safe normalized Cunningham recursion and omission error
# Author: Aditya (aditya-astron)
# Date: 2026-12-13 IST
"""Verification of gravity.py. Run: python3 -m pytest -q"""
import numpy as np
import pytest
from scipy.special import factorial, lpmv

import gravity as g


def random_points(k, r, seed=0):
    p = np.random.default_rng(seed).normal(size=(k, 3))
    return p / np.linalg.norm(p, axis=1)[:, None] * r


@pytest.fixture(scope="module")
def field40():
    return g.kaula_field(40, seed=7)


def test_legendre_matches_scipy():
    t = np.linspace(-0.99, 0.99, 7)
    P = g.legendre_normalized(20, t)
    for n in range(21):
        for m in range(n + 1):
            N = np.sqrt((2 - (m == 0)) * (2 * n + 1) * factorial(n - m) / factorial(n + m))
            ref = N * (-1) ** m * lpmv(m, n, t)        # strip Condon-Shortley phase
            assert np.allclose(P[n, m], ref, rtol=1e-12, atol=1e-13)


def test_legendre_orthonormal():
    # (1/2) int_{-1}^{1} Pbar_nm Pbar_km dt = (2 - d_m0)... for normalized
    # harmonics, the mean of (Pbar_nm cos m lam)^2 over the sphere is 1, i.e.
    # (1/2) int Pbar_nm Pbar_km dt = delta_nk * (2 if m > 0 else 1).
    nmax = 100
    t, w = np.polynomial.legendre.leggauss(nmax + 1)
    P = g.legendre_normalized(nmax, t)
    for m in (0, 1, 7, 50, 100):
        G = 0.5 * np.einsum("ik,jk,k->ij", P[m:, m], P[m:, m], w)
        target = (2.0 if m > 0 else 1.0) * np.eye(nmax + 1 - m)
        assert np.max(np.abs(G - target)) < 1e-12


def test_point_mass():
    C = np.ones((1, 1))
    S = np.zeros((1, 1))
    p = random_points(5, 7.1e6)
    a, U = g.accel_cunningham(p, C, S)
    r = np.linalg.norm(p, axis=1)
    assert np.allclose(a, -g.GM_EARTH * p / r[:, None] ** 3, rtol=1e-14)
    assert np.allclose(U, g.GM_EARTH / r, rtol=1e-14)


def test_j2_closed_form():
    C = np.zeros((3, 3))
    S = np.zeros((3, 3))
    C[0, 0] = 1.0
    C[2, 0] = g.EGM2008_LOW[(2, 0)][0]
    p = random_points(20, 6.8e6, seed=1)
    ref = g.accel_j2(p, -np.sqrt(5) * C[2, 0])
    for f in (g.accel_cunningham, g.accel_spherical):
        assert np.max(np.abs(f(p, C, S)[0] - ref)) < 1e-14 * 10


def test_methods_agree(field40):
    C, S = field40
    p = random_points(50, 6.9e6, seed=2)
    a1, U1 = g.accel_spherical(p, C, S)
    a2, U2 = g.accel_cunningham(p, C, S)
    assert np.max(np.abs(a1 - a2)) < 1e-14 * 10
    assert np.max(np.abs(U1 - U2) / U1) < 1e-14


def test_acceleration_is_potential_gradient(field40):
    C, S = field40
    h = 2.0
    for x in random_points(4, 6.9e6, seed=3):
        a = g.accel_cunningham(x, C, S)[0]
        grad = np.empty(3)
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            grad[k] = (g.accel_cunningham(x + e, C, S)[1]
                       - g.accel_cunningham(x - e, C, S)[1]) / (2 * h)
        # potential ~6e7 m^2/s^2, rounding ~6e7 * 1e-16 / h
        assert np.max(np.abs(grad - a)) < 1e-7


def test_laplace(field40):
    # trace of the gravity gradient tensor vanishes outside the masses
    C, S = field40
    h = 50.0
    for x in random_points(4, 6.8e6, seed=4):
        tr = 0.0
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            tr += (g.accel_cunningham(x + e, C, S)[0][k]
                   - g.accel_cunningham(x - e, C, S)[0][k]) / (2 * h)
        scale = g.GM_EARTH / np.linalg.norm(x) ** 3
        assert abs(tr) < 1e-8 * scale


def test_pole_is_finite_and_continuous(field40):
    C, S = field40
    r = 7.0e6
    a0 = g.accel_cunningham(np.array([0.0, 0.0, r]), C, S)[0]
    assert np.all(np.isfinite(a0))
    # 2 um off the axis the field changes by gradient x offset ~ 1.2e-6 * 2e-6
    a1 = g.accel_cunningham(np.array([1e-6, 2e-6, r]), C, S)[0]
    assert np.max(np.abs(a1 - a0)) < 5e-12
    # spherical with exact cos(phi) agrees at the same off-axis point
    a2 = g.accel_spherical(np.array([1e-6, 2e-6, r]), C, S)[0]
    assert np.max(np.abs(a2 - a1)) < 1e-13
    # and is undefined exactly on the axis
    assert not np.all(np.isfinite(g.accel_spherical(np.array([0.0, 0.0, r]), C, S)[0]))
    # south pole too
    as_ = g.accel_cunningham(np.array([0.0, 0.0, -r]), C, S)[0]
    bs = g.accel_spherical(np.array([1e-9, 0.0, -r]), C, S)[0]
    assert np.max(np.abs(as_ - bs)) < 1e-13


def test_zonal_field_axisymmetric():
    C, S = g.kaula_field(25, seed=5)
    C[:, 1:] = 0.0
    S[:] = 0.0
    p = np.array([5.0e6, 1.0e6, 4.0e6])
    th = 1.234
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    a = g.accel_cunningham(p, C, S)[0]
    b = g.accel_cunningham(Rz @ p, C, S)[0]
    assert np.allclose(Rz @ a, b, rtol=0, atol=1e-14 * 10)


def test_omission_formula_exact_on_grid():
    nmax, nlo = 30, 11
    C, S = g.kaula_field(nmax, seed=8)
    Ct, St = C.copy(), S.copy()
    Ct[:nlo] = 0.0
    St[:nlo] = 0.0
    r = g.R_EARTH + 400e3
    pos, w = g.gauss_sphere_grid(nmax + 2, 2 * nmax + 4, r)
    a = g.accel_cunningham(pos, Ct, St)[0]
    rms_grid = np.sqrt(np.sum(w * np.sum(a * a, axis=1)))
    rms_formula = g.omission_rms(C, S, r, nlo)
    assert abs(rms_grid / rms_formula - 1) < 1e-12


def test_kaula_tail_matches_realization():
    # the expected tail from the rule and a realization agree statistically
    C, S = g.kaula_field(400, seed=9)
    r = g.R_EARTH + 400e3
    real = g.omission_rms(C, S, r, 50)
    ideal = g.kaula_omission_rms(r, 50) - 0.0
    # tail beyond 400 is negligible at 400 km ((R/r)^800 ~ 1e-17)
    assert abs(real / ideal - 1) < 0.05


def test_high_degree_no_overflow():
    C, S = g.kaula_field(360, seed=10)
    p = random_points(3, g.R_EARTH + 200e3, seed=11)
    a2 = g.accel_cunningham(p, C, S)[0]
    a1 = g.accel_spherical(p, C, S)[0]
    assert np.all(np.isfinite(a2))
    assert np.max(np.abs(a1 - a2)) < 1e-12
