# Astron Built this AP
# Project 120 | Thermal analysis | Deployable radiator view factors by contour integration
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""Checks for viewfactor.py and radiator.py. Run: python3 -m pytest -q"""
import math
import numpy as np
import pytest
from scipy.optimize import minimize_scalar
import viewfactor as vf
import radiator as rad


def area_integral(P1, P2, n=48):
    """Brute-force F12 = 1/A1 int int cos1 cos2 / (pi r^2) dA2 dA1 for two
    rectangles (vertex 0 + edges 0->1 and 0->3), tensor Gauss-Legendre."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = 0.5 * (x + 1), 0.5 * w

    def pts(P):
        u, v = P[1] - P[0], P[3] - P[0]
        S, T = np.meshgrid(x, x, indexing="ij")
        X = P[0] + S[..., None] * u + T[..., None] * v
        W = np.outer(w, w) * np.linalg.norm(np.cross(u, v))
        return X.reshape(-1, 3), W.ravel()
    X1, W1 = pts(P1)
    X2, W2 = pts(P2)
    n1, A1 = vf.polygon_normal_area(P1)
    n2, _ = vf.polygon_normal_area(P2)
    R = X2[None, :, :] - X1[:, None, :]
    r2 = np.einsum("ijk,ijk->ij", R, R)
    c1 = R @ n1
    c2 = -(R @ n2)
    k = c1 * c2 / (np.pi * r2 * r2)
    return W1 @ k @ W2 / A1


@pytest.mark.parametrize("a,b,c", [(1, 1, 1), (2, 0.5, 0.3), (0.2, 3, 1.7), (10, 10, 0.5)])
def test_parallel_closed_form(a, b, c):
    P1 = vf.rectangle([0, 0, 0], [a, 0, 0], [0, b, 0])
    P2 = vf.rectangle([0, 0, c], [0, b, 0], [a, 0, 0])
    assert vf.view_factor_contour(P1, P2) == pytest.approx(vf.vf_parallel_rectangles(a, b, c), abs=1e-12)


@pytest.mark.parametrize("l,w,h", [(1, 1, 1), (1, 2, 3), (4, 0.5, 1), (0.3, 2, 0.1), (100, 1, 1)])
def test_perpendicular_closed_form(l, w, h):
    P1 = vf.rectangle([0, 0, 0], [l, 0, 0], [0, w, 0])
    P2 = vf.rectangle([0, 0, 0], [0, 0, h], [l, 0, 0])
    assert vf.view_factor_contour(P1, P2) == pytest.approx(vf.vf_perpendicular_rectangles(l, w, h), abs=1e-12)


def test_textbook_values():
    # Howell catalog: unit squares 0.1998 (opposed) and 0.2000 (perpendicular)
    assert vf.vf_parallel_rectangles(1, 1, 1) == pytest.approx(0.19982, abs=1e-5)
    assert vf.vf_perpendicular_rectangles(1, 1, 1) == pytest.approx(0.20004, abs=1e-5)
    assert vf.vf_coaxial_disks(1, 1, 1) == pytest.approx((3 - math.sqrt(5)) / 2, abs=1e-15)


def test_offset_tilted_plates_vs_area_integral():
    # Non-standard, non-touching pair: contour must match a direct quadrature
    P1 = vf.rectangle([0, 0, 0], [1.0, 0, 0], [0, 0.7, 0])
    u = np.array([0.6, 0.2, 0.3])
    v = np.array([0.1, 0.9, -0.2])
    P2 = vf.rectangle([0.4, -0.3, 1.2], v, u)           # normal faces down-ish
    n2, _ = vf.polygon_normal_area(P2)
    assert n2[2] < 0
    Fc = vf.view_factor_contour(P1, P2)
    Fa = area_integral(P1, P2)
    assert Fc == pytest.approx(Fa, rel=1e-8)


def test_reciprocity():
    th = math.radians(117)
    front, back, wall, bottom = rad.geometry(th)
    F12 = vf.view_factor_contour(front, wall)
    F21 = vf.view_factor_contour(wall, front)
    assert 0.8 * F12 == pytest.approx(1.2 * F21, rel=1e-11)


@pytest.mark.parametrize("deg", [100, 120, 150])
def test_hinged_vs_monte_carlo(deg):
    front, _, wall, _ = rad.geometry(math.radians(deg))
    Fc = vf.view_factor_contour(front, wall)
    Fm, sd = vf.view_factor_mc(front, wall, 1_000_000, np.random.default_rng(deg))
    assert abs(Fm - Fc) < 4 * sd


def test_triangle_vs_monte_carlo():
    P1 = np.array([[0, 0, 0], [1, 0, 0], [0.3, 0.8, 0]], float)
    P2 = np.array([[0.2, 0.1, 0.5], [0.1, 0.9, 0.6], [0.9, 0.2, 0.4]], float)
    assert vf.polygon_normal_area(P2)[0][2] < 0
    Fc = vf.view_factor_contour(P1, P2)
    Fm, sd = vf.view_factor_mc(P1, P2, 1_000_000, np.random.default_rng(7))
    assert abs(Fm - Fc) < 4 * sd


@pytest.mark.parametrize("deg", [60, 90, 135])
def test_long_hinge_approaches_2d(deg):
    th = math.radians(deg)
    L = 2000.0
    d = np.array([0, math.sin(th), math.cos(th)])
    wall = vf.rectangle([0, 0, 0], [0, 0, 1.0], [L, 0, 0])
    front = vf.rectangle([0, 0, 0], [L, 0, 0], d)
    F3 = vf.view_factor_contour(front, wall)
    F2 = vf.vf_hinged_strips_2d(1, 1, th)
    assert F2 == pytest.approx(1 - math.sin(th / 2), abs=1e-15)
    # End losses shrink like (W/L) ln(L/W)
    assert F3 < F2 and F3 == pytest.approx(F2, rel=2e-3)


def test_polygon_disks_converge():
    n = 64
    r = math.sqrt(2 * math.pi / (n * math.sin(2 * math.pi / n)))
    P1 = vf.regular_polygon([0, 0], r * 0.5, n, True, 0.0)
    P2 = vf.regular_polygon([0, 0], r * 1.5, n, False, 0.8)
    assert vf.view_factor_contour(P1, P2) == pytest.approx(vf.vf_coaxial_disks(0.5, 1.5, 0.8), abs=2e-5)


def test_coplanar_is_zero():
    front, back, wall, bottom = rad.geometry(math.radians(179.999))
    assert vf.view_factor_contour(front, wall) < 1e-4


# ------------------------------------------------------------------ radiosity
def test_radiosity_matches_network():
    for F in (0.0, 0.05, 0.24, 0.6):
        Q, _ = rad.radiosity_rejection(0.8, 0.85, 290.0, 1.2, F, 0.05)
        assert Q == pytest.approx(rad.network_rejection(0.8, 0.85, 290.0, 1.2, F), rel=1e-12)


def test_adiabatic_panel_independent_of_its_emissivity():
    q = [rad.radiosity_rejection(0.8, 0.85, 290.0, 1.2, 0.2, e)[0] for e in (0.02, 0.3, 0.9)]
    assert max(q) - min(q) < 1e-10


def test_adiabatic_energy_balance_and_fixed_temperature_consistency():
    A_r, A_b, F = 0.8, 1.2, 0.24
    Q, Tb = rad.radiosity_rejection(A_r, 0.85, 290.0, A_b, F, 0.3)
    # Holding the panel at its own adiabatic temperature changes nothing
    Q2, _ = rad.radiosity_rejection(A_r, 0.85, 290.0, A_b, F, 0.3, T_b=Tb)
    assert Q2 == pytest.approx(Q, rel=1e-12)
    # Everything the radiator rejects ends up in space
    Es = rad.SIGMA * 3.0 ** 4
    E_r = rad.SIGMA * 290.0 ** 4
    J_r = E_r - Q * (1 - 0.85) / (0.85 * A_r)
    J_b = rad.SIGMA * Tb ** 4
    to_space = A_r * (1 - F) * (J_r - Es) + (A_b - A_r * F) * (J_b - Es)
    assert to_space == pytest.approx(Q, rel=1e-12)


def test_free_face_hand_calculation():
    # Back face at 90 deg sees only space: eps sigma A (T^4 - Ts^4)
    r = rad.evaluate(math.radians(90))
    assert r["F_bb"] == 0.0
    assert r["Qb"] == pytest.approx(0.85 * 5.670374419e-8 * 0.8 * (290 ** 4 - 3 ** 4), rel=1e-12)
    assert r["F_fw"] == pytest.approx(vf.vf_perpendicular_rectangles(1.0, 0.8, 1.2), abs=1e-12)


def test_symmetric_optimum_is_135():
    res = minimize_scalar(lambda t: -rad.evaluate(t, Hw=1.0, D=1.0)["Q"],
                          bounds=(math.radians(95), math.radians(175)), method="bounded",
                          options={"xatol": 1e-7})
    assert math.degrees(res.x) == pytest.approx(135.0, abs=1e-3)


def test_hot_wall_pushes_radiator_away():
    cold = minimize_scalar(lambda t: -rad.evaluate(t)["Q"], bounds=(1.66, 3.05), method="bounded")
    hot = minimize_scalar(lambda t: -rad.evaluate(t, T_wall=330.0)["Q"], bounds=(1.66, 3.13),
                          method="bounded")
    assert hot.x > cold.x + math.radians(20)
