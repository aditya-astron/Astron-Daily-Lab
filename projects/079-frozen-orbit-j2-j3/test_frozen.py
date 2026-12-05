# Astron Built this AP
# Project 079 | Orbital mechanics | Frozen-orbit eccentricity under J2 and J3
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
import numpy as np
import pytest
from scipy.optimize import newton

import frozen as fz
from frozen import DAY, J2, J3, MU, RE


def kepler_E(M, e):
    return newton(lambda E: E - e * np.sin(E) - M, M, lambda E: 1 - e * np.cos(E),
                  tol=1e-15, maxiter=50)


def test_accel_is_gradient_of_potential():
    r = np.array([5200.0, -2900.0, 4100.0])
    h = 1e-2
    for j2, j3 in ((J2, 0.0), (0.0, J3)):
        # compare the zonal increment alone so the check is not swamped by mu/r
        def dU(x):
            rn = np.linalg.norm(x)
            sp = x[2] / rn
            return -MU / rn * (j2 * (RE / rn) ** 2 * 0.5 * (3 * sp**2 - 1)
                               + j3 * (RE / rn) ** 3 * 0.5 * (5 * sp**3 - 3 * sp))
        assert dU(r) == pytest.approx(fz.potential(r, j2, j3) - fz.potential(r, 0, 0), rel=1e-9)
        g = np.array([(dU(r + h * e) - dU(r - h * e)) / (2 * h) for e in np.eye(3)])
        a = fz.accel(r, j2, j3) - fz.accel(r, 0.0, 0.0)
        assert np.allclose(g, a, rtol=1e-9, atol=0)


def test_averaged_potential_matches_quadrature():
    a, e, i, w = 7300.0, 0.05, np.radians(60.0), np.radians(40.0)
    M = 2 * np.pi * np.arange(4096) / 4096
    E = np.array([kepler_E(m, e) for m in M])
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    r = a * (1 - e * np.cos(E))
    sphi = np.sin(i) * np.sin(w + f)
    P2 = 0.5 * (3 * sphi**2 - 1)
    P3 = 0.5 * (5 * sphi**3 - 3 * sphi)
    R = -MU / r * (J2 * (RE / r) ** 2 * P2 + J3 * (RE / r) ** 3 * P3)
    closed = fz.mean_potential(a, e * np.cos(w), e * np.sin(w), i)
    assert R.mean() == pytest.approx(closed, rel=1e-12)
    # the J3 part alone, which is ~1e-3 of the total
    R3 = -MU / r * J3 * (RE / r) ** 3 * P3
    assert R3.mean() == pytest.approx(fz.mean_potential(a, e * np.cos(w), e * np.sin(w), i, 0.0), rel=1e-10)


def test_partials_match_finite_differences():
    a, xi, zeta, i = 7100.0, 0.012, -0.007, np.radians(75.0)
    h = 1e-6
    R = lambda *x: fz.mean_potential(a, *x)
    fd = [(R(xi + h, zeta, i) - R(xi - h, zeta, i)) / (2 * h),
          (R(xi, zeta + h, i) - R(xi, zeta - h, i)) / (2 * h),
          (R(xi, zeta, i + h) - R(xi, zeta, i - h)) / (2 * h)]
    an = fz.potential_partials(a, xi, zeta, i)
    for f_, a_ in zip(fd, an):
        assert a_ == pytest.approx(f_, rel=1e-7)


def test_rates_reduce_to_textbook_forms():
    a, e, i, w = 7200.0, 0.02, np.radians(51.6), np.radians(130.0)
    n = np.sqrt(MU / a**3)
    p = a * (1 - e * e)
    xi, zeta = e * np.cos(w), e * np.sin(w)
    # J2 only: apsidal and nodal rates
    dxi, dz, di, dO = fz.mean_rates(a, xi, zeta, i, J2, 0.0)
    wdot = (xi * dz - zeta * dxi) / e**2
    assert wdot == pytest.approx(0.75 * n * J2 * (RE / p) ** 2 * (4 - 5 * np.sin(i) ** 2), rel=1e-12)
    assert dO == pytest.approx(-1.5 * n * J2 * (RE / p) ** 2 * np.cos(i), rel=1e-12)
    assert abs(di) < 1e-25 and abs(xi * dxi + zeta * dz) < 1e-25
    # J3 eccentricity rate
    dxi, dz, _, _ = fz.mean_rates(a, xi, zeta, i)
    edot = (xi * dxi + zeta * dz) / e
    s = np.sin(i)
    ref = -1.5 * n * J3 * (RE / a) ** 3 * s * (1 - 1.25 * s * s) * np.cos(w) / (1 - e * e) ** 2
    assert edot == pytest.approx(ref, rel=1e-12)


def test_sso_frozen_design_point():
    a = RE + 700.0
    i = fz.sso_inclination(a)
    assert np.degrees(i) == pytest.approx(98.188, abs=2e-3)
    n = np.sqrt(MU / a**3)
    assert -1.5 * n * J2 * (RE / a) ** 2 * np.cos(i) == pytest.approx(2 * np.pi / (365.2421897 * DAY))
    # hand value: 2.5327/1.08263 * 6378.137/14156.274 * sin(98.188) / 1000
    e1 = fz.frozen_e_first_order(a, i)
    assert e1 == pytest.approx(2.53265649 / 1.08262668 * 6378.137 / (2 * a) * np.sin(i) * 1e-3, rel=1e-12)
    assert e1 == pytest.approx(1.0433e-3, abs=1e-7)
    ex = fz.frozen_e_exact(a, i)
    assert abs(ex / e1 - 1) < 1e-5
    rates = fz.mean_rates(a, 0.0, ex, i)
    assert max(abs(rates[0]), abs(rates[1]), abs(rates[2])) < 1e-22


def test_element_state_round_trip():
    a, xi, zeta, i = 7078.0, 3e-4, 1.1e-3, np.radians(98.2)
    for u in (0.0, 1.0, 4.0):
        r, v = fz.elements_to_state(a, xi, zeta, i, 0.7, u)
        A = fz.state_to_elements(r[:, None], v[:, None])
        assert np.allclose([A[0][0], A[1][0], A[2][0], A[3][0]], [a, xi, zeta, i], rtol=0, atol=1e-11 * a)


def test_truth_frozen_holds_and_circular_rotates():
    a = RE + 700.0
    i = fz.sso_inclination(a)
    ef = fz.frozen_e_exact(a, i)
    t_end = 10 * DAY
    r0, v0, _ = fz.osculating_start(a, 0.0, ef, i)
    A = fz.rev_averages(fz.propagate_osc(r0, v0, t_end))
    assert np.max(np.hypot(A[:, 2], A[:, 3] - ef)) < 2e-7

    r0, v0, _ = fz.osculating_start(a, 0.0, 0.0, i)
    A = fz.rev_averages(fz.propagate_osc(r0, v0, t_end))
    chord = np.hypot(A[-1, 2] - A[0, 2], A[-1, 3] - A[0, 3])
    wdot = fz.apsidal_rate(a, i, ef)
    expect = 2 * ef * abs(np.sin(wdot * (A[-1, 0] - A[0, 0]) / 2))
    assert chord == pytest.approx(expect, rel=2e-3)
