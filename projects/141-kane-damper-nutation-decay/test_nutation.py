# Astron Built this AP
# Project 141 | Attitude control | Kane damper nutation decay of a spinning spacecraft
# Author: Aditya (aditya-astron)
# Date: 2027-01-01 IST
#
# Run: python3 -m pytest -q test_nutation.py

import numpy as np

import nutation as N

A, C, N0, J0 = 380.0, 450.0, 2.0 * np.pi, 0.5


def test_jacobian_matches_finite_difference():
    J = np.array([360.0, 400.0, 450.0])
    j, c, n = 0.5, 3.0, 2.0
    x0 = np.array([0.0, 0.0, n, 0.0, 0.0, n])
    Jac = N.jacobian(J, j, c, n)
    h = 1e-6
    fd = np.column_stack([(N.rhs(0, x0 + h * e, J, j, c) - N.rhs(0, x0 - h * e, J, j, c)) / (2 * h)
                          for e in np.eye(6)])
    assert np.allclose(Jac, fd, atol=1e-8)


def test_quadratic_roots_are_eigenvalues_of_full_linearisation():
    for (a, cc, j, c, n) in [(380, 450, 0.5, 3.7, 6.28), (12, 8, 0.2, 0.5, 3.0),
                             (100, 180, 5.0, 0.1, 1.0), (100, 60, 2.0, 40.0, 0.5)]:
        ev = np.linalg.eigvals(N.jacobian(np.array([a, a, cc], float), j, c, n))
        for r in N.axisym_roots(a, cc, j, c, n):
            assert np.min(np.abs(ev - r)) < 1e-9 * abs(r)
            assert np.min(np.abs(ev - np.conj(r))) < 1e-9 * abs(r)


def test_limits_free_and_locked_sphere():
    mu = (C - A) * N0
    p, q = N.axisym_roots(A, C, J0, 0.0, N0)
    assert abs(p - 1j * mu / A) < 1e-12 and abs(q + 1j * N0) < 1e-12
    p, _ = N.axisym_roots(A, C, J0, 1e9, N0)
    assert abs(p.real) < 1e-9 and abs(p.imag - mu / (A + J0)) < 1e-8


def test_decay_for_major_axis_growth_for_minor_axis():
    assert N.axisym_roots(A, C, J0, 3.7, N0)[0].real < 0
    assert N.axisym_roots(C, A, J0, 3.7, N0)[0].real > 0


def test_energy_sink_is_first_order_in_damper_size():
    errs = []
    for r in [1e-5, 1e-4, 1e-3]:
        j = r * A
        cs, es = N.energy_sink_opt(A, C, j, N0)
        assert np.isclose(N.energy_sink_rate(A, C, j, cs, N0), es, rtol=1e-14)
        c, p = N.exact_opt(A, C, j, N0)
        assert abs(c / cs - 1) < 20 * r
        errs.append((es / p.real - 1) / r)
    assert np.ptp(errs) < 1e-3 and 0 < errs[0] < 2


def test_exact_optimum_is_stationary():
    c, p = N.exact_opt(A, C, J0, N0)
    for k in [0.9, 1.1]:
        assert N.axisym_roots(A, C, J0, k * c, N0)[0].real > p.real


def test_nonlinear_decay_rate_and_invariants():
    J = np.array([A, A, C])
    c, p = N.exact_opt(A, C, J0, N0)
    t, X = N.simulate(J, J0, c, N.initial_state(J, J0, N0, np.radians(1.0)), 1500.0, n_out=1501)
    th = N.cone_angle(X, J, J0)
    assert abs(N.fit_rate(t, th, 200.0, 1500.0) / p.real - 1) < 1e-3
    H = np.linalg.norm(J[:, None] * X[:3] + J0 * X[3:], axis=0)
    assert np.ptp(H) / H[0] < 1e-11
    T = np.array([N.energy(X[:, k], J, J0) for k in range(X.shape[1])])
    assert np.all(np.diff(T) < 1e-12)


def test_minor_axis_spinner_ends_in_major_axis_spin_at_minimum_energy():
    J = np.array([12.0, 10.0, 8.0])
    j, n = 0.2, 3.0
    c = j * n * J[2] / np.sqrt(J[0] * J[1])
    t, X = N.simulate(J, j, c, N.initial_state(J, j, n, np.radians(1.0)), 4000.0, n_out=401)
    Hn = np.linalg.norm(N.momentum(X[:, 0], J, j))
    x = X[:, -1]
    assert np.isclose(N.energy(x, J, j), Hn**2 / (2 * (J[0] + j)), rtol=1e-10)
    assert np.linalg.norm(x[1:3]) < 1e-8 and np.linalg.norm(x[3:] - x[:3]) < 1e-8
