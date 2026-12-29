# Astron Built this AP
# Project 134 | Numerical methods | Radau IIA stiff integrator for chemical kinetics and spacecraft thermal networks
# Author: Aditya (aditya-astron)
# Date: 2026-12-29 IST

import numpy as np
from scipy.integrate import solve_ivp

from radau import A, B, C, solve, radau_step
from problems import (rober_f, rober_jac, ROBER_Y0, ROBER_REF_1E11,
                      ThermalNetwork)
from study import stability_function, pade_23, pr_fixed_error, dopri5_real_limit


def test_simplifying_assumptions():
    for k in (1, 2, 3):                       # stage order 3
        assert np.allclose(A @ C ** (k - 1), C ** k / k, atol=1e-15)
    for k in range(1, 6):                     # quadrature order 5
        assert abs(B @ C ** (k - 1) - 1 / k) < 1e-15


def test_stability_function():
    for z in (0.5, -3.0, 1 + 2j, -40 + 7j):
        assert abs(stability_function(z) - pade_23(z)) < 1e-13
    # Leading error term of the (2,3) Pade approximant: e^z - R = -z^6/7200.
    k = (np.exp(0.05) - stability_function(0.05)) / 0.05 ** 6 * 7200
    assert abs(k + 1) < 0.1
    assert max(abs(stability_function(1j * y)) for y in np.logspace(-2, 4, 500)) <= 1 + 1e-12
    assert abs(stability_function(-1e10)) < 1e-9


def test_linear_step_is_pade():
    # One step on a stiff linear system must equal R(hJ) y0 exactly.
    rng = np.random.default_rng(3)
    Q = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    lam = np.array([-1e5, -30.0, -1.0, 0.2])
    J = Q @ np.diag(lam) @ Q.T
    y0 = rng.standard_normal(4)
    h = 0.07
    y1 = radau_step(lambda t, y: J @ y, J, 0.0, y0, h, newton_tol=1e-15)
    # Apply R in the eigenbasis; the cubic matrix polynomial would be
    # ill-conditioned at h*lam = -7000.
    R = Q @ np.diag(pade_23(h * lam)) @ Q.T
    assert np.allclose(y1, R @ y0, rtol=1e-11, atol=1e-13)


def test_order_nonstiff_and_stiff():
    e = [pr_fixed_error(-1.0, n) for n in (10, 20, 40)]
    p = np.log2(np.array(e[:-1]) / e[1:])
    assert np.all(np.abs(p - 5) < 0.05)
    e = [pr_fixed_error(-1e6, n) for n in (10, 20, 40)]
    p = np.log2(np.array(e[:-1]) / e[1:])
    assert np.all(np.abs(p - 3) < 0.05)
    k = [pr_fixed_error(lam, 20) * abs(lam) for lam in (-1e5, -1e7)]
    assert abs(k[0] / k[1] - 1) < 2e-3


def test_robertson_reference():
    ts, ys, st = solve(rober_f, rober_jac, (0, 1e11), ROBER_Y0, rtol=1e-8, atol=1e-14)
    assert ts[-1] == 1e11
    rel = np.abs(ys[-1] - ROBER_REF_1E11) / ROBER_REF_1E11
    assert np.all(rel < 5e-9)
    assert np.max(np.abs(ys.sum(axis=1) - 1)) < 1e-13


def test_t_eval_lands_exactly():
    te = [1e-3, 1.0, 40.0, 1e4]
    ts, ys, _ = solve(rober_f, rober_jac, (0, 1e4), ROBER_Y0, rtol=1e-6, atol=1e-12, t_eval=te)
    assert list(ts[1:]) == te
    # Classic reference at t = 40 (Hairer & Wanner).
    assert np.allclose(ys[3], [0.7158270687, 9.185534764e-6, 0.2841637457], rtol=1e-6)


def test_thermal_jacobian_and_accuracy():
    net = ThermalNetwork()
    T = np.array([250.0, 270.0, 271.0, 276.0, 279.0])
    h = 1e-4
    Jn = np.array([(net.f(100, T + h * e) - net.f(100, T - h * e)) / (2 * h)
                   for e in np.eye(5)]).T
    assert np.max(np.abs(Jn - net.jac(100, T))) < 1e-6
    T0 = np.full(5, 273.15)
    te = np.linspace(0, 5400, 13)[1:]
    ref = solve_ivp(net.f, (0, 5400), T0, method="Radau", jac=net.jac,
                    rtol=1e-12, atol=1e-10, t_eval=te)
    _, ys, st = solve(net.f, net.jac, (0, 5400), T0, rtol=1e-8, atol=1e-10, t_eval=te)
    assert np.max(np.abs(ys[1:] - ref.y.T)) < 1e-5
    assert st.steps < 1000


def test_dopri5_limit():
    assert abs(dopri5_real_limit() + 3.3066) < 1e-3
