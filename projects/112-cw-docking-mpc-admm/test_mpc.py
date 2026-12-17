# Astron Built this AP
# Project 112 | PID and control systems | Constrained MPC for a V-bar docking approach
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""Verification of the CW model, the QP solver and the MPC formulation.

    python3 -m pytest -q test_mpc.py
"""
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import LinearConstraint, minimize

from mpc import (MU_EARTH, ADMMQP, DockingMPC, cone_violation, cw_continuous,
                 cw_discrete, cw_stm, gate_violation, kkt_residuals,
                 lqr_saturated, relative_nonlinear_rhs, rk4_step)

A_T = 6778.137e3
N = np.sqrt(MU_EARTH / A_T**3)
Q = np.diag([1, 1, 1, 100, 100, 100]) * 1e-2
R = np.eye(3) * 1e4
UMAX = 4e-3


def test_zoh_model_matches_closed_form_stm():
    for dt in (1.0, 10.0, 300.0, 2000.0):
        Ad, Bd = cw_discrete(N, dt)
        assert np.max(np.abs(Ad - cw_stm(N, dt))) < 1e-12 * max(1, dt)
        # Bd = int_0^dt Phi(s) B ds by adaptive quadrature
        _, B = cw_continuous(N)
        ref = quad_vec(lambda s: cw_stm(N, s) @ B, 0, dt, epsabs=1e-14, epsrel=1e-13)[0]
        assert np.max(np.abs(Bd - ref)) < 1e-11 * max(1, dt**2)


def test_cw_is_the_linearisation_of_two_body_relative_motion():
    # the CW error is second order in range: 10x range -> 100x error
    f = relative_nonlinear_rhs(A_T)
    err = []
    for scale in (1.0, 10.0):
        x0 = scale * np.array([2.0, 25.0, -1.5, 0.005, -0.03, 0.002])
        x = x0.copy()
        for k in range(60):
            x = rk4_step(f, 10.0 * k, x, np.zeros(3), 10.0)
        err.append(np.max(np.abs(x - cw_stm(N, 600.0) @ x0)))
    assert err[0] < 5e-5
    assert 95 < err[1] / err[0] < 105
    # with zero offset the target orbit is an exact equilibrium
    assert np.max(np.abs(f(0, np.zeros(6), np.zeros(3)))) < 1e-12


def random_qp(rng, n, m):
    M = rng.standard_normal((n, n))
    P = M @ M.T + 0.1 * np.eye(n)
    q = rng.standard_normal(n) * 5
    A = rng.standard_normal((m, n))
    x_feas = rng.standard_normal(n) * 0.2
    Ax = A @ x_feas
    l = Ax - rng.uniform(0.05, 1.0, m)
    u = Ax + rng.uniform(0.05, 1.0, m)
    l[rng.random(m) < 0.3] = -np.inf
    eq = rng.random(m) < 0.15
    l[eq] = u[eq] = Ax[eq]
    return P, q, A, l, u, eq


def test_admm_polish_matches_reference_solver_and_certifies_kkt():
    rng = np.random.default_rng(3)
    for trial in range(12):
        n, m = 10, 16
        P, q, A, l, u, eq = random_qp(rng, n, m)
        qp = ADMMQP(P, A, eq=eq)
        x = qp.solve(q, l, u, eps_abs=1e-4, eps_rel=1e-4)
        assert qp.polished
        stat, prim, comp = qp.kkt
        assert stat < 1e-9 and prim < 1e-9 and comp < 1e-9
        ref = minimize(lambda z: 0.5 * z @ P @ z + q @ z, np.zeros(n),
                       jac=lambda z: P @ z + q, hess=lambda z: P,
                       constraints=[LinearConstraint(A, l, u)],
                       method="trust-constr",
                       options=dict(gtol=1e-12, xtol=1e-14, maxiter=5000))
        assert np.max(np.abs(x - ref.x)) < 2e-5 * (1 + np.max(np.abs(x)))
        # the polished point is never worse than the reference
        J = lambda z: 0.5 * z @ P @ z + q @ z
        assert J(x) <= J(ref.x) + 1e-8 * abs(J(x))


def test_kkt_residuals_detect_a_wrong_answer():
    rng = np.random.default_rng(5)
    P, q, A, l, u, eq = random_qp(rng, 6, 9)
    qp = ADMMQP(P, A, eq=eq)
    x = qp.solve(q, l, u)
    stat, _, _ = kkt_residuals(P, q, A, l, u, x + 1e-3, qp.y_polished)
    assert stat > 1e-4


def test_unconstrained_mpc_first_move_is_infinite_horizon_lqr():
    # DARE terminal cost: any horizon reproduces u = -K x exactly
    m = DockingMPC(N, 10.0, 12, Q, R, UMAX, cone=False, gate=False)
    x0 = np.array([0.04, 0.3, -0.03, 0.0001, -0.0004, 0.00005])
    u_lqr = -m.K_lqr @ x0
    assert np.max(np.abs(m.unconstrained_first_move(x0) - u_lqr)) < 1e-12
    U = m.solve(x0, eps_abs=1e-5, eps_rel=1e-5)
    assert m.qp.polished
    assert np.max(np.abs(U)) < 0.5 * UMAX            # box inactive throughout
    assert np.max(np.abs(U[0] - u_lqr)) < 1e-9 * UMAX
    # and the whole plan is the LQR closed loop rolled forward
    x = x0.copy()
    for k in range(m.N):
        assert np.max(np.abs(U[k] + m.K_lqr @ x)) < 1e-9 * UMAX
        x = m.Ad @ x + m.Bd @ U[k]


def hard_reference(m, x0):
    """Condensed hard-constrained QP in U, solved by trust-constr."""
    Phi, Gam = m.condensed()
    Nh = m.N
    e0 = x0 - m.r
    Qb = np.kron(np.eye(Nh), m.Q)
    Qb[-6:, -6:] = m.Pf
    H = Gam.T @ Qb @ Gam + np.kron(np.eye(Nh), m.R)
    f = Gam.T @ Qb @ Phi @ e0
    Gb = np.kron(np.eye(Nh), m.G)
    s = 1.0 / m.u_max  # solve in units of u_max for conditioning
    res = minimize(lambda v: v @ (H / s**2) @ v + 2 * (f / s) @ v, np.zeros(3 * Nh),
                   jac=lambda v: 2 * (H / s**2) @ v + 2 * f / s,
                   hess=lambda v: 2 * H / s**2,
                   constraints=[LinearConstraint(Gb @ Gam / s, -np.inf,
                                                 np.tile(m.g0, Nh) - Gb @ Phi @ e0)],
                   bounds=[(-1, 1)] * (3 * Nh), method="trust-constr",
                   options=dict(gtol=1e-12, xtol=1e-14, maxiter=20000))
    return (res.x / s).reshape(Nh, 3)


def test_soft_constraints_are_exact_and_match_hard_problem():
    m = DockingMPC(N, 10.0, 10, Q, R, UMAX, y_ref=-1.0)
    # close to the gate and drifting towards the cone wall: both bind
    x0 = np.array([8.0, 50.0, 0.0, 0.05, -0.14, 0.0])
    U = m.solve(x0, eps_abs=1e-4, eps_rel=1e-4)
    assert m.qp.polished
    assert np.max(m.last_slack) < 1e-9
    nst = m.NX + m.NV
    y_state = m.qp.y_polished[nst:nst + m.NS]
    assert np.sum(y_state > 1e-6) >= 2          # state rows are active
    assert np.max(np.abs(y_state)) < m.w_l1     # penalty exceeds multipliers
    Uref = hard_reference(m, x0)
    assert np.max(np.abs(U - Uref)) < 1e-5 * UMAX
    # predicted trajectory satisfies the hard constraints
    assert cone_violation(m.last_X) < 1e-9
    assert gate_violation(m.last_X) < 1e-9


def test_closed_loop_docking_meets_contact_conditions():
    m = DockingMPC(N, 10.0, 15, Q, R, UMAX, y_ref=-1.0)
    x = np.array([20.0, 250.0, -15.0, 0.05, -0.30, 0.02])
    X = [x]
    for _ in range(400):
        u = m.control(x, eps_abs=1e-4, eps_rel=1e-4)
        assert m.qp.polished and np.max(np.abs(u)) <= UMAX * (1 + 1e-9)
        xn = m.Ad @ x + m.Bd @ u
        if xn[1] <= 0:
            s = x[1] / (x[1] - xn[1])
            X.append(x + s * (xn - x))
            break
        x = xn
        X.append(x)
    X = np.array(X)
    c = X[-1]
    assert abs(c[1]) < 1e-9
    assert 0.015 < -c[4] <= 0.02 + 1e-9          # contact speed inside the gate
    assert np.hypot(c[0], c[2]) < 0.02           # 2 cm lateral miss
    assert cone_violation(X) < 0 and gate_violation(X) < 1e-9
    # same weights, no constraints: the LQR hits the port at ~1 m/s
    xl = np.array([20.0, 250.0, -15.0, 0.05, -0.30, 0.02])
    ctrl = lqr_saturated(m.K_lqr, UMAX, m.r)
    XL = [xl]
    while xl[1] > 0:
        xl = m.Ad @ xl + m.Bd @ ctrl(xl)
        XL.append(xl)
    assert gate_violation(np.array(XL)) > 0.5
