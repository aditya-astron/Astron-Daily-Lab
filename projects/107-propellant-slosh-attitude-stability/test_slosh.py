# Astron Built this AP
# Project 107 | Attitude control | Propellant slosh vs attitude control: pendulum model, stability map, damping and notch design
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
import numpy as np
import pytest
import sympy as sp
from scipy.special import jnp_zeros, jvp

from slosh import (slosh_modes, Vehicle, Controller, eom, invariants,
                   lateral_matrices, plant_ss, closed_loop, slosh_root,
                   damping_ratio, required_zeta, simulate, envelope_rate)
from scipy.integrate import solve_ivp


def base(xm=0.3, c=0.0, **kw):
    p = dict(M=4035.0, I=8000.0, m=1549.0, L=0.571, xm=xm, xe=-4.0, F=30e3, c=c)
    p.update(kw)
    return Vehicle(**p)


# ------------------------------------------------------------- tank model
def test_tank_mode_constants_and_shallow_sum():
    xi, frac, L = slosh_modes(1.0, 1.0, 3)
    assert np.allclose(jvp(1, xi), 0, atol=1e-12)
    assert xi[0] == pytest.approx(1.841184, abs=1e-6)
    # g/L_n equals the potential-flow frequency (g xi/R) tanh(xi h/R)
    assert np.allclose(1.0 / L, xi * np.tanh(xi), rtol=1e-14)
    # shallow limit: m_n/m -> 2/(xi_n^2 - 1), and sum 1/(xi_n^2 - 1) = 1/2
    # (all the liquid sloshes); tail beyond N zeros ~ 2/(pi^2 N)
    N = 4000
    z = jnp_zeros(1, N)
    s = np.sum(2.0 / (z**2 - 1.0)) + 2.0 / (np.pi**2 * (N + 0.25))
    assert s == pytest.approx(1.0, abs=1e-6)
    _, frac_s, _ = slosh_modes(1.0, 1e-6, 3)
    assert np.allclose(frac_s, 2.0 / (xi**2 - 1.0), rtol=1e-10)
    # deep tank: m_1/m * h/R -> 2/(xi(xi^2-1)) = 0.4545, L_1 -> R/xi_1
    _, frac_d, L_d = slosh_modes(1.0, 50.0, 1)
    assert frac_d[0] * 50.0 == pytest.approx(0.454509, abs=1e-6)
    assert L_d[0] == pytest.approx(1 / 1.841184, rel=1e-6)


# ------------------------------------------------------ equations of motion
def test_eom_matches_symbolic_lagrangian():
    M, I, m, L, b, F, c, le = sp.symbols("M I m L b F c le", positive=True)
    t = sp.symbols("t")
    X, Y, th, ph = [sp.Function(n)(t) for n in ("X", "Y", "th", "ph")]
    dl = sp.symbols("delta")
    q = [X, Y, th, ph]
    px = X + b * sp.cos(th) - L * sp.cos(th + ph)
    py = Y + b * sp.sin(th) - L * sp.sin(th + ph)
    T = (M * (X.diff(t) ** 2 + Y.diff(t) ** 2) / 2 + I * th.diff(t) ** 2 / 2
         + m * (px.diff(t) ** 2 + py.diff(t) ** 2) / 2)
    Q = [F * sp.cos(th + dl), F * sp.sin(th + dl), -le * F * sp.sin(dl), -c * ph.diff(t)]
    eqs = [sp.diff(T.diff(qi.diff(t)), t) - T.diff(qi) - Qi for qi, Qi in zip(q, Q)]
    qdd = [qi.diff(t, 2) for qi in q]
    A, rhs = sp.linear_eq_to_matrix(eqs, qdd)
    sol = A.LUsolve(rhs)
    rng = np.random.default_rng(1)
    for _ in range(5):
        v = base(xm=rng.uniform(-2, 2), c=rng.uniform(0, 500))
        qn, qdn = rng.normal(size=4), rng.normal(size=4)
        d = rng.uniform(-0.1, 0.1)
        subs = {M: v.M, I: v.I, m: v.m, L: v.L, b: v.b, F: v.F, c: v.c, le: v.le, dl: d}
        for i in range(4):
            subs[q[i].diff(t)] = qdn[i]
        for i in range(4):
            subs[q[i]] = qn[i]
        ref = np.array([float(sp.N(e.subs(subs))) for e in sol])
        assert np.allclose(eom(v, qn, qdn, d), ref, rtol=1e-10, atol=1e-10)


def _free_rhs(v):
    return lambda t, x: np.concatenate([x[4:], eom(v, x[:4], x[4:], 0.0)])


def test_free_flight_invariants_and_damper_dissipation():
    v = base(F=0.0)
    x0 = np.array([0.2, -0.1, 0.3, 0.8, 0.5, -0.2, 0.4, -1.0])
    s = solve_ivp(_free_rhs(v), (0, 20), x0, method="DOP853", rtol=1e-12, atol=1e-12)
    T0, P0, H0 = invariants(v, x0[:4], x0[4:])
    T1, P1, H1 = invariants(v, s.y[:4, -1], s.y[4:, -1])
    assert abs(T1 / T0 - 1) < 1e-9
    assert np.allclose(P1, P0, atol=1e-8)
    assert abs(H1 - H0) < 1e-8 * abs(H0)
    # damper: energy lost equals integral of c phid^2
    vd = base(F=0.0, c=300.0)
    rhs = _free_rhs(vd)
    aug = lambda t, x: np.concatenate([rhs(t, x[:8]), [vd.c * x[7] ** 2]])
    s = solve_ivp(aug, (0, 20), np.append(x0, 0.0), method="DOP853", rtol=1e-12, atol=1e-12)
    T1 = invariants(vd, s.y[:4, -1], s.y[4:8, -1])[0]
    assert T0 - T1 == pytest.approx(s.y[8, -1], rel=1e-8)
    assert s.y[8, -1] > 0.1 * T0


def test_thrust_changes_momentum_by_impulse():
    v = base(F=30e3)
    x0 = np.array([0, 0, 0.1, 0.3, 0, 0, 0.2, -0.5])

    def rhs(t, x):
        qdd = eom(v, x[:4], x[4:8], 0.02)
        th = x[2]
        return np.concatenate([x[4:8], qdd, v.F * np.array([np.cos(th + 0.02), np.sin(th + 0.02)])])
    s = solve_ivp(rhs, (0, 5), np.append(x0, [0, 0]), method="DOP853", rtol=1e-12, atol=1e-12)
    P0 = invariants(v, x0[:4], x0[4:])[1]
    P1 = invariants(v, s.y[:4, -1], s.y[4:8, -1])[1]
    assert np.allclose(P1 - P0, s.y[8:, -1], rtol=1e-9)


# ------------------------------------------------------------ linear model
def test_linearisation_matches_finite_difference_jacobian():
    v = base(xm=0.7, c=150.0)
    Mq, Cq, Kq, Bu = lateral_matrices(v)
    Mi = np.linalg.inv(Mq)
    q0, qd0 = np.zeros(4), np.array([123.0, 0, 0, 0])
    a0 = eom(v, q0, qd0, 0.0)
    assert a0[0] == pytest.approx(v.a, rel=1e-14) and np.allclose(a0[1:], 0, atol=1e-12)
    eps = 1e-6
    lat = [1, 2, 3]
    Jq = np.zeros((3, 3))
    Jqd = np.zeros((3, 3))
    for j, k in enumerate(lat):
        dq = np.zeros(4); dq[k] = eps
        Jq[:, j] = (eom(v, q0 + dq, qd0, 0)[lat] - eom(v, q0 - dq, qd0, 0)[lat]) / (2 * eps)
        Jqd[:, j] = (eom(v, q0, qd0 + dq, 0)[lat] - eom(v, q0, qd0 - dq, 0)[lat]) / (2 * eps)
    Jd = (eom(v, q0, qd0, eps)[lat] - eom(v, q0, qd0, -eps)[lat]) / (2 * eps)
    assert np.allclose(Jq, -Mi @ Kq, rtol=1e-6, atol=1e-7)
    assert np.allclose(Jqd, -Mi @ Cq, rtol=1e-6, atol=1e-7)
    assert np.allclose(Jd, Mi @ Bu, rtol=1e-6, atol=1e-7)


def test_pendulum_frequency_limits():
    # body that neither translates nor rotates: w^2 = a/L
    v = base(M=1e12, I=1e14)
    w = np.max(np.abs(np.linalg.eigvals(plant_ss(v)[0]).imag))
    assert w == pytest.approx(np.sqrt(v.a / v.L), rel=1e-9)
    # rotation locked, translation free: w^2 = (a/L)(1 + m/M)
    v = base(I=1e14)
    w = np.max(np.abs(np.linalg.eigvals(plant_ss(v)[0]).imag))
    assert w == pytest.approx(np.sqrt(v.a / v.L * (1 + v.m / v.M)), rel=1e-8)


# ----------------------------------------------------- stability band edges
def _edges(v):
    """Lower edge: hinge on the rigid-body CG. Upper edge: slosh mass at the
    centre of percussion of the gimbal force, x = Itot(x)/(Mtot lg) with
    Itot = I + k x^2, k = m (1 + m/M); the smaller root of the quadratic."""
    hinge = -v.L * v.M / (v.M + v.m)
    k = v.m * (1 + v.m / v.M)
    B = (v.M + v.m) * (-v.xe)
    perc = 2 * v.I / (B + np.sqrt(B * B - 4 * k * v.I))
    return hinge, perc


def base_like(v, xm):
    return Vehicle(v.M, v.I, v.m, v.L, xm, v.xe, v.F, v.c)


@pytest.mark.parametrize("seed", range(4))
def test_band_edges_are_controller_independent(seed):
    rng = np.random.default_rng(seed)
    v = base(M=rng.uniform(2e3, 8e3), I=rng.uniform(3e3, 2e4), m=rng.uniform(300, 2e3),
             L=rng.uniform(0.3, 1.5), xe=-rng.uniform(2.5, 6))
    perc = _edges(v)[1]
    assert abs(perc - base_like(v, perc).Itot / ((v.M + v.m) * (-v.xe))) < 1e-12
    hinge, perc = _edges(v)
    for wc, tau in [(0.4, 0.01), (1.5, 0.1)]:
        z = lambda x: damping_ratio(slosh_root(base_like(v, x), Controller(base_like(v, x), wc, tau=tau))[0])
        for x in (hinge, perc):
            assert abs(z(x)) < 1e-9
        mid = 0.5 * (hinge + perc)
        assert z(mid) < 0 < z(hinge - 0.3) and z(perc + 0.3) > 0


def test_edges_are_unobservable_and_uncontrollable():
    v = base()
    hinge, perc = _edges(v)
    def theta_share(x):   # hinge at the rigid CG: slosh mode invisible in theta
        A, B, Ct, Cd = plant_ss(base_like(v, x))
        lam, V = np.linalg.eig(A)
        i = np.argmax(np.abs(lam.imag))
        return abs(Ct @ V[:, i]) / np.linalg.norm(V[:, i])

    def input_share(x):   # mass at the percussion point: delta cannot excite it
        A, B, Ct, Cd = plant_ss(base_like(v, x))
        lam, W = np.linalg.eig(A.T)
        i = np.argmax(np.abs(lam.imag))
        return abs(W[:, i] @ B) / (np.linalg.norm(W[:, i]) * np.linalg.norm(B))

    assert theta_share(hinge) < 1e-6 * theta_share(hinge + 0.05)
    assert input_share(perc) < 1e-6 * input_share(perc + 0.05)


# --------------------------------------------------------------- controller
def test_notch_state_space_matches_transfer_function():
    v = base()
    wn, zz, zp = 3.2, 0.05, 0.4
    c = Controller(v, 1.0, tau=0.05, notch=(wn, zz, zp))
    Ac, Bc, Cc = c.ss()
    for w in [0.3, 1.0, 3.2, 10.0]:
        s = 1j * w
        got = Cc @ np.linalg.solve(s * np.eye(3) - Ac, Bc)
        N = (s**2 + 2 * zz * wn * s + wn**2) / (s**2 + 2 * zp * wn * s + wn**2)
        ref = N / (c.tau * s + 1) * np.array([c.Kp, c.Kd])
        assert np.allclose(got[0], ref, rtol=1e-12)


def test_rigid_body_loop_has_design_poles():
    # no slosh mass, no lag: closed-loop pitch poles at wc, zeta 0.7
    v = base(m=1e-9, xm=0.0)
    c = Controller(v, 1.2, zc=0.7, tau=1e-7)
    lam = np.linalg.eigvals(closed_loop(v, c))
    rigid = lam[np.argmin(np.abs(lam - 1.2 * np.exp(1j * np.arccos(-0.7))))]
    assert abs(rigid) == pytest.approx(1.2, rel=1e-5)
    assert damping_ratio(rigid) == pytest.approx(0.7, rel=1e-5)


def test_required_zeta_is_the_stability_boundary():
    mk = lambda z: (lambda v: (setattr(v, "c", v.damper_for_zeta(z)), v)[1])(base(xm=0.0))
    ctl = lambda v: Controller(v, 1.0, tau=0.05)
    z = required_zeta(mk, ctl)
    assert 0 < z < 0.05
    mr = lambda z: np.max(np.linalg.eigvals(closed_loop(mk(z), ctl(mk(z)))).real)
    assert abs(mr(z)) < 1e-10 and mr(0.98 * z) > 0 > mr(1.02 * z)


def test_nonlinear_growth_matches_linear_eigenvalue():
    v = base(xm=0.0)
    c = Controller(v, 1.0, tau=0.05)
    lam = slosh_root(v, c)[0]
    s = simulate(v, c, np.radians(0.5), 40.0)
    t = np.linspace(10, 40, 20001)
    rate = envelope_rate(t, s.sol(t)[3])
    assert lam.real > 0
    assert rate == pytest.approx(lam.real, rel=2e-3)
