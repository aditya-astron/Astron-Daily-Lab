# Astron Built this AP
# Project 088 | Numerical methods / Optimal control | Low-thrust maximum-radius orbit raising: direct collocation vs indirect shooting
# Author: Aditya (aditya-astron)
# Date: 2026-12-08 IST
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from transfer import (Problem, HermiteSimpson, solve_direct, solve_indirect,
                      costate_rhs, costate_guess_from_direct, optimal_phi,
                      propagate, shooting_residual)


def test_coast_conserves_energy_and_momentum():
    p = Problem(thrust=0.0)
    x0 = [1.0, 0.05, 1.1]
    sol = solve_ivp(lambda t, x: p.f(x, 0.0, t), (0, 6), x0, rtol=1e-12, atol=1e-12)
    r, u, v = sol.y
    E = 0.5 * (u**2 + v**2) - 1 / r
    h = r * v
    assert np.ptp(E) < 1e-10 and np.ptp(h) < 1e-10


def test_constraint_jacobian_matches_finite_differences():
    hs = HermiteSimpson(Problem(), 5)
    rng = np.random.default_rng(1)
    z = hs.initial_guess() + 0.05 * rng.standard_normal(hs.nz)
    J = hs.jacobian(z)
    eps = 1e-6
    Jfd = np.empty_like(J)
    for i in range(hs.nz):
        dz = np.zeros(hs.nz)
        dz[i] = eps
        Jfd[:, i] = (hs.constraints(z + dz) - hs.constraints(z - dz)) / (2 * eps)
    assert np.abs(J - Jfd).max() < 1e-8


def test_hermite_simpson_defect_is_fifth_order_per_segment():
    # Exact Kepler arc sampled at the collocation points: the local defect
    # of the Simpson condition shrinks like h^5.
    defects = []
    for N in (10, 20, 40):
        p = Problem(thrust=0.0, tf=2.0)
        hs = HermiteSimpson(p, N)
        sol = solve_ivp(lambda t, x: p.f(x, 0.0, t), (0, 2), [1.0, 0.1, 1.05],
                        t_eval=hs.t, rtol=1e-13, atol=1e-13)
        z = np.concatenate([sol.y.T.ravel(), np.zeros(hs.P)])
        defects.append(np.abs(hs.constraints(z)[5 + 3 * N:]).max())
    orders = np.log2(np.array(defects[:-1]) / np.array(defects[1:]))
    assert np.all(np.abs(orders - 5.0) < 0.3)


def test_costate_equations_are_minus_dH_dx():
    p = Problem()
    rng = np.random.default_rng(7)
    x = np.array([1.3, 0.2, 0.85])
    lam = rng.standard_normal(3)
    phi, t = 0.7, 1.1
    H = lambda xx: lam @ p.f(xx, phi, t)
    eps = 1e-6
    grad = np.array([(H(x + eps * e) - H(x - eps * e)) / (2 * eps) for e in np.eye(3)])
    assert np.allclose(costate_rhs(x, lam), -grad, atol=1e-8)


def test_optimal_phi_maximises_hamiltonian():
    p = Problem()
    x, t = np.array([1.2, 0.1, 0.9]), 0.5
    for lam in ([0.3, -1.2, 0.4], [1.0, 0.5, -2.0], [0.0, 0.0, 1.0]):
        lam = np.array(lam)
        grid = np.linspace(-np.pi, np.pi, 20001)
        Hg = lam @ p.f(np.repeat(x[:, None], grid.size, 1), grid, t)
        phi = optimal_phi(lam[1], lam[2])
        assert lam @ p.f(x, phi, t) >= Hg.max() - 1e-12


@pytest.fixture(scope="module")
def solutions():
    p = Problem()
    hs, z = solve_direct(p, (10, 20, 40))[-1]
    lam0 = solve_indirect(p, costate_guess_from_direct(hs, z)[0])
    return p, hs, z, lam0


def test_indirect_matches_bryson_ho(solutions):
    p, _, _, lam0 = solutions
    assert np.abs(shooting_residual(p, lam0)).max() < 1e-10
    rf = propagate(p, lam0).y[0, -1]
    assert abs(rf - 1.525) < 5e-4          # Bryson & Ho, 3 figures
    assert abs(rf - 1.5252777006) < 1e-8   # value this solver converges to


def test_direct_agrees_with_indirect(solutions):
    p, hs, z, lam0 = solutions
    X, ph = hs.unpack(z)
    assert np.abs(hs.constraints(z)).max() < 1e-10
    rf_ind = propagate(p, lam0).y[0, -1]
    assert abs(X[0, -1] - rf_ind) < 1e-5
    Y = propagate(p, lam0, dense=True).sol(hs.t)
    dphi = np.angle(np.exp(1j * (ph - optimal_phi(Y[4], Y[5]))))
    assert np.abs(dphi).max() < np.radians(1.5)
