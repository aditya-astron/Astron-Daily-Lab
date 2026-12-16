# Astron Built this AP
# Project 110 | Spacecraft power systems | RTG thermoelectric leg design with temperature-dependent properties
# Author: Aditya (aditya-astron)
# Date: 2026-12-16 IST
"""Verification: closed forms, two independent leg formulations, a finite
difference solve, energy conservation and the couple identity.

    python3 -m pytest -q test_teg.py
"""
import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from teg import (BITE_N, BITE_P, PBTE_N, TAGS_P, Leg, const_eta_max,
                 const_leg, constant, couple, couple_phi, max_eta_u,
                 solve_leg_u, solve_leg_x)

warnings.filterwarnings("ignore", category=RuntimeWarning)

TH, TC, L = 811.0, 483.0, 5e-3
A0, R0, K0 = 200e-6, 1.2e-5, 1.4


def rel(a, b):
    return abs(a - b) / abs(b)


def test_constant_property_closed_form():
    leg = Leg([constant("c", A0, R0, K0)])
    for J in (1e5, 4e5, 9e5):
        ref = const_leg(A0, R0, K0, TH, TC, J, L)
        for solver in (solve_leg_u, solve_leg_x):
            s = solver(leg, TH, TC, J, L)
            assert rel(s.qh, ref.qh) < 1e-10
            assert rel(s.qc, ref.qc) < 1e-10
            assert rel(s.V, ref.V) < 1e-10
            assert rel(s.R_ohm, ref.R_ohm) < 1e-10


def test_constant_property_max_efficiency_and_optimal_current():
    leg = Leg([constant("c", A0, R0, K0)])
    Z = A0 ** 2 / (R0 * K0)
    eta, uh = max_eta_u(leg, TH, TC)
    assert rel(eta, const_eta_max(Z, TH, TC)) < 1e-9
    # Optimal current: J L = alpha dT / (rho (1 + M)), i.e. load ratio M.
    M = np.sqrt(1 + Z * 0.5 * (TH + TC))
    J = A0 * (TH - TC) / (R0 * L * (1 + M))
    s = solve_leg_u(leg, TH, TC, J, L)
    assert rel(s.eta, const_eta_max(Z, TH, TC)) < 1e-12
    # u at the hot end from the closed form: u = J / (-kappa T'(0))
    dTdx0 = (A0 * J * TH - s.qh) / K0
    assert rel(uh, J / (-K0 * dTdx0)) < 1e-4


def test_u_and_x_formulations_agree():
    legs = [Leg([TAGS_P]), Leg([PBTE_N]),
            Leg([BITE_P, TAGS_P], [490.0]), Leg([BITE_N, PBTE_N], [505.0])]
    for leg in legs:
        for J in (2e5, 6e5):
            Tc = 320.0 if len(leg.segments) > 1 else TC
            a = solve_leg_u(leg, TH, Tc, J, L)
            b = solve_leg_x(leg, TH, Tc, J, L)
            assert rel(a.qh, b.qh) < 1e-9
            assert rel(a.qc, b.qc) < 1e-9
            assert rel(a.V, b.V) < 1e-9
            assert rel(a.R_ohm, b.R_ohm) < 1e-9


def test_energy_conservation_with_thomson_and_peltier():
    # J V = qh - qc includes the distributed Thomson heat and the interface
    # Peltier heat; neither is added explicitly anywhere.
    for leg, Tc in ((Leg([PBTE_N]), TC), (Leg([BITE_P, TAGS_P], [490.0]), 320.0)):
        s = solve_leg_x(leg, TH, Tc, 4e5, L)
        assert rel(s.J * s.V, s.qh - s.qc) < 1e-9
        s = solve_leg_u(leg, TH, Tc, 4e5, L)
        assert rel(s.J * s.V, s.qh - s.qc) < 1e-9


def _fd_profile(m, J, N):
    """Second-order finite differences for (kappa T')' + rho J^2 - J T alpha' T' = 0."""
    h = L / N
    s = 1.0 if m.alpha(400.0) > 0 else -1.0

    def res(Ti):
        T = np.concatenate([[TH], Ti, [TC]])
        Tf = 0.5 * (T[1:] + T[:-1])
        kf = np.array([m.kappa(t) for t in Tf])
        flux = kf * np.diff(T) / h
        Tm = T[1:-1]
        rho = np.array([m.rho(t) for t in Tm])
        da = s * np.array([m.dalpha(t) for t in Tm])
        return (np.diff(flux) / h + rho * J * J
                - J * Tm * da * (T[2:] - T[:-2]) / (2 * h))
    x = np.linspace(0, L, N + 1)
    T0 = TH + (TC - TH) * x[1:-1] / L
    Ti = fsolve(res, T0, xtol=1e-12)
    return x, np.concatenate([[TH], Ti, [TC]])


def test_finite_difference_converges_second_order():
    m, J = PBTE_N, 5e5
    sx = solve_leg_x(Leg([m]), TH, TC, J, L)
    s = -1.0

    def rhs(x, y):
        T, q = y
        a = s * m.alpha(T)
        dT = (a * T * J - q) / m.kappa(T)
        return [dT, m.rho(T) * J * J + a * J * dT]
    ref = solve_ivp(rhs, (0, L), [TH, sx.qh], method="DOP853", rtol=1e-12,
                    atol=1e-12, dense_output=True)
    errs = []
    for N in (20, 40, 80):
        x, T = _fd_profile(m, J, N)
        errs.append(np.max(np.abs(T - ref.sol(x)[0])))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(abs(orders - 2.0) < 0.1), orders
    assert errs[-1] < 1e-3


def test_couple_phi_identity_matches_geometry_solve():
    p, n = Leg([TAGS_P]), Leg([PBTE_N])
    whp, whn = 1 / 3.0, 1 / 3.2
    eta, ratio, rp, rn = couple_phi(p, n, TH, TC, whp, whn)
    Jp, Jn = rp[1] / L, rn[1] / L
    I = 3.0
    c = couple(p, n, TH, TC, I, I / Jp, I / Jn, L, solver=solve_leg_x)
    assert rel(c["eta"], eta) < 1e-9
    assert rel((I / Jn) / (I / Jp), ratio) < 1e-12


def test_segmented_interface_jump_is_peltier():
    # With the interface at Th the cold material carries the whole leg.
    a = max_eta_u(Leg([BITE_P, TAGS_P], [TH + 1.0]), TH, 320.0)[0]
    b = max_eta_u(Leg([BITE_P]), TH, 320.0)[0]
    assert rel(a, b) < 1e-8


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
