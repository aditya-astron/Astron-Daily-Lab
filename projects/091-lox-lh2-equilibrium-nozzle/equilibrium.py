# Astron Built this AP
# Project 091 | Rocket propulsion | LOX/LH2 equilibrium combustion and shifting vs frozen nozzle expansion
# Author: Aditya (aditya-astron)
# Date: 2026-12-10 IST
"""Ideal-gas chemical equilibrium by Gibbs minimization.

For a gas mixture of species j built from elements i (formula matrix a_ij),
equilibrium at fixed T and P is the point where every species' chemical
potential is the sum of element potentials:

    mu_j / RT = g_j(T) + ln x_j + ln(P/P0) = sum_i a_ij lambda_i

so ln x_j is linear in lambda. The unknowns are lambda (one per element) and
the total moles N per kg; the equations are sum x_j = 1 and the element
balances N sum_j a_ij x_j = b_i. Newton on (lambda, ln N) converges
quadratically and every iterate is a positive composition by construction.

Fixed (h, P) and (s, P) states wrap a scalar root find in T around the TP
solve. h and s of the equilibrium mixture are strictly increasing in T at
fixed P (equilibrium cp > 0), so the bracket is safe.

Species data: NASA 7-coefficient fits (200-1000-6000 K) from McBride, Gordon
and Reno, NASA TM-4513 (1993), the same set CEA uses for H/O gases.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

R = 8.314462618         # J/(mol K)
P0 = 1.0e5              # Pa, standard-state pressure of the fits
ATOMIC_MASS = {"H": 1.00794e-3, "O": 15.9994e-3}   # kg/mol

# name: (composition, low-T coefficients a1..a7, high-T coefficients a1..a7)
NASA7 = {
    "H2":   ({"H": 2},
             [2.34433112, 7.98052075e-03, -1.9478151e-05, 2.01572094e-08, -7.37611761e-12, -917.935173, 0.683010238],
             [2.93286579, 8.26607967e-04, -1.46402335e-07, 1.54100359e-11, -6.88804432e-16, -813.065597, -1.02432887]),
    "H":    ({"H": 1},
             [2.5, 0.0, 0.0, 0.0, 0.0, 25473.6599, -0.446682853],
             [2.50000286, -5.65334214e-09, 3.63251723e-12, -9.1994972e-16, 7.95260746e-20, 25473.6589, -0.446698494]),
    "O2":   ({"O": 2},
             [3.78245636, -2.99673415e-03, 9.847302e-06, -9.68129508e-09, 3.24372836e-12, -1063.94356, 3.65767573],
             [3.66096083, 6.56365523e-04, -1.41149485e-07, 2.05797658e-11, -1.29913248e-15, -1215.97725, 3.41536184]),
    "O":    ({"O": 1},
             [3.1682671, -3.27931884e-03, 6.64306396e-06, -6.12806624e-09, 2.11265971e-12, 29122.2592, 2.05193346],
             [2.54363697, -2.73162486e-05, -4.1902952e-09, 4.95481845e-12, -4.79553694e-16, 29226.012, 4.92229457]),
    "OH":   ({"O": 1, "H": 1},
             [3.99201543, -2.40131752e-03, 4.61793841e-06, -3.88113333e-09, 1.3641147e-12, 3615.08056, -0.103925458],
             [2.83864607, 1.10725586e-03, -2.93914978e-07, 4.20524247e-11, -2.42169092e-15, 3943.95852, 5.84452662]),
    "H2O":  ({"H": 2, "O": 1},
             [4.19864056, -2.0364341e-03, 6.52040211e-06, -5.48797062e-09, 1.77197817e-12, -30293.7267, -0.849032208],
             [2.67703787, 2.97318329e-03, -7.7376969e-07, 9.44336689e-11, -4.26900959e-15, -29885.8938, 6.88255571]),
    "HO2":  ({"H": 1, "O": 2},
             [4.30179801, -4.74912051e-03, 2.11582891e-05, -2.42763894e-08, 9.29225124e-12, 294.80804, 3.71666245],
             [4.17228728, 1.88117647e-03, -3.46277408e-07, 1.94657853e-11, 1.76254294e-16, 61.8102964, 2.95767746]),
    "H2O2": ({"H": 2, "O": 2},
             [4.27611269, -5.42822417e-04, 1.67335701e-05, -2.15770813e-08, 8.62454363e-12, -17754.2989, 3.43505074],
             [4.57333537, 4.0498407e-03, -1.29479479e-06, 1.9728171e-10, -1.13402846e-14, -18054.8121, 0.704278488]),
    "O3":   ({"O": 3},
             [3.40738221, 2.05379063e-03, 1.38486052e-05, -2.23311542e-08, 9.76073226e-12, 15864.4979, 8.2824758],
             [12.3302914, -1.19324783e-02, 7.98741278e-06, -1.77194552e-09, 1.26075824e-13, 12675.5831, -40.8823374]),
}
T_MID = 1000.0


class Species:
    """A set of ideal-gas species with NASA-7 fits and a formula matrix."""

    def __init__(self, data, t_mid=T_MID):
        self.names = list(data)
        self.elements = sorted({e for comp, _, _ in data.values() for e in comp})
        self.A = np.array([[data[s][0].get(e, 0) for s in self.names] for e in self.elements], float)
        self.lo = np.array([data[s][1] for s in self.names])
        self.hi = np.array([data[s][2] for s in self.names])
        self.t_mid = t_mid
        self.molar_mass = np.array([sum(ATOMIC_MASS[e] * k for e, k in data[s][0].items())
                                    for s in self.names])

    def _c(self, T):
        return self.lo if T < self.t_mid else self.hi

    def cp_R(self, T):
        c = self._c(T)
        return c[:, 0] + T * (c[:, 1] + T * (c[:, 2] + T * (c[:, 3] + T * c[:, 4])))

    def h_RT(self, T):
        c = self._c(T)
        return (c[:, 0] + T * (c[:, 1] / 2 + T * (c[:, 2] / 3 + T * (c[:, 3] / 4 + T * c[:, 4] / 5)))
                + c[:, 5] / T)

    def s_R(self, T):
        c = self._c(T)
        return (c[:, 0] * np.log(T) + T * (c[:, 1] + T * (c[:, 2] / 2 + T * (c[:, 3] / 3 + T * c[:, 4] / 4)))
                + c[:, 6])

    def g_RT(self, T):
        return self.h_RT(T) - self.s_R(T)

    def index(self, name):
        return self.names.index(name)


HO = Species(NASA7)


@dataclass
class State:
    """Mixture state per kg: n_j in mol/kg."""
    sp: Species
    T: float
    P: float
    n: np.ndarray

    @property
    def N(self):
        return self.n.sum()

    @property
    def x(self):
        return self.n / self.N

    @property
    def M(self):                       # kg/mol
        return 1.0 / self.N

    @property
    def rho(self):
        return self.P / (self.N * R * self.T)

    @property
    def h(self):                       # J/kg
        return R * self.T * self.n @ self.sp.h_RT(self.T)

    @property
    def s(self):                       # J/(kg K)
        x = np.clip(self.x, 1e-300, None)
        return R * self.n @ (self.sp.s_R(self.T) - np.log(x) - np.log(self.P / P0))

    @property
    def cp_frozen(self):               # J/(kg K)
        return R * self.n @ self.sp.cp_R(self.T)

    @property
    def gamma_frozen(self):
        cp = self.cp_frozen
        return cp / (cp - self.N * R)

    @property
    def a_frozen(self):
        return np.sqrt(self.gamma_frozen * self.N * R * self.T)

    def mole_fractions(self):
        return dict(zip(self.sp.names, self.x))


def element_moles(sp, n):
    return sp.A @ n


def _initial_lambda(sp, T, P, b):
    """Element potentials from a crude major-species guess: complete
    combustion to H2O with the excess left as H2 or O2."""
    g = sp.g_RT(T)
    lnp = np.log(P / P0)
    if set(sp.elements) != {"H", "O"}:
        # generic start: every species at x = 1/ns, least-squares lambda
        lam, *_ = np.linalg.lstsq(sp.A.T, g + lnp - np.log(len(g)), rcond=None)
        return lam
    iH, iO = sp.elements.index("H"), sp.elements.index("O")
    bH, bO = b[iH], b[iO]
    n_h2o = min(bH / 2, bO)
    n_h2 = max(bH / 2 - n_h2o, 1e-3 * n_h2o)
    n_o2 = max((bO - n_h2o) / 2, 1e-3 * n_h2o)
    ntot = n_h2o + n_h2 + n_o2
    lam = np.zeros(2)
    lnx = lambda k: np.log(k / ntot)
    # Pin lambda on the two major species so the guess is consistent even
    # where the minor ones sit at 1e-80 (cold, far from stoichiometric).
    g_w = g[sp.index("H2O")] + lnp + lnx(n_h2o)
    if bH / 2 >= bO:
        lam[iH] = (g[sp.index("H2")] + lnp + lnx(n_h2)) / 2
        lam[iO] = g_w - 2 * lam[iH]
    else:
        lam[iO] = (g[sp.index("O2")] + lnp + lnx(n_o2)) / 2
        lam[iH] = (g_w - lam[iO]) / 2
    return lam


def equilibrate_TP(sp, T, P, b, tol=1e-13, max_iter=100):
    """Equilibrium composition (mol/kg) at T, P for element totals b (mol/kg)."""
    b = np.asarray(b, float)
    A = sp.A
    m = A.shape[0]
    g = sp.g_RT(T)
    lnp = np.log(P / P0)
    lam = _initial_lambda(sp, T, P, b)
    lnN = np.log(b.sum())

    def residual(lam, lnN):
        lnx = np.minimum(A.T @ lam - g - lnp, 300.0)
        x = np.exp(lnx)
        N = np.exp(lnN)
        return x, np.concatenate(([x.sum() - 1.0], (N * (A @ x) - b) / b))

    x, F = residual(lam, lnN)
    for _ in range(max_iter):
        if np.max(np.abs(F)) < tol:
            break
        N = np.exp(lnN)
        J = np.zeros((m + 1, m + 1))
        J[0, :m] = A @ x
        J[1:, :m] = N * (A * x) @ A.T / b[:, None]
        J[1:, m] = N * (A @ x) / b
        step = np.linalg.solve(J, -F)
        # Cap the step in log space; full Newton is taken once close.
        scale = min(1.0, 2.0 / max(np.max(np.abs(step)), 1e-300))
        f0 = np.max(np.abs(F))
        while True:
            lam_new = lam + scale * step[:m]
            lnN_new = lnN + scale * step[m]
            x_new, F_new = residual(lam_new, lnN_new)
            if np.max(np.abs(F_new)) < f0 or scale < 1e-6:
                break
            scale *= 0.5
        lam, lnN, x, F = lam_new, lnN_new, x_new, F_new
    else:
        raise RuntimeError(f"TP equilibrium did not converge at T={T}, P={P}")
    return State(sp, T, P, np.exp(lnN) * x), lam


def equilibrate_HP(sp, h, P, b, T_lo=250.0, T_hi=6000.0):
    def f(T):
        return equilibrate_TP(sp, T, P, b)[0].h - h
    T = brentq(f, T_lo, T_hi, xtol=1e-11, rtol=1e-15, maxiter=200)
    return equilibrate_TP(sp, T, P, b)[0]


def equilibrate_SP(sp, s, P, b, T_lo=200.0, T_hi=6000.0):
    def f(T):
        return equilibrate_TP(sp, T, P, b)[0].s - s
    T = brentq(f, T_lo, T_hi, xtol=1e-11, rtol=1e-15, maxiter=200)
    return equilibrate_TP(sp, T, P, b)[0]


def frozen_SP(state, s, P, T_lo=50.0, T_hi=6000.0):
    """Fixed composition, isentropic to pressure P."""
    def make(T):
        return State(state.sp, T, P, state.n)
    T = brentq(lambda T: make(T).s - s, T_lo, T_hi, xtol=1e-11, rtol=1e-15, maxiter=200)
    return make(T)


# ---- propellants -----------------------------------------------------------
# CEA reactant enthalpies at the normal boiling point (J/mol), referenced to
# the same 298.15 K elements as the gas fits.
H_LH2 = -9012.0      # H2(L) at 20.27 K
H_LOX = -12979.0     # O2(L) at 90.17 K
M_H2 = 2 * ATOMIC_MASS["H"]
M_O2 = 2 * ATOMIC_MASS["O"]


def propellant(of, sp=HO, h_fuel=H_LH2, h_ox=H_LOX):
    """Element totals b (mol/kg, in sp.elements order) and enthalpy (J/kg)
    for 1 kg of LOX/LH2 at mixture ratio of = m_ox / m_fuel."""
    wf = 1.0 / (1.0 + of)
    wo = of / (1.0 + of)
    moles = {"H": 2 * wf / M_H2, "O": 2 * wo / M_O2}
    b = np.array([moles[e] for e in sp.elements])
    h = wf / M_H2 * h_fuel + wo / M_O2 * h_ox
    return b, h
