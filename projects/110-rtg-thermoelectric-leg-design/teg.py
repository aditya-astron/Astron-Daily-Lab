# Astron Built this AP
# Project 110 | Spacecraft power systems | RTG thermoelectric leg design with temperature-dependent properties
# Author: Aditya (aditya-astron)
# Date: 2026-12-16 IST
"""
Steady 1D thermoelectric leg, current density J (constant along the leg),
hot end x = 0 at Th, cold end x = L at Tc.  With signed Seebeck alpha(T),
resistivity rho(T) and conductivity kappa(T), the energy flux and electric
field are

    q = alpha T J - kappa dT/dx,          E = rho J + alpha dT/dx
    dq/dx = J E = rho J^2 + alpha J dT/dx

Thomson heat is not added by hand: it falls out of dq/dx because alpha
varies with T.  Two independent formulations are solved:

1. x-domain shooting on (T, q): guess q(0), integrate to L, hit Tc.

2. Snyder's reduced variables, with T as the independent coordinate.
   Relative current density u = J / (-kappa dT/dx), thermoelectric potential
   Phi = alpha T + 1/u, so q = J Phi.  Eliminating x,

       d(1/u)/dT = -T dalpha/dT - rho kappa u
       dx/dT     = -kappa u / J      =>   J L = int_Tc^Th kappa u dT

   and the leg efficiency is exactly eta = (Phi_h - Phi_c) / Phi_h.

At a segment interface T and q are continuous, so Phi is continuous and
1/u jumps by (alpha_hot - alpha_cold) T: that jump is the interface
Peltier heat.  The generated voltage per leg is

    V = int alpha dT - J int rho dx = int (alpha - rho kappa u) dT

and J V must equal q_h - q_c (checked in the tests).
"""
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

RTOL = 1e-11
ATOL = 1e-13


@dataclass
class Material:
    """Signed Seebeck [V/K], resistivity [ohm m], conductivity [W/m/K]."""
    name: str
    alpha: Callable[[float], float]
    dalpha: Callable[[float], float]
    rho: Callable[[float], float]
    kappa: Callable[[float], float]

    def zT(self, T):
        return self.alpha(T) ** 2 * T / (self.rho(T) * self.kappa(T))

    def compat(self, T):
        """Snyder compatibility factor s = (sqrt(1+zT) - 1)/(alpha T): the u
        that maximises local reduced efficiency."""
        return (np.sqrt(1.0 + self.zT(T)) - 1.0) / (abs(self.alpha(T)) * T)


def constant(name, a, r, k):
    return Material(name, lambda T: a, lambda T: 0.0, lambda T: r, lambda T: k)


# --- Illustrative property fits ------------------------------------------
# Smooth fits shaped like the classic RTG materials (not vendor data):
# PbTe-type n and TAGS-type p for the hot stage, Bi2Te3-type p and n for a
# low-temperature segment.  Peak zT about 1.0-1.2, consistent with the
# MMRTG / GPHS-era couple performance class.  p-type alpha > 0, n-type < 0.

def _pbte_n():
    a = lambda T: -1e-6 * (60.0 + 0.30 * (T - 300.0))
    da = lambda T: -0.30e-6
    r = lambda T: 6.0e-6 * (T / 300.0) ** 1.5
    k = lambda T: 2.2 * (300.0 / T) ** 0.6
    return Material("PbTe-n", a, da, r, k)


def _tags_p():
    a = lambda T: 1e-6 * (100.0 + 0.25 * (T - 300.0))
    da = lambda T: 0.25e-6
    r = lambda T: 8.0e-6 * (T / 300.0) ** 1.3
    k = lambda T: 1.3 + 0.0 * T
    return Material("TAGS-p", a, da, r, k)


def _bite_p():
    # Bipolar conduction rolls alpha over and lifts kappa above ~400 K.
    a = lambda T: 1e-6 * (210.0 + 0.30 * (T - 300.0) - 1.6e-3 * (T - 300.0) ** 2)
    da = lambda T: 1e-6 * (0.30 - 3.2e-3 * (T - 300.0))
    r = lambda T: 1.0e-5 * (T / 300.0) ** 1.6
    k = lambda T: 1.4 + 1.0 * ((T - 300.0) / 300.0) ** 2
    return Material("Bi2Te3-p", a, da, r, k)


def _bite_n():
    a = lambda T: -1e-6 * (200.0 + 0.25 * (T - 300.0) - 1.5e-3 * (T - 300.0) ** 2)
    da = lambda T: -1e-6 * (0.25 - 3.0e-3 * (T - 300.0))
    r = lambda T: 1.0e-5 * (T / 300.0) ** 1.6
    k = lambda T: 1.5 + 1.0 * ((T - 300.0) / 300.0) ** 2
    return Material("Bi2Te3-n", a, da, r, k)


PBTE_N, TAGS_P, BITE_P, BITE_N = _pbte_n(), _tags_p(), _bite_p(), _bite_n()


@dataclass
class Leg:
    """Segments listed cold to hot; bounds[i] is the interface temperature
    between segment i and i+1.  A single-material leg has bounds = []."""
    segments: Sequence[Material]
    bounds: Sequence[float] = ()

    def mat(self, T):
        for b, m in zip(self.bounds, self.segments):
            if T < b:
                return m
        return self.segments[-1]

    def sign(self):
        return 1.0 if self.segments[0].alpha(400.0) > 0 else -1.0


@dataclass
class LegSolution:
    J: float          # current density magnitude, A/m^2
    qh: float         # heat in at hot end per area, W/m^2
    qc: float         # heat out at cold end per area, W/m^2
    V: float          # generated voltage (open-circuit emf minus ohmic drop)
    R_ohm: float      # leg resistance x area, ohm m^2 (int rho dx)

    @property
    def eta(self):
        return (self.qh - self.qc) / self.qh

    @property
    def p(self):
        return self.qh - self.qc


# --- Formulation 2: reduced variables in T -------------------------------

def _w_sweep(leg, Th, Tc, wh, abs_alpha=True):
    """Integrate w = 1/u from Th down to Tc.  An n leg is handled as a p leg
    with |alpha| and reversed current, which is the same physics.  Returns
    (w_c, int kappa u dT, int rho kappa u dT, int alpha dT, Phi_h, Phi_c) or
    None if u diverges (temperature maximum inside the leg)."""
    s = leg.sign() if abs_alpha else 1.0
    edges = [Th] + sorted([b for b in leg.bounds if Tc < b < Th], reverse=True) + [Tc]
    w = wh
    I_k = I_rk = I_a = 0.0
    Phi_h = s * leg.mat(Th).alpha(Th) * Th + wh
    for i in range(len(edges) - 1):
        T0, T1 = edges[i], edges[i + 1]
        m = leg.mat(0.5 * (T0 + T1))

        def rhs(T, y):
            w_, = y[:1]
            u = 1.0 / w_
            k = m.kappa(T)
            return [-T * s * m.dalpha(T) - m.rho(T) * k * u, -k * u,
                    -m.rho(T) * k * u, -s * m.alpha(T)]

        def hit_zero(T, y):
            return y[0] - 1e-12
        hit_zero.terminal = True
        sol = solve_ivp(rhs, (T0, T1), [w, 0.0, 0.0, 0.0], method="DOP853",
                        rtol=RTOL, atol=ATOL, events=hit_zero)
        if sol.status == 1:
            return None
        w, dk, drk, da = sol.y[:, -1]
        I_k += dk
        I_rk += drk
        I_a += da
        if i < len(edges) - 2:          # interface: Phi continuous
            m_c = leg.mat(0.5 * (T1 + edges[i + 2]))
            w = w + s * (m.alpha(T1) - m_c.alpha(T1)) * T1
            if w <= 0:
                return None
    Phi_c = s * leg.mat(Tc).alpha(Tc) * Tc + w
    return w, I_k, I_rk, I_a, Phi_h, Phi_c


def solve_leg_u(leg, Th, Tc, J, L):
    """Leg at current density J and length L via the u formulation."""
    target = J * L

    def f(logw):
        r = _w_sweep(leg, Th, Tc, np.exp(logw))
        return (1e300 if r is None else r[1]) - target

    # Large w_h -> small u -> small current; find a bracket on log w_h.
    lo, hi = -30.0, 30.0
    while f(lo) < 0:
        lo += 1.0
        if lo > hi:
            raise RuntimeError("no bracket")
    sol_w = np.exp(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14))
    w_c, I_k, I_rk, I_a, Phi_h, Phi_c = _w_sweep(leg, Th, Tc, sol_w)
    # R_ohm = int rho dx = int rho kappa u dT / J
    return LegSolution(J, J * Phi_h, J * Phi_c, I_a - I_rk, I_rk / J)


def max_eta_u(leg, Th, Tc):
    """Maximum leg efficiency: maximise over w_h directly (length-free)."""
    def neg(logw):
        r = _w_sweep(leg, Th, Tc, np.exp(logw))
        if r is None:
            return 1.0
        return -(r[4] - r[5]) / r[4]
    res = minimize_scalar(neg, bounds=(np.log(1e-6), np.log(1e3)), method="bounded",
                          options={"xatol": 1e-10})
    return -res.fun, 1.0 / np.exp(res.x)


# --- Formulation 1: x-domain shooting ------------------------------------

def solve_leg_x(leg, Th, Tc, J, L):
    s = leg.sign()

    def shoot(qh, full=False):
        def rhs(x, y):
            T, q, V, R = y
            T = max(T, 1.0)     # trial shots may overshoot; the guard event stops them
            m = leg.mat(T)
            a = s * m.alpha(T)
            dT = (a * T * J - q) / m.kappa(T)
            return [dT, m.rho(T) * J * J + a * J * dT,
                    -(m.rho(T) * J + a * dT), m.rho(T)]
        def too_cold(x, y):
            return y[0] - 0.5 * Tc
        too_cold.terminal = True
        events = []
        for b in leg.bounds:
            ev = (lambda bb: (lambda x, y: y[0] - bb))(b)
            ev.terminal = True
            events.append(ev)
        x0, y = 0.0, np.array([Th, qh, 0.0, 0.0])
        while x0 < L:
            sol = solve_ivp(rhs, (x0, L), y, method="DOP853", rtol=RTOL,
                            atol=ATOL, events=[too_cold] + events)
            y = sol.y[:, -1]
            if sol.status == 1 and sol.t_events[0].size:
                y = y.copy()
                y[0] = -Th              # overshot: report as far too cold
                break
            if sol.status == 1:
                x0 = sol.t[-1]
                # Step past the interface so the event does not re-fire.
                y = y.copy()
                d = rhs(x0, y)
                eps = 1e-12 * L
                y = y + eps * np.array(d)
                x0 += eps
            else:
                break
        return y if full else y[0] - Tc

    # Conduction-only flux is a good centre for the bracket.
    k_mean = np.mean([leg.mat(T).kappa(T) for T in np.linspace(Tc, Th, 9)])
    q0 = k_mean * (Th - Tc) / L
    lo, hi = 0.2 * q0, 5.0 * q0 + abs(J) * 1e-3 * Th
    while shoot(lo) < 0:
        lo *= 0.5
    while shoot(hi) > 0:
        hi *= 2.0
    qh = brentq(shoot, lo, hi, xtol=1e-12, rtol=1e-15)
    T, qc, V, R = shoot(qh, full=True)
    return LegSolution(J, qh, qc, V, R)


# --- Constant-property closed form ---------------------------------------

def const_leg(a, r, k, Th, Tc, J, L):
    dT = Th - Tc
    qh = a * J * Th + k * dT / L - 0.5 * r * J * J * L
    qc = a * J * Tc + k * dT / L + 0.5 * r * J * J * L
    return LegSolution(J, qh, qc, a * dT - r * J * L, r * L)


def const_eta_max(Z, Th, Tc):
    M = np.sqrt(1.0 + Z * 0.5 * (Th + Tc))
    return (Th - Tc) / Th * (M - 1.0) / (M + Tc / Th)


def mean_prop(f, Tc, Th, n=4001):
    T = np.linspace(Tc, Th, n)
    return np.trapezoid([f(t) for t in T], T) / (Th - Tc)


# --- Unicouple -----------------------------------------------------------

def couple(p, n, Th, Tc, I, Ap, An, L, solver=solve_leg_u):
    sp = solver(p, Th, Tc, I / Ap, L)
    sn = solver(n, Th, Tc, I / An, L)
    P = I * (sp.V + sn.V)
    Qh = Ap * sp.qh + An * sn.qh
    R_int = sp.R_ohm / Ap + sn.R_ohm / An
    return dict(P=P, Qh=Qh, eta=P / Qh, V=sp.V + sn.V, R_int=R_int,
                m=(sp.V + sn.V) / I / R_int)




def couple_phi(p, n, Th, Tc, whp, whn):
    """Couple efficiency from the two legs' hot-end w = 1/u.  With one current
    I = Jp Ap = Jn An, every flux is I Phi, so

        eta = (dPhi_p + dPhi_n) / (Phi_hp + Phi_hn)

    independent of length and areas; the area ratio then follows from
    An / Ap = Jp / Jn = (int kappa u dT)_p / (int kappa u dT)_n."""
    rp = _w_sweep(p, Th, Tc, whp)
    rn = _w_sweep(n, Th, Tc, whn)
    if rp is None or rn is None:
        return None
    eta = ((rp[4] - rp[5]) + (rn[4] - rn[5])) / (rp[4] + rn[4])
    return eta, rp[1] / rn[1], rp, rn


def couple_opt(p, n, Th, Tc):
    """Maximise couple efficiency over (u_hp, u_hn).  Returns eta, An/Ap and
    the two hot-end u values."""
    from scipy.optimize import minimize

    def f(x):
        r = couple_phi(p, n, Th, Tc, np.exp(x[0]), np.exp(x[1]))
        return 1.0 if r is None else -r[0]
    x0 = [np.log(1.0 / max_eta_u(p, Th, Tc)[1]), np.log(1.0 / max_eta_u(n, Th, Tc)[1])]
    r = minimize(f, x0, method="Nelder-Mead",
                 options={"xatol": 1e-9, "fatol": 1e-14, "maxiter": 4000})
    eta, ratio, _, _ = couple_phi(p, n, Th, Tc, *np.exp(r.x))
    return eta, ratio, 1.0 / np.exp(r.x[0]), 1.0 / np.exp(r.x[1])
