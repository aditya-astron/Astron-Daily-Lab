# Astron Built this AP
# Project 071 | ECLSS | Trace contaminant control: charcoal bed breakthrough and catalytic oxidizer sizing
# Author: Aditya (aditya-astron)
# Date: 2026-11-30 IST
"""
Fixed-bed adsorption with gas-film (fluid-side LDF) mass transfer and a
Langmuir isotherm, plus the well-mixed cabin mass balance it feeds.

Bed model, no axial dispersion, gas holdup absorbed into the retained time
theta = t - eps z / u_s:

    u_s dc/dz + rho_b dq/dtheta = 0
    rho_b dq/dtheta = kfa (c - c*(q))

With x = c/c0, y = q/q0 (q0 = q*(c0)), xi = kfa z / u_s (transfer units) and
tau = kfa c0 theta / (rho_b q0) this becomes

    dx/dxi  = -(x - x*(y))
    dy/dtau =   x - x*(y),      x*(y) = r y / (1 - (1 - r) y)

where r = 1 / (1 + b c0) is the Langmuir separation factor (r = 1 linear,
r -> 0 irreversible). The stoichiometric front sits at tau = xi, so tau/xi is
the fraction of the bed's equilibrium capacity the feed has delivered.
"""
import numpy as np
from scipy.integrate import quad
from scipy.special import i0e

# ---------------------------------------------------------------- isotherm


def x_star(y, r):
    """Gas fraction in equilibrium with loading fraction y (inverse Langmuir)."""
    return r * y / (1.0 - (1.0 - r) * y)


def _solve_y(r, c, e):
    """Root of y + c x*(y) = e on [0, 1/(1-r)).

    Clearing the denominator gives (1-r) y^2 - (1 + c r + e(1-r)) y + e = 0;
    the smaller root is the physical one. Written in the cancellation-free
    form so r = 1 (linear) needs no special case.
    """
    B = 1.0 + c * r + e * (1.0 - r)
    return 2.0 * e / (B + np.sqrt(B * B - 4.0 * (1.0 - r) * e))


# ------------------------------------------------------------ bed solver


def solve_bed(r, xi_len, tau_end, h=0.1, d=0.1, inlet=None):
    """Box scheme (trapezoid in both directions) for the bed equations.

    Node (i, n) depends only on (i-1, n) and (i, n-1), so every node on an
    anti-diagonal i + n = k is independent and the sweep is vectorised. Each
    node is a 2x2 implicit system; x enters linearly, which reduces it to the
    quadratic in _solve_y. Second order in h and d, no artificial diffusion.

    inlet: callable tau -> x at xi = 0 (default: unit step at tau = 0).
    Returns (xi, tau, x, y) with x, y of shape (len(xi), len(tau)).
    """
    M = int(round(xi_len / h))
    Nt = int(round(tau_end / d))
    h = xi_len / M
    d = tau_end / Nt
    xi = np.linspace(0.0, xi_len, M + 1)
    tau = np.linspace(0.0, tau_end, Nt + 1)
    x = np.zeros((M + 1, Nt + 1))
    y = np.zeros((M + 1, Nt + 1))

    xin = np.ones(Nt + 1) if inlet is None else np.asarray(inlet(tau), float)

    # tau = 0: clean bed, x decays by trapezoid of dx/dxi = -x.
    x[:, 0] = xin[0] * ((1 - h / 2) / (1 + h / 2)) ** np.arange(M + 1)

    # xi = 0: inlet given, loading by trapezoid in tau.
    x[0, :] = xin
    for n in range(1, Nt + 1):
        FB = x[0, n - 1] - x_star(y[0, n - 1], r)
        e = y[0, n - 1] + d / 2 * FB + d / 2 * x[0, n]
        y[0, n] = _solve_y(r, d / 2, e)

    hp = 1.0 + h / 2
    c = (d / 2) / hp
    for k in range(2, M + Nt + 1):
        i = np.arange(max(1, k - Nt), min(M, k - 1) + 1)
        if i.size == 0:
            continue
        n = k - i
        xL, yL = x[i - 1, n], y[i - 1, n]
        xB, yB = x[i, n - 1], y[i, n - 1]
        a1 = xL - h / 2 * (xL - x_star(yL, r))
        b1 = yB + d / 2 * (xB - x_star(yB, r))
        yN = _solve_y(r, c, b1 + c * a1)
        x[i, n] = (a1 + h / 2 * x_star(yN, r)) / hp
        y[i, n] = yN
    return xi, tau, x, y


def breakthrough_tau(tau, x_out, xb):
    """First tau at which the outlet reaches fraction xb (linear interpolation)."""
    j = np.argmax(x_out >= xb)
    if x_out[j] < xb:
        raise ValueError("no breakthrough within the simulated window")
    if j == 0:
        return tau[0]
    t0, t1, f0, f1 = tau[j - 1], tau[j], x_out[j - 1], x_out[j]
    return t0 + (xb - f0) * (t1 - t0) / (f1 - f0)


# --------------------------------------------------- closed-form references


def constant_pattern_tau(x, r, xi):
    """Asymptotic constant-pattern front for a favourable Langmuir (r < 1).

    In a pattern moving at the stoichiometric speed y = x, so
    dx/dtau = x - x*(x) = (1-r) x (1-x) / (1 - (1-r) x). Integrating,
    ln x - r ln(1-x) = (1-r)(tau - tau0), and the mass balance
    int_0^1 tau(x) dx = xi fixes tau0 = xi + 1. For small x this is the
    Wheeler-Jonas form: tau_b = xi + 1 - ln(1/x_b) / (1 - r).
    """
    x = np.asarray(x, float)
    return xi + 1.0 + (np.log(x) - r * np.log1p(-x)) / (1.0 - r)


def anzelius(xi, tau):
    """Exact linear-isotherm (r = 1) outlet, Anzelius/Schumann:

        x = 1 - int_0^xi exp(-s - tau) I0(2 sqrt(s tau)) ds

    exp(-s-tau) I0(2 sqrt(s tau)) = i0e(2 sqrt(s tau)) exp(-(sqrt s - sqrt tau)^2)
    keeps the integrand finite for large arguments.
    """
    if tau <= 0.0:
        return np.exp(-xi)
    f = lambda s: i0e(2.0 * np.sqrt(s * tau)) * np.exp(-(np.sqrt(s) - np.sqrt(tau)) ** 2)
    pts = [tau] if 0.0 < tau < xi else None
    val, _ = quad(f, 0.0, xi, points=pts, limit=200, epsabs=1e-13, epsrel=1e-11)
    return 1.0 - val


# --------------------------------------------------------- bed hardware


def kfa_wakao_funazkri(u_s, dp, eps, D, nu=1.6e-5):
    """Volumetric gas-film coefficient kf*a (1/s) for a packed bed.

    Sh = 2 + 1.1 Re^0.6 Sc^(1/3) with Re on superficial velocity and particle
    diameter; a = 6 (1 - eps) / dp for spheres.
    """
    Re = u_s * dp / nu
    Sc = nu / D
    Sh = 2.0 + 1.1 * Re ** 0.6 * Sc ** (1.0 / 3.0)
    return Sh * D / dp * 6.0 * (1.0 - eps) / dp


def ergun_dp(u_s, L, dp, eps, mu=1.85e-5, rho=1.18):
    """Packed-bed pressure drop (Pa)."""
    lam = 150.0 * mu * (1 - eps) ** 2 / (eps ** 3 * dp ** 2)
    tur = 1.75 * rho * (1 - eps) / (eps ** 3 * dp)
    return L * (lam * u_s + tur * u_s ** 2)


# --------------------------------------------------------- cabin balance


def cabin_steady(G, sink):
    """Well-mixed cabin steady state C = G / sum(Q_k eta_k)."""
    return G / sink


def cabin_transient(t, C0, G, sink, V):
    """V dC/dt = G - sink C, exact: relaxes to G/sink with tau = V/sink."""
    Css = G / sink
    return Css + (C0 - Css) * np.exp(-sink * t / V)


def time_to_limit_no_removal(C0, G, V, limit):
    """With every sink off the rise is linear: t = V (limit - C0) / G."""
    return V * (limit - C0) / G
