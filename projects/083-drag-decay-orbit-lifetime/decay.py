# Astron Built this AP
# Project 083 | Orbital mechanics | LEO drag decay and orbit lifetime
# Author: Aditya (aditya-astron)
# Date: 2026-12-06 IST
"""
Atmospheric drag decay of LEO orbits, three ways:

1. Circular orbits, closed form. With da/dt = -B rho(a) sqrt(mu a) and an
   exponential layer rho = rho0 exp(-(a - a0)/H), the time to fall through
   the layer integrates exactly through Dawson's function F:

       int exp((a - a0)/H) a^(-1/2) da = 2 sqrt(H) exp((a - a0)/H) F(sqrt(a/H))

   (substitute a = H u^2, then int e^(u^2) du = e^(u^2) F(u)).

2. Eccentric orbits, orbit-averaged Gauss equations. For drag along the
   velocity, f_T = -B rho v^2 / 2 with B = Cd A / m, and in eccentric
   anomaly E the per-revolution changes are exactly

       Da = -B a^2 int_0^2pi rho(r) (1 + e cosE)^(3/2) (1 - e cosE)^(-1/2) dE
       De = -B a (1 - e^2) int_0^2pi rho(r) cosE ((1 + e cosE)/(1 - e cosE))^(1/2) dE

   with r = a (1 - e cosE). Quadrature over the true piecewise atmosphere is
   the reference; King-Hele's Bessel series (one exponential layer anchored
   at perigee, rho = rho_p exp(-c (1 - cosE)), c = a e / H) is the classic
   approximation it is compared to.

3. Cartesian truth: two-body plus drag, optionally with the atmosphere
   co-rotating with the Earth, integrated until perigee reaches the
   re-entry interface.

The atmosphere is a static piecewise-exponential table (Vallado, Table 8-4,
roughly mean solar activity), which keeps every method on exactly the same
density field.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import dawsn, ive

MU = 3.986004418e14       # m^3/s^2
RE = 6378.137e3           # m
OMEGA_E = 7.292115e-5     # rad/s
H_REENTRY = 120e3         # interface altitude used as "end of life", m

# base altitude [km], base density [kg/m^3], scale height [km]
_TABLE = np.array([
    [0, 1.225, 7.249], [25, 3.899e-2, 6.349], [30, 1.774e-2, 6.682],
    [40, 3.972e-3, 7.554], [50, 1.057e-3, 8.382], [60, 3.206e-4, 7.714],
    [70, 8.770e-5, 6.549], [80, 1.905e-5, 5.799], [90, 3.396e-6, 5.382],
    [100, 5.297e-7, 5.877], [110, 9.661e-8, 7.263], [120, 2.438e-8, 9.473],
    [130, 8.484e-9, 12.636], [140, 3.845e-9, 16.149], [150, 2.070e-9, 22.523],
    [180, 5.464e-10, 29.740], [200, 2.789e-10, 37.105],
    [250, 7.248e-11, 45.546], [300, 2.418e-11, 53.628],
    [350, 9.518e-12, 53.298], [400, 3.725e-12, 58.515],
    [450, 1.585e-12, 60.828], [500, 6.967e-13, 63.822],
    [600, 1.454e-13, 71.835], [700, 3.614e-14, 88.667],
    [800, 1.170e-14, 124.64], [900, 5.245e-15, 181.05],
    [1000, 3.019e-15, 268.00],
])
H0 = _TABLE[:, 0] * 1e3
RHO0 = _TABLE[:, 1]
HS = _TABLE[:, 2] * 1e3


def layer(h):
    """Index of the table layer containing altitude h [m]."""
    return np.clip(np.searchsorted(H0, h, side="right") - 1, 0, len(H0) - 1)


def density(h):
    """Density [kg/m^3] at altitude h [m] (scalar or array)."""
    h = np.asarray(h, dtype=float)
    k = layer(h)
    return RHO0[k] * np.exp(-(h - H0[k]) / HS[k])


def scale_height(h):
    return HS[layer(h)]


# ---------------------------------------------------------------- circular

def circular_lifetime(h_start, B, h_end=H_REENTRY):
    """Exact time [s] for a circular orbit to decay from h_start to h_end.

    Sums the Dawson-function antiderivative over every table layer crossed.
    """
    total = 0.0
    edges = np.concatenate(([h_end], H0[(H0 > h_end) & (H0 < h_start)], [h_start]))
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = layer(lo)
        a0, H, r0 = RE + H0[k], HS[k], RHO0[k]

        def G(a):
            return 2.0 * np.sqrt(H) * np.exp((a - a0) / H) * dawsn(np.sqrt(a / H))

        total += (G(RE + hi) - G(RE + lo)) / (B * r0 * np.sqrt(MU))
    return total


def circular_lifetime_quad(h_start, B, h_end=H_REENTRY, n=200001):
    """Same integral by brute-force trapezoid on a dense altitude grid."""
    h = np.linspace(h_end, h_start, n)
    a = RE + h
    f = 1.0 / (B * density(h) * np.sqrt(MU * a))
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(a)))


# --------------------------------------------------------- orbit-averaged

_GL_X, _GL_W = np.polynomial.legendre.leggauss(400)


def _E_nodes(m=8):
    """Gauss-Legendre nodes on [0, 2pi], split into m panels."""
    edges = np.linspace(0.0, 2 * np.pi, m + 1)
    E, W = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        E.append(0.5 * (hi - lo) * _GL_X + 0.5 * (hi + lo))
        W.append(0.5 * (hi - lo) * _GL_W)
    return np.concatenate(E), np.concatenate(W)


_E, _W = _E_nodes()


def per_rev_quad(a, e, B, F=1.0, rho_fn=None):
    """Exact per-revolution (Da, De) by quadrature over E. F scales density
    (used for the co-rotating atmosphere factor); rho_fn(h) overrides the
    table atmosphere."""
    c = np.cos(_E)
    rho = F * (rho_fn or density)(a * (1 - e * c) - RE)
    Ia = np.sum(_W * rho * (1 + e * c) ** 1.5 / np.sqrt(1 - e * c))
    Ie = np.sum(_W * rho * c * np.sqrt((1 + e * c) / (1 - e * c)))
    return -B * a * a * Ia, -B * a * (1 - e * e) * Ie


def per_rev_king_hele(a, e, B):
    """King-Hele series: one exponential layer anchored at perigee, Bessel
    expansion of the integrands to O(e^2). Uses scaled Bessel functions
    ive(n, c) = I_n(c) exp(-c), which is exactly the combination needed."""
    rp = a * (1 - e)
    rho_p = density(rp - RE)
    H = scale_height(rp - RE)
    c = a * e / H
    I0, I1, I2, I3 = (ive(n, c) for n in range(4))
    da = -2 * np.pi * B * a * a * rho_p * (I0 + 2 * e * I1 + 0.75 * e * e * (I0 + I2))
    de = -2 * np.pi * B * a * rho_p * (1 - e * e) * (
        I1 + 0.5 * e * (I0 + I2) + 0.125 * e * e * (3 * I1 + I3))
    return da, de


def propagate_averaged(h_p, h_a, B, F=1.0, rate=per_rev_quad, h_end=H_REENTRY):
    """Integrate the orbit-averaged equations in (a, e) until perigee falls to
    h_end. Returns (t [s], a [m], e) arrays."""
    rp, ra = RE + h_p, RE + h_a
    y0 = [(rp + ra) / 2, (ra - rp) / (ra + rp)]

    def rhs(t, y):
        a, e = y
        e = max(e, 0.0)
        T = 2 * np.pi * np.sqrt(a ** 3 / MU)
        if rate is per_rev_quad:
            da, de = rate(a, e, B, F)
        else:
            da, de = rate(a, e, B)
            da, de = F * da, F * de
        return [da / T, de / T if e > 0 else 0.0]

    def perigee_low(t, y):
        return y[0] * (1 - max(y[1], 0.0)) - (RE + h_end)
    perigee_low.terminal = True

    sol = solve_ivp(rhs, [0, 1e11], y0, events=perigee_low, rtol=1e-10,
                    atol=[1e-4, 1e-12], method="DOP853", dense_output=False)
    return sol.t, sol.y[0], np.maximum(sol.y[1], 0.0)


def rotation_factor(a, inc):
    """King-Hele's co-rotating atmosphere factor for a near-circular orbit,
    F = (1 - r w cos i / v)^2, averaged effect on the along-track drag."""
    return (1 - a * OMEGA_E * np.cos(inc) / np.sqrt(MU / a)) ** 2


# ------------------------------------------------------------- Cartesian

def elements_to_state(a, e, inc, argp=0.0, raan=0.0, nu=0.0):
    p = a * (1 - e * e)
    r = p / (1 + e * np.cos(nu))
    r_pf = r * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pf = np.sqrt(MU / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    cO, sO, ci, si, cw, sw = (np.cos(raan), np.sin(raan), np.cos(inc),
                              np.sin(inc), np.cos(argp), np.sin(argp))
    R = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci]])
    return R @ r_pf, R @ v_pf


def state_to_ae(r, v):
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    a = 1.0 / (2.0 / rn - vn * vn / MU)
    evec = ((vn * vn - MU / rn) * r - np.dot(r, v) * v) / MU
    return a, np.linalg.norm(evec)


def propagate_cartesian(h_p, h_a, B, inc=0.0, rotating=False,
                        h_stop=H_REENTRY, t_max=1e9):
    """Two-body + drag truth. Stops when the radius first drops below
    RE + h_stop (on a decaying orbit that happens at perigee).
    Returns the solve_ivp solution (dense output enabled)."""
    rp, ra = RE + h_p, RE + h_a
    a, e = (rp + ra) / 2, (ra - rp) / (ra + rp)
    r0, v0 = elements_to_state(a, e, inc)
    w = np.array([0.0, 0.0, OMEGA_E if rotating else 0.0])

    def rhs(t, y):
        r, v = y[:3], y[3:]
        rn = np.sqrt(r @ r)
        vrel = v - np.cross(w, r)
        acc = -MU * r / rn ** 3 - 0.5 * B * density(rn - RE) * np.sqrt(vrel @ vrel) * vrel
        return np.concatenate((v, acc))

    def low(t, y):
        return np.sqrt(y[:3] @ y[:3]) - (RE + h_stop)
    low.terminal = True

    return solve_ivp(rhs, [0, t_max], np.concatenate((r0, v0)), events=low,
                     method="DOP853", rtol=1e-11, atol=1e-6, dense_output=True)
