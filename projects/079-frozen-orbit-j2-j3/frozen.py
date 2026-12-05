# Astron Built this AP
# Project 079 | Orbital mechanics | Frozen-orbit eccentricity under J2 and J3
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
"""
Frozen-orbit design for a low Earth orbit under the J2 and J3 zonals.

Two models of the same physics:

1. Mean elements. The disturbing function averaged over the mean anomaly,
   exact in e (first order in J2 and J3):

       R2 = (mu J2 Re^2 / a^3) (1/2 - 3/4 s^2) eta^-3
       R3 = (3/2)(mu J3 Re^3 / a^4) s (1 - 5/4 s^2) zeta eta^-5

   with s = sin i, eta^2 = 1 - e^2, and the nonsingular eccentricity
   vector xi = e cos w, zeta = e sin w. Lagrange's equations rewritten in
   (xi, zeta) stay finite at e = 0:

       dxi/dt   = -eta/(n a^2) R_zeta + zeta cot i R_i / (n a^2 eta)
       dzeta/dt =  eta/(n a^2) R_xi   - xi   cot i R_i / (n a^2 eta)
       di/dt    =  cot i (xi R_zeta - zeta R_xi) / (n a^2 eta)
       dO/dt    =  R_i / (n a^2 eta sin i)

   The frozen point is xi = 0 and dxi/dt = 0, which to first order in e is
       e_f = -(J3 / 2 J2)(Re / a) sin i,   w = 90 deg.
   Around it the vector circulates at the J2 apsidal rate
       dw/dt = (3/4) n J2 (Re/a)^2 (4 - 5 sin^2 i) / eta^4.

2. Osculating truth. Cartesian two-body + J2 + J3 point-mass gravity,
   integrated with DOP853. "Mean" elements are taken as the time average of
   the osculating (xi, zeta, i, a) over each nodal revolution; this kills
   the short-period J2 terms (frequencies u, 2u, 3u) without needing
   Brouwer's mapping. The initial osculating state is found by iterating
   until the first-revolution averages hit the requested mean values.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

MU = 398600.4418          # km^3/s^2
RE = 6378.137             # km
J2 = 1.08262668e-3        # EGM96, unnormalised
J3 = -2.53265649e-6
DAY = 86400.0
SIDEREAL_YEAR_RATE = 2.0 * np.pi / (365.2421897 * DAY)   # rad/s, SSO node rate


# ---------------------------------------------------------------- mean model
def _coeffs(a, i, j2=J2, j3=J3):
    s, c = np.sin(i), np.cos(i)
    k2 = MU * j2 * RE**2 / a**3
    k3 = 1.5 * MU * j3 * RE**3 / a**4
    B = k2 * (0.5 - 0.75 * s * s)
    Bi = k2 * (-1.5 * s * c)
    D = k3 * s * (1.0 - 1.25 * s * s)
    Di = k3 * c * (1.0 - 3.75 * s * s)
    return B, Bi, D, Di


def mean_potential(a, xi, zeta, i, j2=J2, j3=J3):
    """Closed-form orbit-averaged disturbing function R2 + R3 (km^2/s^2)."""
    B, _, D, _ = _coeffs(a, i, j2, j3)
    eta = np.sqrt(1.0 - xi * xi - zeta * zeta)
    return B * eta**-3 + D * zeta * eta**-5


def potential_partials(a, xi, zeta, i, j2=J2, j3=J3):
    """(R_xi, R_zeta, R_i) of the averaged disturbing function."""
    B, Bi, D, Di = _coeffs(a, i, j2, j3)
    eta2 = 1.0 - xi * xi - zeta * zeta
    e5, e7 = eta2**-2.5, eta2**-3.5
    R_xi = 3 * B * xi * e5 + 5 * D * zeta * xi * e7
    R_zeta = 3 * B * zeta * e5 + D * (e5 + 5 * zeta * zeta * e7)
    R_i = Bi * eta2**-1.5 + Di * zeta * e5
    return R_xi, R_zeta, R_i


def mean_rates(a, xi, zeta, i, j2=J2, j3=J3):
    """d/dt of (xi, zeta, i, Omega) from the averaged J2+J3 field."""
    n = np.sqrt(MU / a**3)
    eta = np.sqrt(1.0 - xi * xi - zeta * zeta)
    R_xi, R_zeta, R_i = potential_partials(a, xi, zeta, i, j2, j3)
    na2 = n * a * a
    cot = np.cos(i) / np.sin(i)
    dxi = -eta / na2 * R_zeta + zeta * cot * R_i / (na2 * eta)
    dzeta = eta / na2 * R_xi - xi * cot * R_i / (na2 * eta)
    di = cot * (xi * R_zeta - zeta * R_xi) / (na2 * eta)
    dO = R_i / (na2 * eta * np.sin(i))
    return dxi, dzeta, di, dO


def apsidal_rate(a, i, e=0.0):
    """J2 secular dw/dt (rad/s)."""
    n = np.sqrt(MU / a**3)
    return 0.75 * n * J2 * (RE / a) ** 2 * (4 - 5 * np.sin(i) ** 2) / (1 - e * e) ** 2


def frozen_e_first_order(a, i):
    return -J3 / (2 * J2) * (RE / a) * np.sin(i)


def frozen_e_exact(a, i):
    """Root of dxi/dt = 0 on xi = 0 (w = 90 deg if J3 < 0), exact in e."""
    f = lambda z: mean_rates(a, 0.0, z, i)[0]
    e1 = frozen_e_first_order(a, i)
    lo, hi = sorted((0.5 * e1, 1.5 * e1))
    if f(lo) * f(hi) > 0:
        # within ~0.05 deg of the critical inclination the J2 term that
        # sets e_f vanishes and the root leaves the first-order bracket
        return np.nan
    return brentq(f, lo, hi, xtol=1e-16, rtol=1e-14)


def sso_inclination(a, e=0.0):
    """Inclination giving a J2 node rate of +360 deg per tropical year."""
    n = np.sqrt(MU / a**3)
    k = -1.5 * n * J2 * (RE / (a * (1 - e * e))) ** 2
    return np.arccos(SIDEREAL_YEAR_RATE / k)


def propagate_mean(a, xi0, zeta0, i0, t_end, n_out=2000):
    """Integrate the averaged equations (a is constant in the mean)."""
    def rhs(t, y):
        dxi, dz, di, _ = mean_rates(a, y[0], y[1], y[2])
        return [dxi, dz, di]
    t = np.linspace(0, t_end, n_out)
    sol = solve_ivp(rhs, (0, t_end), [xi0, zeta0, i0], method="DOP853",
                    t_eval=t, rtol=1e-12, atol=1e-15)
    return sol.t, sol.y


# ------------------------------------------------------- osculating model
def accel(r, j2=J2, j3=J3):
    """Point mass + J2 + J3 acceleration (km/s^2), r shape (3,) or (3, N)."""
    x, y, z = r
    r2 = x * x + y * y + z * z
    rn = np.sqrt(r2)
    zr2 = z * z / r2
    a0 = -MU / (r2 * rn)
    f2 = 1.5 * j2 * MU * RE**2 / (r2 * r2 * rn)
    f3 = 2.5 * j3 * MU * RE**3 / (r2 * r2 * r2 * rn)
    ax = a0 * x + f2 * x * (5 * zr2 - 1) - f3 * x * (3 * z - 7 * z * zr2)
    ay = a0 * y + f2 * y * (5 * zr2 - 1) - f3 * y * (3 * z - 7 * z * zr2)
    az = a0 * z + f2 * z * (5 * zr2 - 3) - f3 * (6 * z * z - 7 * z * z * zr2 - 0.6 * r2)
    return np.array([ax, ay, az])


def potential(r, j2=J2, j3=J3):
    """Force potential U (dU/dr = acceleration), km^2/s^2."""
    x, y, z = r
    rn = np.sqrt(x * x + y * y + z * z)
    sphi = z / rn
    P2 = 0.5 * (3 * sphi**2 - 1)
    P3 = 0.5 * (5 * sphi**3 - 3 * sphi)
    return MU / rn * (1 - j2 * (RE / rn) ** 2 * P2 - j3 * (RE / rn) ** 3 * P3)


def elements_to_state(a, xi, zeta, i, raan, u):
    """Near-circular elements (argument of latitude u) to inertial r, v."""
    e = np.hypot(xi, zeta)
    w = np.arctan2(zeta, xi)
    f = u - w
    p = a * (1 - e * e)
    r = p / (1 + e * np.cos(f))
    rp = r * np.array([np.cos(f), np.sin(f), 0.0])
    vp = np.sqrt(MU / p) * np.array([-np.sin(f), e + np.cos(f), 0.0])
    cO, sO, ci, si, cw, sw = (np.cos(raan), np.sin(raan), np.cos(i),
                              np.sin(i), np.cos(w), np.sin(w))
    Q = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci]])
    return Q @ rp, Q @ vp


def state_to_elements(r, v):
    """Osculating (a, xi, zeta, i) from r, v; works column-wise on (3, N)."""
    rn = np.linalg.norm(r, axis=0)
    v2 = np.sum(v * v, axis=0)
    h = np.cross(r, v, axis=0)
    hn = np.linalg.norm(h, axis=0)
    i = np.arccos(h[2] / hn)
    node = np.array([-h[1], h[0], np.zeros_like(h[0])])
    node /= np.linalg.norm(node, axis=0)
    evec = ((v2 - MU / rn) * r - np.sum(r * v, axis=0) * v) / MU
    a = 1.0 / (2.0 / rn - v2 / MU)
    # e components along the node line and along h x node
    m = np.cross(h / hn, node, axis=0)
    xi = np.sum(evec * node, axis=0)
    zeta = np.sum(evec * m, axis=0)
    return a, xi, zeta, i


def _rhs(t, y):
    return np.concatenate((y[3:], accel(y[:3])))


def _node_event(t, y):
    return y[2]
_node_event.direction = 1


def _apex_event(t, y):
    return y[5]
_apex_event.direction = -1   # vz goes + to -: northernmost point


def propagate_osc(r0, v0, t_end, rtol=1e-11):
    sol = solve_ivp(_rhs, (0, t_end), np.concatenate((r0, v0)),
                    method="DOP853", rtol=rtol, atol=1e-12 * np.ones(6),
                    dense_output=True, events=(_node_event, _apex_event))
    return sol


def rev_averages(sol, n_pts=128):
    """Time-averaged (a, xi, zeta, i) over each node-to-node revolution."""
    tn = sol.t_events[0]
    y0 = sol.sol(0.0)
    if abs(y0[2]) < 1e-6 and y0[5] > 0 and (tn.size == 0 or tn[0] > 1e-6):
        tn = np.concatenate(([0.0], tn))     # started on an ascending node
    out = []
    for t0, t1 in zip(tn[:-1], tn[1:]):
        # periodic trapezoid: endpoints counted once
        ts = t0 + (t1 - t0) * np.arange(n_pts) / n_pts
        Y = sol.sol(ts)
        a, xi, zeta, i = state_to_elements(Y[:3], Y[3:])
        out.append((0.5 * (t0 + t1), a.mean(), xi.mean(), zeta.mean(), i.mean()))
    return np.array(out)


def osculating_start(a_m, xi_m, zeta_m, i_m, tol=1e-10, max_iter=12):
    """Osculating state at an ascending node whose first-rev averages equal
    the requested mean (a, xi, zeta, i). Fixed-point iteration: the map from
    osculating to averaged elements is the identity plus an O(J2) offset."""
    x = np.array([a_m, xi_m, zeta_m, i_m], float)
    target = x.copy()
    T = 2 * np.pi * np.sqrt(a_m**3 / MU)
    for it in range(max_iter):
        r0, v0 = elements_to_state(*x, 0.0, 0.0)
        sol = propagate_osc(r0, v0, 1.02 * T)
        avg = rev_averages(sol)[0, 1:]
        err = target - avg
        scale = np.array([a_m, 1.0, 1.0, 1.0])
        if np.max(np.abs(err / scale)) < tol:
            return r0, v0, it
        x = x + err
    raise RuntimeError("osculating start did not converge")


def fit_circle(x, y):
    """Algebraic (Kasa) least-squares circle: centre (xc, yc), radius."""
    A = np.column_stack((x, y, np.ones_like(x)))
    b = x * x + y * y
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    xc, yc = c[0] / 2, c[1] / 2
    return xc, yc, np.sqrt(c[2] + xc * xc + yc * yc)
