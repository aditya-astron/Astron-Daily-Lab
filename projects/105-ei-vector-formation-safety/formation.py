# Astron Built this AP
# Project 105 | Orbital mechanics | E/I-vector separation for passively safe formation flying under J2
# Author: Aditya (aditya-astron)
# Date: 2026-12-14 IST
"""
Relative orbital elements (ROE) for two spacecraft in near-circular LEO and
the radial/cross-track (RN) separation they guarantee.

Quasi-nonsingular ROE of a deputy (d) relative to a chief (c), all
dimensionless (D'Amico 2010):

    da  = (a_d - a_c) / a_c
    dl  = (u_d - u_c) + (Om_d - Om_c) cos i_c          u = omega + M
    de  = e_d (cos w_d, sin w_d) - e_c (cos w_c, sin w_c)
    di  = (i_d - i_c, (Om_d - Om_c) sin i_c)

First-order relative motion in the chief RTN frame (circular chief, u the
chief mean argument of latitude):

    R/a =  da - dex cos u - dey sin u
    T/a =  dl + 2 dex sin u - 2 dey cos u        (plus -1.5 da * du drift)
    N/a =  dix sin u - diy cos u

Along-track position is the poorly known one (drag, manoeuvre errors), so
passive safety is judged on the RN projection alone. With da = 0 the RN
trajectory is an ellipse and its closest approach to the chief is

    d_min = sqrt(2) a |de . di| / sqrt(de^2 + di^2 + |de + di| |de - di|)

which is a|de| when de and di are parallel with equal length and zero when
they are perpendicular. For equal lengths d and an angle D between them the
formula collapses to d_min = a d sqrt(1 - |sin D|).

Under J2 the vector de rotates at the apsidal rate
    w_dot = 0.75 n J2 (Re/a)^2 (5 cos^2 i - 1)
while di stays fixed if dix = 0 (no differential nodal drift). A parallel
e/i configuration therefore decays and needs periodic re-phasing; the time
to reach a threshold follows from the sqrt(1 - |sin D|) law.
"""

import numpy as np
from scipy.integrate import solve_ivp

MU = 3.986004418e14       # m^3/s^2
RE = 6378137.0            # m
J2 = 1.08262668e-3


# ---------------------------------------------------------------- Kepler

def kepler_E(M, e, tol=1e-15):
    """Eccentric anomaly by Newton; e < 0.1 here so E0 = M converges fast."""
    E = np.array(M, dtype=float)
    for _ in range(30):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - dE
        if np.max(np.abs(dE)) < tol:
            break
    return E


def oe_to_rv(oe, mu=MU):
    """Classical elements (a, e, i, RAAN, argp, M) -> ECI position, velocity."""
    a, e, i, Om, w, M = oe
    E = kepler_E(M, e)
    cE, sE = np.cos(E), np.sin(E)
    r = a * (1.0 - e * cE)
    xp, yp = a * (cE - e), a * np.sqrt(1 - e * e) * sE
    rdot = np.sqrt(mu * a) / r
    vxp, vyp = -rdot * sE, rdot * np.sqrt(1 - e * e) * cE
    cO, sO, cw, sw, ci, si = np.cos(Om), np.sin(Om), np.cos(w), np.sin(w), np.cos(i), np.sin(i)
    P = np.array([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si])
    Q = np.array([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si])
    return xp * P + yp * Q, vxp * P + vyp * Q


def rv_to_oe(r, v, mu=MU):
    """ECI state -> classical elements (osculating)."""
    rn = np.linalg.norm(r)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    nvec = np.cross([0.0, 0.0, 1.0], h)
    evec = np.cross(v, h) / mu - r / rn
    e = np.linalg.norm(evec)
    a = 1.0 / (2.0 / rn - v @ v / mu)
    i = np.arccos(h[2] / hn)
    Om = np.arctan2(nvec[1], nvec[0])
    # argument of latitude is well defined for any e
    u = np.arctan2(r[2] / np.sin(i), r[0] * np.cos(Om) + r[1] * np.sin(Om))
    w = np.arctan2(evec[2] / np.sin(i), evec[0] * np.cos(Om) + evec[1] * np.sin(Om))
    nu = u - w
    E = 2.0 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    M = E - e * np.sin(E)
    return np.array([a, e, i, Om, w, M])


# ---------------------------------------------------------------- ROE

def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def oe_to_roe(oc, od):
    ac, ec, ic, Oc, wc, Mc = oc
    ad, ed, id_, Od, wd, Md = od
    dO = wrap(Od - Oc)
    return np.array([
        (ad - ac) / ac,
        wrap((wd + Md) - (wc + Mc)) + dO * np.cos(ic),
        ed * np.cos(wd) - ec * np.cos(wc),
        ed * np.sin(wd) - ec * np.sin(wc),
        id_ - ic,
        dO * np.sin(ic),
    ])


def roe_to_oe(oc, roe):
    """Inverse of oe_to_roe (exact for the definition above)."""
    ac, ec, ic, Oc, wc, Mc = oc
    da, dl, dex, dey, dix, diy = roe
    ad = ac * (1 + da)
    id_ = ic + dix
    Od = Oc + diy / np.sin(ic)
    exd, eyd = ec * np.cos(wc) + dex, ec * np.sin(wc) + dey
    ed, wd = np.hypot(exd, eyd), np.arctan2(eyd, exd)
    ud = wc + Mc + dl - (Od - Oc) * np.cos(ic)
    return np.array([ad, ed, id_, Od, wd, ud - wd])


def roe_to_rtn(a, roe, u):
    """First-order RTN relative position for chief argument of latitude u."""
    da, dl, dex, dey, dix, diy = roe
    cu, su = np.cos(u), np.sin(u)
    R = a * (da - dex * cu - dey * su)
    T = a * (dl + 2 * dex * su - 2 * dey * cu)
    N = a * (dix * su - diy * cu)
    return np.array([R, T, N])


def dmin_rn(a, de, di):
    """Closed-form minimum RN separation for da = 0 (D'Amico & Montenbruck 2006)."""
    de, di = np.asarray(de, float), np.asarray(di, float)
    num = np.sqrt(2.0) * a * abs(de @ di)
    den = np.sqrt(de @ de + di @ di
                  + np.linalg.norm(de + di) * np.linalg.norm(de - di))
    return 0.0 if den == 0 else num / den


def dmin_rn_bruteforce(a, de, di, n=200001):
    u = np.linspace(0, 2 * np.pi, n)
    R = -a * (de[0] * np.cos(u) + de[1] * np.sin(u))
    N = a * (di[0] * np.sin(u) - di[1] * np.cos(u))
    return np.min(np.hypot(R, N))


def apsidal_rate(a, i):
    """Secular rotation rate of the eccentricity vector under J2 [rad/s]."""
    n = np.sqrt(MU / a**3)
    return 0.75 * n * J2 * (RE / a) ** 2 * (5 * np.cos(i) ** 2 - 1)


def nodal_rate(a, i):
    n = np.sqrt(MU / a**3)
    return -1.5 * n * J2 * (RE / a) ** 2 * np.cos(i)


def days_to_threshold(a, delta, d_req, i):
    """Days until a parallel, equal-length e/i pair (|de| = |di| = delta)
    rotated by J2 falls to d_req, from d = a delta sqrt(1 - |sin D|)."""
    ratio = d_req / (a * delta)
    if ratio >= 1:
        return 0.0
    D = np.arcsin(1 - ratio**2)
    return D / abs(apsidal_rate(a, i)) / 86400.0


# ---------------------------------------------------------------- truth models

def rtn_relative(rc, vc, rd):
    """Rectilinear RTN components of rd - rc for arrays of shape (k, 3)."""
    Rhat = rc / np.linalg.norm(rc, axis=1, keepdims=True)
    h = np.cross(rc, vc)
    Nhat = h / np.linalg.norm(h, axis=1, keepdims=True)
    That = np.cross(Nhat, Rhat)
    d = rd - rc
    return np.stack([np.sum(d * Rhat, 1), np.sum(d * That, 1), np.sum(d * Nhat, 1)], 1)


def keplerian_pair(oc, od, t):
    """Exact two-body positions of chief and deputy at times t."""
    out = []
    for oe in (oc, od):
        n = np.sqrt(MU / oe[0] ** 3)
        rv = [oe_to_rv(np.r_[oe[:5], oe[5] + n * tk]) for tk in t]
        out.append((np.array([x[0] for x in rv]), np.array([x[1] for x in rv])))
    return out


def j2_accel(r):
    x, y, z = r
    rn2 = x * x + y * y + z * z
    rn = np.sqrt(rn2)
    k = 1.5 * J2 * MU * RE**2 / rn**5
    zz = 5 * z * z / rn2
    return -MU * r / rn**3 + k * np.array([x * (zz - 1), y * (zz - 1), z * (zz - 3)])


def propagate_j2(oe0, t):
    """Point-mass + J2 numerical propagation (DOP853, tight tolerances)."""
    r0, v0 = oe_to_rv(oe0)
    sol = solve_ivp(lambda _, s: np.r_[s[3:], j2_accel(s[:3])], (t[0], t[-1]),
                    np.r_[r0, v0], method="DOP853", t_eval=t,
                    rtol=1e-12, atol=1e-6)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:3].T, sol.y[3:].T


def per_orbit_min(t, rtn, period):
    """Minimum RN separation in each full chief orbit."""
    k = np.floor((t - t[0]) / period).astype(int)
    d = np.hypot(rtn[:, 0], rtn[:, 2])
    norb = k.max()  # drop the incomplete last orbit
    tmid = np.array([t[k == j].mean() for j in range(norb)])
    dmin = np.array([d[k == j].min() for j in range(norb)])
    return tmid, dmin
