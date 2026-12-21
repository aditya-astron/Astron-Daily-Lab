# Astron Built this AP
# Project 121 | Orbital mechanics | Optimal plane-change split for LEO to GEO transfers
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""
LEO to GEO with an inclination change: how should the plane change be split
between the burns, and when does a three-impulse supersynchronous
(bi-elliptic) transfer beat the two-impulse Hohmann?

Every impulse here happens on the line of nodes, so a burn that takes speed
va to speed vb while turning the plane by theta costs (law of cosines)

    dv = sqrt(va^2 + vb^2 - 2 va vb cos theta)

Two-impulse: burns at r1 and r2, angles a1 + a2 = di.
Three-impulse: r1 -> apoapsis rb, raise periapsis to r2 at rb, circularise
at r2; angles a1 + a2 + a3 = di. As rb -> inf the middle burn costs nothing
and the total tends to (sqrt2 - 1)(v1 + v2) for any di.
"""
import math
import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar

MU = 398600.4418          # km^3/s^2, Earth GM
RE = 6378.137             # km
R_GEO = 42164.17          # km


def vcirc(r):
    return math.sqrt(MU / r)


def vconic(r, a):
    """Vis-viva speed at radius r on an orbit of semi-major axis a."""
    return math.sqrt(MU * (2.0 / r - 1.0 / a))


def burn(va, vb, theta):
    # max() guards the tiny negative rounding when va == vb and theta == 0
    return math.sqrt(max(va * va + vb * vb - 2.0 * va * vb * math.cos(theta), 0.0))


# ---------------------------------------------------------------- coplanar
def hohmann(r1, r2):
    a = 0.5 * (r1 + r2)
    return vconic(r1, a) - vcirc(r1), vcirc(r2) - vconic(r2, a)


def bielliptic(r1, r2, rb):
    a1, a2 = 0.5 * (r1 + rb), 0.5 * (r2 + rb)
    return (vconic(r1, a1) - vcirc(r1),
            vconic(rb, a2) - vconic(rb, a1),
            vconic(r2, a2) - vcirc(r2))   # retro burn at r2 when rb > r2


def bielliptic_crossovers():
    """Radius ratios R = r2/r1 where bi-elliptic starts to win.

    R_inf: bi-elliptic with rb -> inf ties Hohmann (11.9388).
    R_all: bi-elliptic with any rb > r2 beats Hohmann (15.5817), found
           where d(total)/d(rb) at rb = r2 changes sign.
    """
    def hoh(R):
        return sum(hohmann(1.0, R))

    def inf_limit(R):
        return (math.sqrt(2) - 1) * (vcirc(1.0) + vcirc(R))

    # work in units with r1 = 1 so the ratio alone matters
    R_inf = brentq(lambda R: hoh(R) - inf_limit(R), 5.0, 14.0, xtol=1e-13)

    def slope(R):
        h = 1e-6 * R
        return sum(bielliptic(1.0, R, R + h)) - sum(bielliptic(1.0, R, R))

    R_all = brentq(slope, 13.0, 20.0, xtol=1e-12)
    return R_inf, R_all


# ---------------------------------------------------------- two-impulse
def two_impulse_speeds(r1, r2):
    a = 0.5 * (r1 + r2)
    return vcirc(r1), vconic(r1, a), vconic(r2, a), vcirc(r2)


def two_impulse_cost(r1, r2, di, a1):
    v1, vp, va, v2 = two_impulse_speeds(r1, r2)
    return burn(v1, vp, a1), burn(va, v2, di - a1)


def two_impulse_optimum(r1, r2, di):
    res = minimize_scalar(lambda a: sum(two_impulse_cost(r1, r2, di, a)),
                          bounds=(0.0, di), method="bounded",
                          options={"xatol": 1e-12})
    return res.x, res.fun


def two_impulse_stationarity(r1, r2, di, a1):
    """d(total)/d(a1): zero at the optimum (an interior one)."""
    v1, vp, va, v2 = two_impulse_speeds(r1, r2)
    d1, d2 = two_impulse_cost(r1, r2, di, a1)
    return v1 * vp * math.sin(a1) / d1 - va * v2 * math.sin(di - a1) / d2


# -------------------------------------------------------- three-impulse
def three_impulse_speeds(r1, r2, rb):
    a1, a2 = 0.5 * (r1 + rb), 0.5 * (r2 + rb)
    return (vcirc(r1), vconic(r1, a1),      # burn 1 at r1
            vconic(rb, a1), vconic(rb, a2),  # burn 2 at rb
            vconic(r2, a2), vcirc(r2))       # burn 3 at r2


def three_impulse_cost(r1, r2, rb, di, a1, a2):
    v1, vp1, va1, va2, vp2, v2 = three_impulse_speeds(r1, r2, rb)
    return (burn(v1, vp1, a1), burn(va1, va2, a2), burn(vp2, v2, di - a1 - a2))


def three_impulse_angles(r1, r2, rb, di):
    """Best (a1, a2) for fixed rb. The cost is convex in the angles, so a
    bounded quasi-Newton from a sensible start is enough."""
    def f(x):
        return sum(three_impulse_cost(r1, r2, rb, di, x[0], x[1]))
    cons = ({"type": "ineq", "fun": lambda x: di - x[0] - x[1]},)
    best = None
    for x0 in ([0.02 * di, 0.96 * di], [0.1 * di, 0.5 * di]):
        res = minimize(f, x0, bounds=[(0, di), (0, di)], constraints=cons,
                       method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun


def three_impulse_optimum(r1, r2, di, rb_max, r_final=None):
    """Minimise over rb in [r2, rb_max] and the two free angles.
    r_final, if given, is the target circle and r2 only the lower rb bound."""
    rf = r2 if r_final is None else r_final
    g = lambda rb: three_impulse_angles(r1, rf, rb, di)[1]
    # dense log scan then a local bounded search around the best point
    grid = np.geomspace(r2, rb_max, 120)
    vals = [g(rb) for rb in grid]
    k = int(np.argmin(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    if hi > lo:
        res = minimize_scalar(g, bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-3})
        rb = res.x if res.fun <= vals[k] else grid[k]
    else:
        rb = grid[k]
    # snap back to the end point when refinement gains nothing, so a
    # degenerate rb = r2 answer is reported as the Hohmann transfer
    if g(rb) >= vals[0] - 1e-6:          # 1 mm/s: below optimiser noise
        rb = grid[0]
    ang, dv = three_impulse_angles(r1, rf, rb, di)
    return rb, ang, dv


def transfer_time_h(r1, r2, rb=None):
    if rb is None or rb <= r2 * (1 + 1e-9):   # rb = r2 is the Hohmann transfer
        a = 0.5 * (r1 + r2)
        return math.pi * math.sqrt(a ** 3 / MU) / 3600.0
    a1, a2 = 0.5 * (r1 + rb), 0.5 * (r2 + rb)
    return math.pi * (math.sqrt(a1 ** 3 / MU) + math.sqrt(a2 ** 3 / MU)) / 3600.0


def best_supersynchronous(r1, r2, di, rb_max, rb_min_factor=1.0001):
    """Cheapest three-impulse transfer with rb strictly above r2.

    The cost is not monotone in rb: around di ~ 40 deg it dips just above
    GEO, rises, then falls again toward the rb -> inf limit, so the search
    keeps both a dense scan and a local refinement."""
    return three_impulse_optimum(r1, r2 * rb_min_factor, di, rb_max,
                                 r_final=r2)


def crossover_inclination(r1, r2, rb_max):
    """Inclination change above which some supersynchronous transfer with
    r2 < rb <= rb_max beats the best two-impulse transfer."""
    def diff(di):
        return (best_supersynchronous(r1, r2, di, rb_max)[2]
                - two_impulse_optimum(r1, r2, di)[1])
    return brentq(diff, math.radians(10), math.radians(89), xtol=1e-7)


def slope_at_geo(r1, r2, di, h=1e-4):
    """d(best cost)/d(rb) at rb = r2+, angles re-optimised (km/s per km).
    Negative means any small supersynchronous apogee already helps."""
    c0 = two_impulse_optimum(r1, r2, di)[1]
    c1 = three_impulse_angles(r1, r2, r2 * (1 + h), di)[1]
    return (c1 - c0) / (r2 * h)


def slope_crossover_inclination(r1, r2):
    return brentq(lambda di: slope_at_geo(r1, r2, di), math.radians(10),
                  math.radians(80), xtol=1e-9)


def crossover_inclination_inf(r1, r2):
    lim = (math.sqrt(2) - 1) * (vcirc(r1) + vcirc(r2))
    return brentq(lambda di: two_impulse_optimum(r1, r2, di)[1] - lim,
                  math.radians(1), math.radians(89), xtol=1e-12)
