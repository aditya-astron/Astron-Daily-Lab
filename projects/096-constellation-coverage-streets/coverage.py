# Astron Built this AP
# Project 096 | Orbital Mechanics | Continuous global coverage: polar streets of coverage vs Walker delta patterns
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Geometry and coverage engine for circular-orbit constellations.

Global single coverage is a purely geometric property of the instantaneous
sub-satellite points: every point on the sphere must lie within the coverage
half-angle theta (Earth central angle) of at least one satellite. Earth
rotation does not matter, because the requirement is over the whole sphere
at every instant.

The quantity that sizes a constellation is the instantaneous coverage radius

    R(t) = max over sphere points x of  min over satellites k of angle(x, s_k)

i.e. the largest empty spherical cap. Its centre is a vertex of the spherical
Voronoi diagram, which is dual to the convex hull of the satellite unit
vectors: each hull facet n.x = d bounds an empty cap of angular radius
arccos(d) centred on its outward normal n. So R(t) is exact from one convex
hull, with no ground grid. This is exact whenever R < 90 deg (the origin
lies inside the hull). If every satellite fits in one open hemisphere, the
true R exceeds 90 deg and can be set by just two satellites; both engines
then return a value that is >= 90 deg and <= the true R, which is all a
coverage search needs. Two independent implementations are provided:
scipy's Qhull (any size) and brute-force enumeration of satellite triples
(vectorised over time, used for the Walker search with T <= 15).
"""
from itertools import combinations

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.spatial import ConvexHull

RE_KM = 6378.137
MU_KM3S2 = 398600.4418


# ----------------------------------------------------------------- geometry
def cap_half_angle(h_km, elev_rad, re=RE_KM):
    """Earth central angle covered above minimum elevation eps:
    theta = arccos(Re cos(eps) / (Re + h)) - eps."""
    return np.arccos(re * np.cos(elev_rad) / (re + h_km)) - elev_rad


def altitude_for_cap(theta_rad, elev_rad, re=RE_KM):
    """Inverse of cap_half_angle: Re + h = Re cos(eps) / cos(theta + eps)."""
    return re * np.cos(elev_rad) / np.cos(theta_rad + elev_rad) - re


def orbit_unit_vectors(raan, inc, u):
    """Unit position vectors for circular orbits, broadcasting over inputs.
    Returns array of shape broadcast(raan, inc, u) + (3,)."""
    raan, inc, u = np.broadcast_arrays(raan, inc, u)
    cO, sO, ci, si = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc)
    cu, su = np.cos(u), np.sin(u)
    return np.stack([cO * cu - sO * su * ci,
                     sO * cu + cO * su * ci,
                     su * si], axis=-1)


# ----------------------------------------------------------- constellations
def walker_delta(T, P, F, inc):
    """Walker T/P/F: P planes, RAAN 2*pi*j/P, S = T/P satellites per plane,
    in-plane spacing 2*pi/S, inter-plane phase step 2*pi*F/T.
    Returns (raan, inc, u0) arrays and the repeat interval in argument of
    latitude (2*pi/S is always a repeat interval of the geometry)."""
    assert T % P == 0 and 0 <= F < P
    S = T // P
    j, k = np.meshgrid(np.arange(P), np.arange(S), indexing="ij")
    raan = 2 * np.pi * j.ravel() / P
    u0 = 2 * np.pi * k.ravel() / S + 2 * np.pi * F * j.ravel() / T
    return raan, np.full(T, inc), u0, 2 * np.pi / S


def polar_streets(p, s, d_raan, inc=np.pi / 2, phase=None):
    """p co-rotating near-polar planes spaced d_raan in RAAN, s satellites
    per plane. Adjacent planes are phased by `phase`, default half the
    in-plane spacing (pi/s), which lets neighbouring streets interlock."""
    if phase is None:
        phase = np.pi / s
    j, k = np.meshgrid(np.arange(p), np.arange(s), indexing="ij")
    raan = d_raan * j.ravel()
    u0 = 2 * np.pi * k.ravel() / s + phase * j.ravel()
    return raan, np.full(p * s, inc), u0, 2 * np.pi / s


def positions(const, du):
    """Satellite unit vectors after the argument of latitude advances by du
    (scalar or array of shape (M,)). Returns (T,3) or (M,T,3)."""
    raan, inc, u0 = const[:3]
    du = np.asarray(du, dtype=float)
    return orbit_unit_vectors(raan, inc, u0 + du[..., None])


# ------------------------------------------------- instantaneous radius R(t)
def coverage_radius_hull(V):
    """Largest empty spherical cap among unit vectors V (N,3), via Qhull.
    Facet equations are n.x + off <= 0 inside with unit outward n, so the
    facet plane is n.x = -off and its empty cap radius is arccos(-off)."""
    hull = ConvexHull(V)
    d = -hull.equations[:, 3]
    return float(np.arccos(np.clip(d, -1.0, 1.0)).max())


def coverage_radius_hull_center(V):
    """Same as coverage_radius_hull but also returns the worst point."""
    hull = ConvexHull(V)
    d = -hull.equations[:, 3]
    i = int(np.argmin(d))
    return float(np.arccos(np.clip(d[i], -1, 1))), hull.equations[i, :3]


_TRIPLES = {}


def _triples(n):
    if n not in _TRIPLES:
        _TRIPLES[n] = np.array(list(combinations(range(n), 3)))
    return _TRIPLES[n]


def coverage_radius_triples(V, tol=1e-12):
    """Brute-force Delaunay: every satellite triple defines two candidate
    caps (centres +/- n through the three points); a cap is a Voronoi vertex
    if no satellite lies strictly inside it. V has shape (..., N, 3); the
    leading axes (time samples) are vectorised. Cost O(N^4) per instant."""
    V = np.asarray(V)
    tri = _triples(V.shape[-2])
    a, b, c = V[..., tri[:, 0], :], V[..., tri[:, 1], :], V[..., tri[:, 2], :]
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.where(norm > 0, norm, 1.0)
    d = np.sum(n * a, axis=-1)                       # (..., K)
    proj = np.einsum("...kx,...jx->...kj", n, V)     # (..., K, N)
    best = np.full(V.shape[:-2], -np.inf)
    for sgn in (1.0, -1.0):
        empty = np.all(sgn * proj <= sgn * d[..., None] + tol, axis=-1)
        rad = np.where(empty & (norm[..., 0] > 1e-12),
                       np.arccos(np.clip(sgn * d, -1, 1)), -np.inf)
        best = np.maximum(best, rad.max(axis=-1))
    return best


# ---------------------------------------------------- worst case over time
def worst_coverage_radius(const, n_samples=240, engine="hull", refine=3):
    """max over one repeat interval of R(t). Dense sampling, then bounded
    scalar refinement around the best few samples (R(t) is piecewise smooth,
    its maxima sit either inside a smooth piece or at a Delaunay flip)."""
    period = const[3]
    du = np.linspace(0.0, period, n_samples, endpoint=False)
    if engine == "triples":
        R = coverage_radius_triples(positions(const, du))
        f = lambda x: -float(coverage_radius_triples(positions(const, x)))
    else:
        R = np.array([coverage_radius_hull(positions(const, x)) for x in du])
        f = lambda x: -coverage_radius_hull(positions(const, x))
    h = period / n_samples
    best_val, best_du = float(R.max()), float(du[np.argmax(R)])
    for idx in np.argsort(R)[::-1][:refine]:
        res = minimize_scalar(f, bounds=(du[idx] - h, du[idx] + h),
                              method="bounded", options={"xatol": 1e-11})
        if -res.fun > best_val:
            best_val, best_du = -res.fun, float(res.x)
    return best_val, best_du


# ---------------------------------------------------------- Rider streets
def street_half_width(theta, s):
    """Half-width c of the continuously covered street under one plane of s
    equally spaced satellites: cos(theta) = cos(c) cos(pi/s)."""
    x = np.cos(theta) / np.cos(np.pi / s)
    return np.arccos(x) if x <= 1.0 else np.nan


def rider_planes_needed(theta, s):
    """Polar planes needed for global coverage (Rider / Adams):
    co-rotating neighbours may be (theta + c) apart, the counter-rotating
    seam only 2c, and (p - 1)(theta + c) + 2c >= pi."""
    c = street_half_width(theta, s)
    if not np.isfinite(c):
        return None
    return int(np.ceil(1.0 + (np.pi - 2 * c) / (theta + c) - 1e-12))


def rider_min_theta(p, s):
    """Smallest theta for which p planes of s satellites close the sphere:
    root of (p - 1)(theta + c) + 2c - pi = 0."""
    g = lambda th: (p - 1) * (th + street_half_width(th, s)) + \
        2 * street_half_width(th, s) - np.pi
    lo = np.pi / s + 1e-12
    return brentq(g, lo, np.pi / 2, xtol=1e-14)


def rider_design(p, s):
    """Optimal polar design: (theta, c, co-rotating spacing, seam width)."""
    th = rider_min_theta(p, s)
    c = street_half_width(th, s)
    return th, c, th + c, np.pi - (p - 1) * (th + c)


def best_polar(theta, s_max=60):
    """Minimum-satellite polar constellation for a given cap half-angle."""
    best = None
    for s in range(3, s_max + 1):
        p = rider_planes_needed(theta, s)
        if p is None:
            continue
        if best is None or p * s < best[0] or (p * s == best[0] and p < best[1]):
            best = (p * s, p, s)
    return best


# --------------------------------------------------------- Walker search
def walker_worst(T, P, F, inc, n_samples=120, refine=2):
    return worst_coverage_radius(walker_delta(T, P, F, inc), n_samples,
                                 engine="triples", refine=refine)[0]


def walker_optimise(T, P, F, inc_grid_deg=np.arange(30.0, 90.1, 2.0),
                    n_samples=72):
    """Inclination minimising the worst-case coverage radius of T/P/F:
    coarse grid then bounded refinement (minimax over i of max over t)."""
    coarse = np.array([walker_worst(T, P, F, np.radians(i), n_samples, 1)
                       for i in inc_grid_deg])
    k = int(np.argmin(coarse))
    lo = np.radians(inc_grid_deg[max(k - 1, 0)])
    hi = np.radians(inc_grid_deg[min(k + 1, len(inc_grid_deg) - 1)])
    res = minimize_scalar(lambda i: walker_worst(T, P, F, i, 2 * n_samples),
                          bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-5})
    return float(res.fun), float(res.x)


def walker_patterns(T):
    for P in range(2, T + 1):
        if T % P == 0:
            for F in range(P):
                yield P, F


def elevation_for_cap(theta_rad, h_km, re=RE_KM):
    """Minimum elevation at which a satellite at h covers central angle
    theta: tan(eps) = (cos(theta) - Re/(Re+h)) / sin(theta)."""
    return np.arctan2(np.cos(theta_rad) - re / (re + h_km), np.sin(theta_rad))


def orbital_period_s(h_km):
    return 2 * np.pi * np.sqrt((RE_KM + h_km) ** 3 / MU_KM3S2)
