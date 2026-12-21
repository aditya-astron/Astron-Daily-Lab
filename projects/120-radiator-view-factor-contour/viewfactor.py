# Astron Built this AP
# Project 120 | Thermal analysis | Deployable radiator view factors by contour integration
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""
Diffuse view factors between planar polygons.

Three independent routes, so each can check the others:

1. Contour integration (Stokes' theorem applied twice, Sparrow 1963):

       A1 F12 = 1/(2 pi) * sum_i sum_j (a_i . b_j) * I_ij
       I_ij   = int_0^1 int_0^1 ln |p_i + s a_i - q_j - t b_j| ds dt

   a_i, b_j are full edge vectors and p_i, q_j their start vertices. Each
   polygon is ordered counter-clockwise about its own active normal. The
   inner integral over t is done in closed form (ln of the distance to a
   line), so the outer integral is smooth except for a log-type kink where
   edges touch, which adaptive Gauss-Kronrod handles. Shared and collinear
   edges are fine because ln r is integrable. Valid when nothing blocks the
   view and each surface lies entirely in front of the other.

2. Monte Carlo ray tracing: uniform points on surface 1, cosine-weighted
   directions, count hits on polygon 2. F = hits / N, sigma = sqrt(F(1-F)/N).

3. Closed forms from the Howell catalog for the standard configurations,
   plus Hottel's 2D result for two infinitely long hinged strips.
"""
import math
import numpy as np
from scipy.integrate import quad


# ---------------------------------------------------------------- geometry
def rectangle(origin, u, v):
    """Rectangle with corner `origin`, edges u and v. Active normal = u x v."""
    o = np.asarray(origin, float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    return np.array([o, o + u, o + u + v, o + v])


def regular_polygon(center, radius, n, normal_up=True, z=0.0):
    """n-gon inscribed in a circle, in a plane z = const, CCW about +z or -z."""
    th = 2 * np.pi * np.arange(n) / n
    if not normal_up:
        th = th[::-1]
    c = np.asarray(center, float)
    return np.column_stack([c[0] + radius * np.cos(th), c[1] + radius * np.sin(th),
                            np.full(n, z)])


def polygon_normal_area(P):
    """Unit normal (right-hand rule on vertex order) and area of a planar polygon."""
    s = np.zeros(3)
    for k in range(len(P)):
        s += np.cross(P[k], P[(k + 1) % len(P)])
    area = 0.5 * np.linalg.norm(s)
    return s / (2 * area), area


# ------------------------------------------------------- contour integration
def _int_log_quad(u0, u1, h2):
    """int_{u0}^{u1} 0.5 ln(u^2 + h2) du, exact, including h2 = 0."""
    def F(u):
        r2 = u * u + h2
        val = 0.5 * u * math.log(r2) - u if r2 > 0 else 0.0
        if h2 > 0:
            h = math.sqrt(h2)
            val += h * math.atan(u / h)
        return val
    return F(u1) - F(u0)


def _edge_pair_integral(p, a, q, b):
    """I = int_0^1 int_0^1 ln|p + s a - q - t b| ds dt."""
    bb = b @ b
    lb = math.sqrt(bb)

    def inner(s):
        c = p + s * a - q                      # r(t) = c - t b
        t0 = (c @ b) / bb                      # foot of perpendicular
        perp = c - t0 * b                      # direct form: no cancellation when h -> 0
        h2 = (perp @ perp) / bb                # squared distance / |b|^2
        # ln|r| = ln|b| + 0.5 ln((t - t0)^2 + h2)
        return math.log(lb) + _int_log_quad(-t0, 1.0 - t0, h2)

    # Where the edges' supporting lines come closest the integrand has a kink;
    # tell quad about it (and about the endpoints of any vertex contact).
    pts = []
    n = np.cross(a, b)
    if n @ n > 1e-24 * (a @ a) * bb:
        w = q - p
        s_star = np.cross(w, b) @ n / (n @ n)
        if 0.0 < s_star < 1.0:
            pts.append(s_star)
    else:                                       # parallel: projections of b's ends
        for e in (q, q + b):
            s_e = (e - p) @ a / (a @ a)
            if 0.0 < s_e < 1.0:
                pts.append(s_e)
    val, _ = quad(inner, 0.0, 1.0, points=pts or None, limit=200,
                  epsabs=1e-13, epsrel=1e-12)
    return val


def view_factor_contour(P1, P2):
    """F12 from polygon P1 to polygon P2 (vertex arrays, CCW about active normals)."""
    P1 = np.asarray(P1, float)
    P2 = np.asarray(P2, float)
    _, A1 = polygon_normal_area(P1)
    total = 0.0
    for i in range(len(P1)):
        p, a = P1[i], P1[(i + 1) % len(P1)] - P1[i]
        for j in range(len(P2)):
            q, b = P2[j], P2[(j + 1) % len(P2)] - P2[j]
            ab = a @ b
            if abs(ab) < 1e-15 * math.sqrt((a @ a) * (b @ b)):
                continue                        # perpendicular edges contribute nothing
            total += ab * _edge_pair_integral(p, a, q, b)
    return total / (2 * math.pi * A1)


# ---------------------------------------------------------------- Monte Carlo
def _sample_polygon(P, n, rng):
    """Uniform points on a convex planar polygon by fan triangulation."""
    tri_a = []
    for k in range(1, len(P) - 1):
        tri_a.append(0.5 * np.linalg.norm(np.cross(P[k] - P[0], P[k + 1] - P[0])))
    tri_a = np.array(tri_a)
    k = rng.choice(len(tri_a), size=n, p=tri_a / tri_a.sum()) + 1
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    A, B, C = P[0], P[k], P[k + 1]
    return (1 - r1)[:, None] * A + (r1 * (1 - r2))[:, None] * B + (r1 * r2)[:, None] * C


def view_factor_mc(P1, P2, n_rays=1_000_000, rng=None, batch=250_000):
    """Monte Carlo F12 and its 1-sigma error. P2 must be convex."""
    rng = np.random.default_rng() if rng is None else rng
    P1 = np.asarray(P1, float)
    P2 = np.asarray(P2, float)
    n1, _ = polygon_normal_area(P1)
    n2, _ = polygon_normal_area(P2)
    # Orthonormal frame on surface 1
    t1 = P1[1] - P1[0]
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n1, t1)
    d2 = n2 @ P2[0]
    edges = np.roll(P2, -1, axis=0) - P2
    hits = 0
    done = 0
    while done < n_rays:
        m = min(batch, n_rays - done)
        x = _sample_polygon(P1, m, rng)
        # Cosine-weighted hemisphere (Malley's method)
        r = np.sqrt(rng.random(m))
        ph = 2 * np.pi * rng.random(m)
        dz = np.sqrt(1 - r * r)
        d = (r * np.cos(ph))[:, None] * t1 + (r * np.sin(ph))[:, None] * t2 + dz[:, None] * n1
        den = d @ n2
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (d2 - x @ n2) / den
        ok = (tt > 1e-12) & np.isfinite(tt)
        y = x + tt[:, None] * d
        # Inside test: point left of every edge about n2
        inside = ok.copy()
        for k in range(len(P2)):
            side = np.cross(edges[k], y - P2[k]) @ n2
            inside &= side >= 0
        hits += int(inside.sum())
        done += m
    F = hits / n_rays
    return F, math.sqrt(max(F * (1 - F), 1e-300) / n_rays)


# ------------------------------------------------------------- closed forms
def vf_parallel_rectangles(a, b, c):
    """Directly opposed parallel a x b rectangles a distance c apart."""
    X, Y = a / c, b / c
    x1, y1 = math.sqrt(1 + X * X), math.sqrt(1 + Y * Y)
    return 2 / (math.pi * X * Y) * (
        0.5 * math.log((1 + X * X) * (1 + Y * Y) / (1 + X * X + Y * Y))
        + X * y1 * math.atan(X / y1) + Y * x1 * math.atan(Y / x1)
        - X * math.atan(X) - Y * math.atan(Y))


def vf_perpendicular_rectangles(l, w, h):
    """From the w x l rectangle to the h x l rectangle sharing the edge l, at 90 deg."""
    H, W = h / l, w / l
    s = H * H + W * W
    ln_term = math.log((1 + W * W) * (1 + H * H) / (1 + s)) \
        + W * W * math.log(W * W * (1 + s) / ((1 + W * W) * s)) \
        + H * H * math.log(H * H * (1 + s) / ((1 + H * H) * s))
    return (W * math.atan(1 / W) + H * math.atan(1 / H)
            - math.sqrt(s) * math.atan(1 / math.sqrt(s)) + 0.25 * ln_term) / (math.pi * W)


def vf_coaxial_disks(r1, r2, h):
    """From disk r1 to a parallel coaxial disk r2 a distance h away."""
    R1, R2 = r1 / h, r2 / h
    X = 1 + (1 + R2 * R2) / (R1 * R1)
    return 0.5 * (X - math.sqrt(X * X - 4 * (R2 / R1) ** 2))


def vf_hinged_strips_2d(w1, w2, angle):
    """Infinitely long strips sharing an edge, included angle `angle` (crossed strings)."""
    d = math.sqrt(w1 * w1 + w2 * w2 - 2 * w1 * w2 * math.cos(angle))
    return (w1 + w2 - d) / (2 * w1)
