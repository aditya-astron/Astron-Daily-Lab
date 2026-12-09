# Astron Built this AP
# Project 090 | Navigation | Strapdown coning compensation: algorithm design, drift error and update-rate sizing
# Author: Aditya (aditya-astron)
# Date: 2026-12-09 IST
"""Coning compensation for a strapdown attitude update.

The attitude update over one interval T = N h is a rotation vector

    phi = sum(dth_i) + sum_l K_l * (cross products of increments l apart)

built from N integrated gyro increments dth_i (plus, optionally, P increments
kept from earlier intervals). Under classical coning the x-component of every
cross product depends only on the lag l, so an algorithm is fully described,
for coning purposes, by its lag weights K_l. The K_l are chosen so the
algorithm's coning correction matches the true one in as many powers of
lambda = Omega h as possible (Miller 1983, Ignagni 1990).

Classical coning (body -> nav quaternion, cone half-angle alpha, rate Omega):

    q(t)   = [cos(a/2), 0, sin(a/2) cos(Wt), sin(a/2) sin(Wt)]
    w_b(t) = [-W(1 - cos a), -W sin a sin(Wt), W sin a cos(Wt)]

The body x axis drifts at the true rate -W(1 - cos a); an algorithm error
shows up as an extra x drift on top of it.
"""
from fractions import Fraction
from math import factorial

import mpmath as mp
import numpy as np


# ---------------------------------------------------------------------------
# Exact series design of the lag weights
# ---------------------------------------------------------------------------

def _sin_series(k, order):
    """Taylor coefficients of sin(k x) up to x^order, as exact Fractions."""
    c = [Fraction(0)] * (order + 1)
    for n in range(1, order + 1, 2):
        c[n] = Fraction((-1) ** ((n - 1) // 2) * k ** n, factorial(n))
    return c


def _one_minus_cos_series(order):
    c = [Fraction(0)] * (order + 1)
    for n in range(2, order + 1, 2):
        c[n] = Fraction((-1) ** (n // 2 + 1), factorial(n))
    return c


def _mul(a, b, order):
    out = [Fraction(0)] * (order + 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b[: order + 1 - i]):
                out[i + j] += ai * bj
    return out


def cross_series(lag, order):
    """x-component of dth_i x dth_{i+lag} divided by sin^2(alpha):
    2 (1 - cos x) sin(lag x), x = Omega h."""
    return [2 * v for v in _mul(_one_minus_cos_series(order), _sin_series(lag, order), order)]


def truth_series(n, order):
    """True coning correction over T = n h, divided by sin^2(alpha):
    (n x - sin(n x)) / 2. Exact to O(alpha^2)."""
    t = [-v / 2 for v in _sin_series(n, order)]
    t[1] += Fraction(n, 2)
    return t


def _solve_exact(A, b):
    """Gaussian elimination over the rationals."""
    n = len(b)
    M = [row[:] + [bi] for row, bi in zip(A, b)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col] / M[col][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


def design_lag_weights(n_new, n_prev=0):
    """Lag weights for an algorithm with n_new increments per update and
    n_prev increments remembered from earlier updates.

    Returns (K, c, p): K[l-1] is the weight on lag l (l = 1 .. L,
    L = n_new + n_prev - 1), and the per-update x error is
        c sin^2(alpha) lambda^p + O(lambda^(p+2)),  p = 2L + 3.
    """
    L = n_new + n_prev - 1
    if L < 1:
        raise ValueError("need at least two increments in the window")
    order = 2 * L + 3
    cols = [cross_series(l, order) for l in range(1, L + 1)]
    t = truth_series(n_new, order)
    powers = [2 * m + 1 for m in range(1, L + 1)]          # lambda^3 .. lambda^(2L+1)
    A = [[cols[l][p] for l in range(L)] for p in powers]
    K = _solve_exact(A, [t[p] for p in powers])
    c = sum(K[l] * cols[l][order] for l in range(L)) - t[order]
    return K, c, order


def leading_error(K, n_new, max_order=25):
    """First non-zero term c lambda^p of the per-update x error (over
    sin^2 alpha) for arbitrary lag weights K."""
    cols = [cross_series(l, max_order) for l in range(1, len(K) + 1)]
    t = truth_series(n_new, max_order)
    for p in range(3, max_order + 1, 2):
        c = sum(Fraction(k) * col[p] for k, col in zip(K, cols)) - t[p]
        if c != 0:
            return c, p
    raise ValueError("no non-zero term below max_order")


def drift_coefficient(n_new, n_prev=0):
    """Leading drift error  eps = D * alpha^2 * Omega * (Omega h)^(p-1),
    i.e. per-update error / T with T = n_new h."""
    K, c, p = design_lag_weights(n_new, n_prev)
    return c / n_new, p - 1


# Published pair forms. Each entry maps (i, j) -> weight on dth_i x dth_j,
# indices 1..N inside the current interval, 0, -1, ... for earlier ones.
MILLER = {
    2: {(1, 2): Fraction(2, 3)},
    3: {(1, 3): Fraction(33, 80), (1, 2): Fraction(57, 80), (2, 3): Fraction(57, 80)},
    4: {(1, 2): Fraction(736, 945), (3, 4): Fraction(736, 945),
        (1, 3): Fraction(334, 945), (2, 4): Fraction(334, 945),
        (1, 4): Fraction(526, 945), (2, 3): Fraction(654, 945)},
}
IGNAGNI_1PLUS1 = {(0, 1): Fraction(1, 12)}


def lag_sums(pairs):
    out = {}
    for (i, j), w in pairs.items():
        out[j - i] = out.get(j - i, 0) + w
    return [out.get(l, Fraction(0)) for l in range(1, max(out) + 1)]


def lag_pairs(K, n_new):
    """Simplest realisation of lag weights: every lag pairs with the newest
    increment, dth_{N-l} x dth_N."""
    return {(n_new - l, n_new): Fraction(k) for l, k in enumerate(K, start=1)}


# ---------------------------------------------------------------------------
# Exact finite-lambda drift error (O(alpha^2), any lambda)
# ---------------------------------------------------------------------------

def trapezoid_gain(lam):
    """Ratio of a trapezoid-integrated increment of the rotating rate
    component to the exact increment: (lambda/2) / tan(lambda/2)."""
    lam = np.asarray(lam, dtype=float)
    half = 0.5 * lam
    return np.where(half == 0, 1.0, half / np.tan(np.where(half == 0, 1.0, half)))


def drift_error(pairs, n_new, A, Omega, h, gyro="integrating"):
    """Algorithm drift error (rad/s) for coning with transverse rate
    amplitude A = Omega sin(alpha), to O(alpha^2), exact in lambda = Omega h.

    gyro = 'integrating' : exact increments (rate-integrating gyro / ADC)
    gyro = 'trapezoid'   : increments from rate samples, h (w_k + w_k+1)/2,
                           leading term -alpha^2 W lambda^2 / 12
    """
    lam = np.asarray(Omega * h, dtype=float)
    corr = sum(float(w) * 2 * (1 - np.cos(lam)) * np.sin((j - i) * lam)
               for (i, j), w in pairs.items())
    truth = 0.5 * (n_new * lam - np.sin(n_new * lam))
    s2 = (A / Omega) ** 2                       # sin^2(alpha)
    if gyro == "integrating":
        return s2 * (corr - truth) / (n_new * h)
    if gyro != "trapezoid":
        raise ValueError(gyro)
    # Trapezoid increments are the exact increments of a smaller cone,
    # sin(a') = rho sin(a), with the x increments of the real one. The
    # algorithm tracks the a' cone with error rho^2 x (integrating error),
    # plus the x rate it was never told about: -W (cos a' - cos a)
    # ~ -W sin^2(a) (1 - rho^2) / 2, which no coning term can remove.
    rho2 = trapezoid_gain(lam) ** 2
    return s2 * (rho2 * (corr - truth) / (n_new * h) - 0.5 * Omega * (1 - rho2))


def true_coning_drift(A, Omega):
    """True x drift magnitude W (1 - cos a), a = asin(A / W)."""
    alpha = np.arcsin(A / Omega)
    return Omega * (1 - np.cos(alpha))


# ---------------------------------------------------------------------------
# High-precision chained simulation (independent check of everything above)
# ---------------------------------------------------------------------------

def _qmul(p, q):
    a1, b1, c1, d1 = p
    a2, b2, c2, d2 = q
    return (a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
            a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
            a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2)


def _qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def _rv_to_q(v):
    th = mp.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if th == 0:
        return (mp.mpf(1), mp.mpf(0), mp.mpf(0), mp.mpf(0))
    s = mp.sin(th / 2) / th
    return (mp.cos(th / 2), v[0] * s, v[1] * s, v[2] * s)


def _q_to_rv(q):
    w, x, y, z = q
    if w < 0:
        w, x, y, z = -w, -x, -y, -z
    n = mp.sqrt(x * x + y * y + z * z)
    if n == 0:
        return (mp.mpf(0),) * 3
    k = 2 * mp.atan2(n, w) / n
    return (x * k, y * k, z * k)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def coning_quat(t, alpha, Omega):
    s, c = mp.sin(alpha / 2), mp.cos(alpha / 2)
    return (c, mp.mpf(0), s * mp.cos(Omega * t), s * mp.sin(Omega * t))


def coning_rate(t, alpha, Omega):
    return (-Omega * (1 - mp.cos(alpha)),
            -Omega * mp.sin(alpha) * mp.sin(Omega * t),
            Omega * mp.sin(alpha) * mp.cos(Omega * t))


def increment(t0, t1, alpha, Omega, gyro="integrating"):
    if gyro == "integrating":
        sa = mp.sin(alpha)
        return (-Omega * (1 - mp.cos(alpha)) * (t1 - t0),
                sa * (mp.cos(Omega * t1) - mp.cos(Omega * t0)),
                sa * (mp.sin(Omega * t1) - mp.sin(Omega * t0)))
    w0, w1 = coning_rate(t0, alpha, Omega), coning_rate(t1, alpha, Omega)
    return tuple((t1 - t0) * (a + b) / 2 for a, b in zip(w0, w1))


def simulate(pairs, n_new, alpha, Omega, updates_per_period, n_periods,
             gyro="integrating", dps=40):
    """Chain q <- q (x) exp(phi) through n_periods cone periods, with an
    integer number of updates per period (h = 2 pi / (Omega n_new upp)).

    Returns (drift, h): the body-x attitude error slope (rad/s) against the
    analytic truth, fitted only at whole cone periods so the periodic part of
    the error drops out exactly. Runs in mpmath so tiny errors are not lost
    in roundoff."""
    with mp.workdps(dps):
        alpha, Omega = mp.mpf(alpha), mp.mpf(Omega)
        h = 2 * mp.pi / (Omega * n_new * updates_per_period)
        n_prev = max(0, 1 - min((i for i, _ in pairs), default=1))
        weights = [((i, j), mp.mpf(w.numerator) / w.denominator)
                   for (i, j), w in pairs.items()]
        # increments 1 - n_prev .. 0 belong to the previous update
        hist = {k: increment((k - 1) * h, k * h, alpha, Omega, gyro)
                for k in range(1 - n_prev, 1)}
        q = coning_quat(0, alpha, Omega)
        ts, errs = [0.0], [0.0]
        for u in range(n_periods * updates_per_period):
            t0 = u * n_new * h
            d = dict(hist)
            for k in range(1, n_new + 1):
                d[k] = increment(t0 + (k - 1) * h, t0 + k * h, alpha, Omega, gyro)
            phi = [sum(d[k][a] for k in range(1, n_new + 1)) for a in range(3)]
            for (i, j), w in weights:
                phi = [p + w * c for p, c in zip(phi, _cross(d[i], d[j]))]
            q = _qmul(q, _rv_to_q(phi))
            hist = {k - n_new: d[k] for k in range(n_new + 1 - n_prev, n_new + 1)}
            if (u + 1) % updates_per_period == 0:
                t1 = t0 + n_new * h
                err = _q_to_rv(_qmul(_qconj(coning_quat(t1, alpha, Omega)), q))
                ts.append(float(t1))
                errs.append(float(err[0]))
    return np.polyfit(np.array(ts), np.array(errs), 1)[0], float(h)
