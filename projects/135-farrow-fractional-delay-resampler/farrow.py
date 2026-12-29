# Astron Built this AP
# Project 135 | Signal processing | Farrow fractional-delay resampler: Lagrange vs least-squares design
# Author: Aditya (aditya-astron)
# Date: 2026-12-29 IST
#
# Farrow structure for arbitrary-ratio resampling.
#
# An N-tap interpolator (N even) estimates x(n0 + mu), 0 <= mu < 1, from the
# samples at offsets x_k = k - D, D = N/2 - 1, so the point sits between the
# two centre taps:
#
#     y(n0 + mu) = sum_k h_k(mu) x[n0 + x_k],    h_k(mu) = sum_m C[m, k] mu^m
#
# The Farrow form evaluates M + 1 fixed FIR branches v_m = sum_k C[m,k] x[.]
# and combines them by Horner in mu, so mu can change every output sample
# without recomputing taps. Cost per output: N (M + 1) + M multiplies.
#
# For x[n] = exp(j w n) the normalised response is
#
#     H(w, mu) = sum_k h_k(mu) exp(j w x_k),   ideal exp(j w mu)
#
# and E = H - exp(j w mu). For a flat spectrum on |w| < wp and mu uniform on
# [0, 1) the output error-to-signal ratio is
#
#     J = (1/wp) int_0^wp int_0^1 |E(w, mu)|^2 dmu dw
#
# (real coefficients make |E(-w)| = |E(w)|). J is a quadratic in C, so the
# least-squares Farrow design minimises exactly the quantity the resampler
# will deliver on average.

import math

import numpy as np


def tap_offsets(n_taps):
    if n_taps < 2 or n_taps % 2:
        raise ValueError("n_taps must be even and >= 2")
    return np.arange(n_taps) - (n_taps // 2 - 1)


def lagrange_farrow(n_taps):
    """Farrow matrix C[m, k] of the order N-1 Lagrange interpolator."""
    x = tap_offsets(n_taps).astype(float)
    C = np.zeros((n_taps, n_taps))
    for k in range(n_taps):
        others = np.delete(x, k)
        num = np.poly(others)[::-1]              # coefficients, ascending powers
        C[:, k] = num / np.prod(x[k] - others)
    return C


def lagrange_taps_direct(n_taps, mu):
    """Lagrange basis evaluated directly as products (reference)."""
    x = tap_offsets(n_taps).astype(float)
    h = np.ones(n_taps)
    for k in range(n_taps):
        for j in range(n_taps):
            if j != k:
                h[k] *= (mu - x[j]) / (x[k] - x[j])
    return h


def taps(C, mu):
    """h_k(mu) for scalar or array mu; returns shape (..., N)."""
    mu = np.asarray(mu, dtype=float)
    powers = mu[..., None] ** np.arange(C.shape[0])
    return powers @ C


def response(C, w, mu):
    """H(w, mu) on the outer grid w x mu."""
    x = tap_offsets(C.shape[1])
    h = taps(C, mu)                               # (Nmu, N)
    phase = np.exp(1j * np.outer(w, x))           # (Nw, N)
    return phase @ h.T                            # (Nw, Nmu)


def _gl(n, a, b):
    t, wt = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * t + 0.5 * (b + a), 0.5 * (b - a) * wt


def error_vs_mu(C, wp, mu, n_w=96):
    """Band-average error power at each fixed mu (flat spectrum on |w|<wp)."""
    w, ww = _gl(n_w, 0.0, wp)
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    E = response(C, w, mu) - np.exp(1j * np.outer(w, mu))
    return (ww @ np.abs(E) ** 2) / wp


def error_power(C, wp, n_w=96, n_mu=48):
    """J: error power averaged over the band and over uniform mu."""
    mu, wm = _gl(n_mu, 0.0, 1.0)
    return float(error_vs_mu(C, wp, mu, n_w) @ wm)


def worst_mu_error(C, wp, n_mu=401):
    mu = np.linspace(0.0, 1.0, n_mu)
    e = error_vs_mu(C, wp, mu)
    i = int(np.argmax(e))
    return float(e[i]), float(mu[i])


def ls_farrow(n_taps, order, wp, n_w=64, n_mu=32):
    """Least-squares Farrow design minimising J for given N, M and band edge.

    Unknowns are the N (M+1) real coefficients; each quadrature node (w, mu)
    contributes the real and imaginary parts of sqrt(weight) E(w, mu).
    The polynomial is built in (2 mu - 1) for conditioning and converted back.
    """
    x = tap_offsets(n_taps)
    w, ww = _gl(n_w, 0.0, wp)
    mu, wm = _gl(n_mu, 0.0, 1.0)
    s = 2.0 * mu - 1.0
    W = np.sqrt(np.outer(ww, wm) / wp).ravel()                  # (Nw*Nmu,)
    ph = np.exp(1j * np.outer(w, x))                            # (Nw, N)
    sp = s[:, None] ** np.arange(order + 1)                     # (Nmu, M+1)
    A = (ph[:, None, None, :] * sp[None, :, :, None]).reshape(n_w * n_mu, -1)
    b = np.exp(1j * np.outer(w, mu)).ravel()
    A = A * W[:, None]
    b = b * W
    Ar = np.vstack([A.real, A.imag])
    br = np.concatenate([b.real, b.imag])
    coef, *_ = np.linalg.lstsq(Ar, br, rcond=None)
    Cs = coef.reshape(order + 1, n_taps)                        # in powers of s
    # s^m = (2 mu - 1)^m = sum_i binom(m, i) 2^i mu^i (-1)^(m-i)
    T = np.zeros((order + 1, order + 1))
    for m in range(order + 1):
        for i in range(m + 1):
            T[i, m] = math.comb(m, i) * 2.0 ** i * (-1.0) ** (m - i)
    return T @ Cs


def mu_order_bound(order, wp, mu, n_w=96, n_mu=48):
    """Error of the polynomial-order limit, as a function of mu.

    With unlimited taps the best a degree-M polynomial in mu can do is the
    per-frequency LS fit of exp(j w mu) on [0, 1]. Its mu-average is a lower
    bound on J for every N, and the LS Farrow design converges to it pointwise
    as N grows. Like any Legendre truncation it is largest at the interval
    ends, mu = 0 and 1.
    """
    w, ww = _gl(n_w, 0.0, wp)
    m, wm = _gl(n_mu, 0.0, 1.0)
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    V = np.vander(2 * m - 1, order + 1, increasing=True) * np.sqrt(wm)[:, None]
    Vq = np.vander(2 * mu - 1, order + 1, increasing=True)
    out = np.zeros(mu.size)
    for wi, wt in zip(w, ww):
        c, *_ = np.linalg.lstsq(V, np.exp(1j * wi * m) * np.sqrt(wm), rcond=None)
        out += wt * np.abs(Vq @ c - np.exp(1j * wi * mu)) ** 2
    return out / wp


def multiplies(C):
    m1, n = C.shape
    return n * m1 + (m1 - 1)


def resample(x, t, C):
    """Farrow interpolation of a periodic sequence x at real times t.

    Indices wrap modulo len(x), which keeps the test signal exactly periodic.
    """
    L = len(x)
    n0 = np.floor(t).astype(np.int64)
    mu = t - n0
    off = tap_offsets(C.shape[1])
    seg = x[(n0[:, None] + off[None, :]) % L]                   # (Nout, N)
    v = seg @ C.T                                               # branch outputs
    y = v[:, -1]
    for m in range(C.shape[0] - 2, -1, -1):                     # Horner in mu
        y = y * mu + v[:, m]
    return y


class PeriodicBandlimited:
    """Equal-magnitude, random-phase multitone on |w| < wp, period L samples.

    x(t) = sum_k a_k exp(j 2 pi k t / L) is known exactly at any real t, and
    the flat line spectrum makes the expected error power the bin average of
    mean_mu |E(w_k, mu)|^2.
    """

    def __init__(self, L, wp, rng):
        K = int(np.floor(wp * L / (2 * np.pi)))
        if 2 * np.pi * K / L >= wp:
            K -= 1
        self.L = L
        self.k = np.arange(-K, K + 1)
        self.a = np.exp(2j * np.pi * rng.random(self.k.size)) / np.sqrt(self.k.size)
        self.w = 2 * np.pi * self.k / L

    def samples(self):
        n = np.arange(self.L)
        return self(n.astype(float))

    def __call__(self, t, chunk=2048):
        t = np.asarray(t, dtype=float)
        out = np.empty(t.size, dtype=complex)
        for i in range(0, t.size, chunk):
            tt = t[i:i + chunk]
            out[i:i + chunk] = np.exp(1j * np.outer(tt, self.w)) @ self.a
        return out

    def predicted_error(self, C, mu=None):
        """Bin-average error power for uniform mu (mu=None), or averaged over
        the given mu values (the fractional phases a block actually visits)."""
        aw = np.abs(self.w)
        if mu is None:
            m, wm = _gl(48, 0.0, 1.0)
        else:
            m = np.atleast_1d(np.asarray(mu, dtype=float))
            wm = np.full(m.size, 1.0 / m.size)
        E2 = np.abs(response(C, aw, m) - np.exp(1j * np.outer(aw, m))) ** 2
        return float(np.mean(E2 @ wm))


def snr_db(err_power):
    return -10.0 * np.log10(err_power)
