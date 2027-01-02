# Astron Built this AP
# Project 143 | Navigation | Star tracker centroiding: pixel-phase bias, noise and optimal defocus
# Author: Aditya (aditya-astron)
# Date: 2027-01-02 IST
#
# Models a star image as a Gaussian PSF of width s (pixels) integrated over
# square pixels, with Poisson signal, a known background B (e-/px) and
# Gaussian read noise sr (e-). Coordinates are in pixels; pixel k spans
# [k - 0.5, k + 0.5].

import math
import numpy as np
from scipy.special import erf

SQRT2 = math.sqrt(2.0)


def pixel_fractions(x0, s, k):
    """Fraction of a unit 1-D Gaussian (centre x0, sigma s) landing in pixels k."""
    k = np.asarray(k, dtype=float)
    hi = (k + 0.5 - x0) / (SQRT2 * s)
    lo = (k - 0.5 - x0) / (SQRT2 * s)
    return 0.5 * (erf(hi) - erf(lo))


def pixel_fractions_dx(x0, s, k):
    """d/dx0 of pixel_fractions."""
    k = np.asarray(k, dtype=float)
    a = (k + 0.5 - x0) / s
    b = (k - 0.5 - x0) / s
    c = 1.0 / (math.sqrt(2.0 * math.pi) * s)
    return -c * (np.exp(-0.5 * a * a) - np.exp(-0.5 * b * b))


def window_pixels(w):
    """Pixel indices of an odd-width window centred on pixel 0."""
    if w % 2 != 1:
        raise ValueError("window width must be odd")
    h = w // 2
    return np.arange(-h, h + 1)


def com_bias(x0, s, w=None, mmax=20):
    """Systematic error of the centre-of-mass centroid, xc - x0.

    With w=None the window is infinite and Poisson summation gives the exact
    series b = sum_m (-1)^m / (pi m) exp(-2 pi^2 s^2 m^2) sin(2 pi m x0):
    the pixel sinc vanishes at every non-zero integer frequency, so the
    summed flux carries no ripple and only the first moment does.
    With a finite odd window centred on pixel 0 the sums are done directly;
    the separable PSF makes the y-truncation cancel from the ratio.
    """
    x0 = np.asarray(x0, dtype=float)
    if w is None:
        m = np.arange(1, mmax + 1)[:, None]
        terms = (-1.0) ** m / (math.pi * m) * np.exp(-2.0 * math.pi ** 2 * s * s * m * m) \
            * np.sin(2.0 * math.pi * m * x0.ravel()[None, :])
        return terms.sum(axis=0).reshape(x0.shape)
    k = window_pixels(w)
    F = pixel_fractions(x0[..., None], s, k)
    return (F * k).sum(axis=-1) / F.sum(axis=-1) - x0


def com_bias_bruteforce(x0, s, half=60):
    """Infinite-window bias by direct summation over 2*half+1 pixels (for tests)."""
    return com_bias(x0, s, w=2 * half + 1)


def expected_image(x0, y0, s, N, B, k):
    """Mean counts on the w x w grid k x k (rows y, columns x)."""
    fx = pixel_fractions(x0, s, k)
    fy = pixel_fractions(y0, s, k)
    return N * np.outer(fy, fx) + B


def com_noise_var(x0, y0, s, N, B, sr, w):
    """Linearised variance of the x centroid from a w x w window.

    xc = Sx/S with S = sum d, Sx = sum k d, d = n - B (background known).
    d xc = sum (k - xc) dn / S, so var = sum (k - xc)^2 (mu + sr^2) / S^2.
    The PSF is separable, so summing over rows first gives
    var = [N Sy sum_j (k_j - xc)^2 fx_j + w (B + sr^2) sum_j (k_j - xc)^2] / (N Sx Sy)^2.
    x0 and y0 may be arrays (broadcast together).
    """
    k = window_pixels(w)
    x0, y0 = np.broadcast_arrays(np.asarray(x0, float), np.asarray(y0, float))
    fx = pixel_fractions(x0[..., None], s, k)
    Sx = fx.sum(axis=-1)
    Sy = pixel_fractions(y0[..., None], s, k).sum(axis=-1)
    xc = (fx * k).sum(axis=-1) / Sx
    d2 = (k - xc[..., None]) ** 2
    num = N * Sy * (d2 * fx).sum(axis=-1) + w * (B + sr * sr) * d2.sum(axis=-1)
    return num / (N * Sx * Sy) ** 2


def crlb_xy(x0, y0, s, N, B, sr, w=15):
    """Cramer-Rao bound on (x0, y0) with N, s, B known.

    Uses the shifted-Poisson model n + sr^2 ~ Poisson(mu + sr^2), the standard
    CCD approximation, so the Fisher matrix is sum g g^T / (mu + sr^2).
    Returns the 2x2 covariance bound.
    """
    k = window_pixels(w)
    fx, fy = pixel_fractions(x0, s, k), pixel_fractions(y0, s, k)
    dfx, dfy = pixel_fractions_dx(x0, s, k), pixel_fractions_dx(y0, s, k)
    var = N * np.outer(fy, fx) + B + sr * sr
    gx = N * np.outer(fy, dfx)
    gy = N * np.outer(dfy, fx)
    I = np.array([[(gx * gx / var).sum(), (gx * gy / var).sum()],
                  [(gx * gy / var).sum(), (gy * gy / var).sum()]])
    return np.linalg.inv(I)


def simulate(x0, y0, s, N, B, sr, w, ntrial, rng):
    """ntrial noisy w x w frames, background not yet subtracted."""
    k = window_pixels(w)
    mu = expected_image(x0, y0, s, N, B, k)
    return rng.poisson(mu, size=(ntrial,) + mu.shape) + rng.normal(0.0, sr, (ntrial,) + mu.shape)


def com_estimate(frames, B, w_com):
    """Centre-of-mass (x, y) of background-subtracted frames, inner w_com window."""
    w = frames.shape[-1]
    c = w // 2
    h = w_com // 2
    d = frames[..., c - h:c + h + 1, c - h:c + h + 1] - B
    k = window_pixels(w_com)
    S = d.sum(axis=(-1, -2))
    return (d * k[None, :]).sum(axis=(-1, -2)) / S, (d * k[:, None]).sum(axis=(-1, -2)) / S


def gauss_fit(frames, s, B, sr, iters=8):
    """Maximum-likelihood fit of (x0, y0, N) by Fisher scoring, vectorised.

    Shifted-Poisson likelihood; score = J^T (n - mu)/(mu + sr^2) and the
    Fisher matrix J^T J/(mu + sr^2). Started from the 3x3 centre of mass,
    which is within 0.3 px for any s used here, so a few steps converge.
    """
    w = frames.shape[-1]
    k = window_pixels(w)
    x, y = com_estimate(frames, B, 3)
    Nh = np.clip((frames - B).sum(axis=(-1, -2)), 1.0, None)
    for _ in range(iters):
        fx = pixel_fractions(x[:, None], s, k)           # (T, w)
        fy = pixel_fractions(y[:, None], s, k)
        dfx = pixel_fractions_dx(x[:, None], s, k)
        dfy = pixel_fractions_dx(y[:, None], s, k)
        shape = fy[:, :, None] * fx[:, None, :]          # (T, w, w)
        mu = Nh[:, None, None] * shape + B
        v = mu + sr * sr
        J = np.stack([Nh[:, None, None] * fy[:, :, None] * dfx[:, None, :],
                      Nh[:, None, None] * dfy[:, :, None] * fx[:, None, :],
                      shape], axis=-1).reshape(len(x), -1, 3)
        r = ((frames - mu) / v).reshape(len(x), -1)
        vv = v.reshape(len(x), -1)
        g = np.einsum('tpi,tp->ti', J, r)
        H = np.einsum('tpi,tpj,tp->tij', J, J, 1.0 / vv)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        step[:, :2] = np.clip(step[:, :2], -0.5, 0.5)
        x, y, Nh = x + step[:, 0], y + step[:, 1], np.clip(Nh + step[:, 2], 1.0, None)
    return x, y, Nh


def correct_scurve(xc, s_assumed, w, iters=30):
    """Invert xc = x0 + b_w(x0) by fixed-point iteration with an assumed PSF width.

    |db/dx0| < 1 for the windows and widths of interest, so the map
    x <- xc - b_w(x) is a contraction.
    """
    x = np.array(xc, dtype=float)
    for _ in range(iters):
        x = xc - com_bias(x, s_assumed, w)
    return x


def uniform_phase_grid(n=201):
    """Sub-pixel phases uniformly covering [-0.5, 0.5] (midpoints)."""
    return (np.arange(n) + 0.5) / n - 0.5
