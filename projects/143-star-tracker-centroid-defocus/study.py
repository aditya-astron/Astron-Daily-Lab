# Astron Built this AP
# Project 143 | Navigation | Star tracker centroiding: pixel-phase bias, noise and optimal defocus
# Author: Aditya (aditya-astron)
# Date: 2027-01-02 IST
#
# Run: python3 study.py   (a few seconds)
#
# How much should a star tracker defocus its optics, and how big a centroid
# window should it use? Too sharp a PSF and the centre of mass locks to pixel
# centres (S-curve bias); too wide and background and read noise from the
# extra pixels, plus truncation by the window, take over.

import math
import numpy as np
from scipy.optimize import minimize_scalar
from centroid import (com_bias, com_noise_var, crlb_xy, simulate, com_estimate,
                      gauss_fit, correct_scurve, uniform_phase_grid, window_pixels,
                      expected_image)

# Reference tracker: 1024 px across a 20 deg field.
PLATE = 20.0 * 3600.0 / 1024.0          # arcsec per pixel (70.31)
B, SR = 30.0, 15.0                      # background e-/px per frame, read noise e-
STARS = {"bright (N = 30000 e-)": 3.0e4, "dim (N = 3000 e-)": 3.0e3}

PB = uniform_phase_grid(401)            # phases for bias averages
PN = uniform_phase_grid(25)             # phases for noise averages (x and y)
XN, YN = np.meshgrid(PN, PN)


def bias_rms(s, w):
    b = com_bias(PB, s, w)
    return math.sqrt(np.mean(b * b))


def noise_rms(s, N, w):
    return math.sqrt(np.mean(com_noise_var(XN, YN, s, N, B, SR, w)))


def total_rms(s, N, w):
    """Per-axis RMS error averaged over uniform sub-pixel phase in x and y."""
    return math.hypot(bias_rms(s, w), noise_rms(s, N, w))


def crlb_rms(s, N, w=11):
    v = [crlb_xy(x, y, s, N, B, SR, w)[0, 0] for x in PN[::2] for y in PN[::2]]
    return math.sqrt(np.mean(v))


def corrected_rms(s, N, w, s_assumed):
    """COM with an S-curve correction built for s_assumed, true width s.

    Residual bias: x0 -> correct(xc(x0)) - x0. Noise is scaled by the local
    slope of the correction, d x / d xc = 1/(1 + b'(x)).
    """
    xc = PB + com_bias(PB, s, w)
    xhat = correct_scurve(xc, s_assumed, w)
    res = xhat - PB
    slope = np.gradient(xhat, PB) / np.gradient(xc, PB)
    # noise at phase PB scaled by the slope of the map at that phase
    var = com_noise_var(PB[:, None], PN[None, :], s, N, B, SR, w).mean(axis=1)
    return math.hypot(math.sqrt(np.mean(res * res)), math.sqrt(np.mean(var * slope ** 2)))


def best(fun, lo=0.25, hi=1.5):
    """Grid then bounded refine (the 3x3 curve has two local minima)."""
    grid = np.linspace(lo, hi, 51)
    vals = [fun(s) for s in grid]
    i = int(np.argmin(vals))
    r = minimize_scalar(fun, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, 50)]),
                        method="bounded", options={"xatol": 1e-4})
    return r.x, r.fun


def mpx(v):
    return f"{1e3 * v:7.2f}"


def main():
    rng = np.random.default_rng(143)
    print(f"Plate scale {PLATE:.2f} arcsec/px, background {B:.0f} e-/px, read noise {SR:.0f} e-")
    print("Errors are per axis, RMS over uniform sub-pixel phase, in millipixels (mpx)\n")

    # 1. Pixel-phase bias of the centre of mass.
    print("1. S-curve bias RMS (mpx) of the centre of mass")
    print("   s [px]   3x3      5x5      7x7      inf     first harmonic e^(-2pi^2 s^2)/(pi sqrt2)")
    for s in (0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 1.00):
        h1 = math.exp(-2 * math.pi ** 2 * s * s) / (math.pi * math.sqrt(2))
        print(f"   {s:4.2f}  " + "  ".join(mpx(bias_rms(s, w)) for w in (3, 5, 7, None))
              + f"   {mpx(h1)}")
    s3, b3 = best(lambda s: bias_rms(s, 3), 0.3, 0.6)
    print(f"   3x3 bias is smallest at s = {s3:.3f} px ({mpx(b3).strip()} mpx): truncation and"
          " pixel locking partly cancel there\n")

    # 2. Bias plus noise, optimum defocus per window.
    print("2. Total error: optimum PSF width per window")
    results = {}
    for name, N in STARS.items():
        print(f"   {name}")
        for w in (3, 5, 7):
            s_opt, e = best(lambda s: total_rms(s, N, w))
            results[(N, w)] = (s_opt, e)
            print(f"     {w}x{w}: s* = {s_opt:.3f} px  total {mpx(e)} mpx = {e * PLATE:5.2f} arcsec"
                  f"  (bias {mpx(bias_rms(s_opt, w))}, noise {mpx(noise_rms(s_opt, N, w))})")
        s_c, e_c = best(lambda s: crlb_rms(s, N), 0.2, 1.2)
        results[(N, "crlb")] = (s_c, e_c)
        print(f"     CRLB (11x11, position only): minimum {mpx(e_c)} mpx at s = {s_c:.3f} px")
        for s in (0.5, 0.7):
            print(f"       at s = {s:.1f} px: {mpx(crlb_rms(s, N))} mpx")
    print()

    # 3. Monte Carlo check of the centre-of-mass predictions at the optima.
    print("3. Monte Carlo check (20000 frames, random phases)")
    T = 20000
    for name, N in STARS.items():
        for w in (3, 5):
            s_opt, e = results[(N, w)]
            x0 = rng.uniform(-0.5, 0.5, T)
            y0 = rng.uniform(-0.5, 0.5, T)
            k = window_pixels(7)
            mu = N * np.einsum('ti,tj->tij', _fr(y0, s_opt, k), _fr(x0, s_opt, k)) + B
            frames = rng.poisson(mu) + rng.normal(0.0, SR, mu.shape)
            xc, _ = com_estimate(frames, B, w)
            mc = math.sqrt(np.mean((xc - x0) ** 2))
            print(f"   {name:22s} {w}x{w} at s = {s_opt:.3f}: MC {mpx(mc)} vs predicted {mpx(e)} mpx")
    print()

    # 4. Gaussian fit: reaches the bound, but only with the right PSF width.
    print("4. Maximum-likelihood Gaussian fit (9x9, fits x, y, N; width assumed)")
    k9 = window_pixels(9)
    for s_true in (0.35, 0.5, 0.7):
        T = 4000
        x0 = rng.uniform(-0.5, 0.5, T)
        y0 = rng.uniform(-0.5, 0.5, T)
        N = STARS["bright (N = 30000 e-)"]
        mu = N * np.einsum('ti,tj->tij', _fr(y0, s_true, k9), _fr(x0, s_true, k9)) + B
        frames = rng.poisson(mu) + rng.normal(0.0, SR, mu.shape)
        line = f"   s = {s_true:.2f}, bright: CRLB {mpx(crlb_rms(s_true, N, 9))}"
        x, _, _ = gauss_fit(frames, s_true, B, SR)
        line += f"  fit MC {mpx(math.sqrt(np.mean((x - x0) ** 2)))}"
        # Width error: noiseless bias over phase.
        clean = np.array([expected_image(p, 0.0, s_true, N, B, k9) for p in PB[::4]])
        for f in (0.9, 1.1):
            xb, _, _ = gauss_fit(clean, s_true * f, B, SR)
            line += f"  | width {f:.1f}x bias {mpx(math.sqrt(np.mean((xb - PB[::4]) ** 2)))}"
        print(line + " mpx")
    print()

    # 5. S-curve correction of a 3x3 centre of mass for the dim star.
    N = STARS["dim (N = 3000 e-)"]
    print("5. 3x3 centre of mass with S-curve correction, dim star")
    print("   s [px]  raw     corrected (width known / 10% low / 10% high / 20% high)")
    for s in (0.35, 0.40, 0.50, 0.60, 0.70):
        row = [total_rms(s, N, 3)] + [corrected_rms(s, N, 3, s * f) for f in (1.0, 0.9, 1.1, 1.2)]
        print(f"   {s:4.2f}  " + "  ".join(mpx(v) for v in row))
    s_k, e_k = best(lambda s: corrected_rms(s, N, 3, s), 0.3, 0.9)
    s_u, e_u = best(lambda s: max(corrected_rms(s, N, 3, s * f) for f in (0.9, 1.1)), 0.3, 0.9)
    print(f"   width known:        best s = {s_k:.3f} px, {mpx(e_k)} mpx")
    # Monte Carlo of the corrected estimator at one off-nominal point.
    s, f, T = 0.5, 1.1, 20000
    x0 = rng.uniform(-0.5, 0.5, T)
    y0 = rng.uniform(-0.5, 0.5, T)
    k = window_pixels(3)
    mu = N * np.einsum('ti,tj->tij', _fr(y0, s, k), _fr(x0, s, k)) + B
    frames = rng.poisson(mu) + rng.normal(0.0, SR, mu.shape)
    xc, _ = com_estimate(frames, B, 3)
    xh = correct_scurve(xc, s * f, 3)
    print(f"   MC check s = 0.50, width 10% high: {mpx(math.sqrt(np.mean((xh - x0) ** 2)))}"
          f" vs predicted {mpx(corrected_rms(s, N, 3, s * f))} mpx")
    print(f"   width within 10 %:  best s = {s_u:.3f} px, {mpx(e_u)} mpx worst case"
          f" (raw 3x3 optimum {mpx(results[(N, 3)][1])})")


def _fr(x, s, k):
    from centroid import pixel_fractions
    return pixel_fractions(x[:, None], s, k)


if __name__ == "__main__":
    main()
