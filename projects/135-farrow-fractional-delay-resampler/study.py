# Astron Built this AP
# Project 135 | Signal processing | Farrow fractional-delay resampler: Lagrange vs least-squares design
# Author: Aditya (aditya-astron)
# Date: 2026-12-29 IST
#
# Design trade and simulation for the resampler in a ground-station
# demodulator: an ADC at a fixed rate feeding a symbol-synchronous chain
# at an arbitrary rate, plus a near-unity Doppler-only correction.

import math

import numpy as np

import farrow as fr

PI = np.pi
TARGET_DB = 60.0


def section(title):
    print()
    print(title)
    print("-" * len(title))


def asymptotic_lagrange(n_taps, wp):
    """Leading-order J for Lagrange: E ~ (j w)^N / N! prod_j (mu - x_j)."""
    x = fr.tap_offsets(n_taps)
    mu, wm = fr._gl(64, 0.0, 1.0)
    P2 = wm @ np.prod(mu[:, None] - x[None, :], axis=1) ** 2
    return wp ** (2 * n_taps) / ((2 * n_taps + 1) * math.factorial(n_taps) ** 2) * P2


def cheapest(wp, criterion, max_taps=40):
    """Lowest-multiply design meeting TARGET_DB for 'avg' or 'worst' mu."""
    def snr(C):
        e = fr.error_power(C, wp) if criterion == "avg" else fr.worst_mu_error(C, wp)[0]
        return fr.snr_db(e)

    lag = None
    for n in range(2, max_taps + 1, 2):
        C = fr.lagrange_farrow(n)
        if snr(C) >= TARGET_DB:
            lag = (n, n - 1, fr.multiplies(C), snr(C))
            break
    best = None
    for n in range(2, max_taps + 1, 2):
        for m in range(1, n):
            cost = n * (m + 1) + m
            if best and cost >= best[2]:
                continue
            C = fr.ls_farrow(n, m, wp)
            s = snr(C)
            if s >= TARGET_DB:
                best = (n, m, cost, s)
    return lag, best


def main():
    rng = np.random.default_rng(135)

    section("1. Lagrange Farrow checks")
    for n in (2, 4, 8):
        C = fr.lagrange_farrow(n)
        mu = rng.random(200)
        dev = max(np.abs(fr.taps(C, m) - fr.lagrange_taps_direct(n, m)).max() for m in mu)
        print(f"N = {n:2d}: Farrow vs product-form taps, max |dh| = {dev:.1e}")
    wp = 0.02 * PI
    for n in (2, 4, 6):
        J = fr.error_power(fr.lagrange_farrow(n), wp)
        print(f"N = {n}: J / asymptotic at wp = 0.02 pi = {J / asymptotic_lagrange(n, wp):.5f}")
    print(f"linear interpolation hand estimate wp^4/600 at wp = 0.1 pi: "
          f"{fr.snr_db((0.1 * PI) ** 4 / 600):.2f} dB, "
          f"numeric {fr.snr_db(fr.error_power(fr.lagrange_farrow(2), 0.1 * PI)):.2f} dB")

    section("2. Interpolation SNR at wp = 0.5 pi (2x oversampled band)")
    wp = 0.5 * PI
    print(" design        mults   avg mu [dB]   worst mu [dB] at mu")
    for n in (4, 8, 12, 16):
        C = fr.lagrange_farrow(n)
        ew, mw = fr.worst_mu_error(C, wp)
        print(f" Lagrange N={n:<3d} {fr.multiplies(C):5d}   {fr.snr_db(fr.error_power(C, wp)):9.2f}"
              f"   {fr.snr_db(ew):11.2f}   {mw:.3f}")
    for n, m in ((4, 2), (6, 3), (8, 3), (8, 4), (8, 7), (10, 5), (12, 6)):
        C = fr.ls_farrow(n, m, wp)
        ew, mw = fr.worst_mu_error(C, wp)
        print(f" LS N={n:<2d} M={m:<2d}  {fr.multiplies(C):5d}   {fr.snr_db(fr.error_power(C, wp)):9.2f}"
              f"   {fr.snr_db(ew):11.2f}   {mw:.3f}")
    Cl = fr.lagrange_farrow(8)
    Cls = fr.ls_farrow(8, 7, wp)
    print(f" LS(8,7) vs Lagrange(8): {fr.snr_db(fr.error_power(Cls, wp)) - fr.snr_db(fr.error_power(Cl, wp)):.2f} dB "
          f"better with the same structure")

    section(f"3. Cheapest design for {TARGET_DB:.0f} dB interpolation SNR")
    print(" wp/pi  criterion   Lagrange (N, mults, dB)    LS (N, M, mults, dB)")
    for f in (0.25, 0.3375, 0.5, 0.675):
        for crit in ("avg", "worst"):
            lag, ls = cheapest(f * PI, crit)
            lt = f"N={lag[0]:<3d} {lag[2]:5d} {lag[3]:6.2f}" if lag else "none <= 40"
            st = f"N={ls[0]:<2d} M={ls[1]:<2d} {ls[2]:4d} {ls[3]:6.2f}"
            print(f" {f:6.4f} {crit:>6s}      {lt:<24s}   {st}")

    section("4. Arbitrary-ratio resampling, measured vs predicted")
    # 4 samples/symbol, RRC alpha 0.35 -> occupied band (1 + alpha) pi / 4.
    wp = 1.35 * PI / 4
    L = 8192
    sig = fr.PeriodicBandlimited(L, wp, rng)
    x = sig.samples()
    ratio = 10.0e6 / (4 * 2.3456e6)            # ADC 10 MS/s to 4 x 2.3456 MS/s
    t = 0.3 + ratio * np.arange(int(3 * L / ratio))
    ref = sig(t)
    print(f" band wp = {wp / PI:.4f} pi, {sig.k.size} tones, ratio {ratio:.6f}, {t.size} outputs")
    print(" design        predicted [dB]  measured [dB]  continuous J [dB]")
    for name, C in (("linear", fr.lagrange_farrow(2)),
                    ("Lagrange 4", fr.lagrange_farrow(4)),
                    ("Lagrange 8", fr.lagrange_farrow(8)),
                    ("LS 6, 3", fr.ls_farrow(6, 3, wp)),
                    ("LS 8, 4", fr.ls_farrow(8, 4, wp))):
        y = fr.resample(x, t, C)
        meas = np.sum(np.abs(y - ref) ** 2) / np.sum(np.abs(ref) ** 2)
        print(f" {name:<12s}  {fr.snr_db(sig.predicted_error(C)):13.2f}  {fr.snr_db(meas):13.2f}"
              f"  {fr.snr_db(fr.error_power(C, wp)):13.2f}")

    section("5. SNR vs mu: tap-limited designs peak mid-sample, order-limited at the samples")
    mus = (0.0, 0.01, 0.05, 0.25, 0.5)
    print(" design          " + "".join(f"  mu={m:<5.2f}" for m in mus) + "   [dB]")
    for m in (3, 4):
        for n in (6, 8, 12):
            C = fr.ls_farrow(n, m, wp)
            s = fr.snr_db(fr.error_vs_mu(C, wp, mus))
            print(f" LS N={n:<2d} M={m}      " + "".join(f"  {v:8.2f}" for v in s))
        s = fr.snr_db(fr.mu_order_bound(m, wp, mus))
        print(f" M={m} bound (N->inf)" + "".join(f"  {v:8.2f}" for v in s))

    section("6. Doppler-only correction: mu dwells, so the block SNR follows SNR(mu)")
    # LEO S-band pass: range rate 7 km/s gives a 23 ppm sample-clock ratio,
    # so mu crawls through [0, 1) once every 43k samples.
    eps = 7.0e3 / 299792458.0
    block = 512
    nblk = 96
    t = (1.0 + eps) * np.arange(nblk * block)
    ref = sig(t)
    print(f" eps = {eps * 1e6:.2f} ppm, mu advances {eps * block:.4f} per {block}-sample block, "
          f"{nblk} blocks starting at mu = 0")
    print(" design      mults  uniform avg   min block meas   min block pred   max |meas-pred|")
    for n, m in ((6, 3), (6, 4), (8, 3), (8, 4)):
        C = fr.ls_farrow(n, m, wp)
        y = fr.resample(x, t, C)
        meas, pred = [], []
        for b in range(nblk):
            sl = slice(b * block, (b + 1) * block)
            mu_b = (t[sl] - np.floor(t[sl]))[::16]
            meas.append(fr.snr_db(np.sum(np.abs(y[sl] - ref[sl]) ** 2) / np.sum(np.abs(ref[sl]) ** 2)))
            pred.append(fr.snr_db(sig.predicted_error(C, mu_b)))
        meas, pred = np.array(meas), np.array(pred)
        print(f" LS N={n} M={m}  {fr.multiplies(C):5d}  {fr.snr_db(fr.error_power(C, wp)):9.2f}"
              f"   {meas.min():12.2f}     {pred.min():12.2f}     {np.abs(meas - pred).max():10.2f}")


if __name__ == "__main__":
    main()
