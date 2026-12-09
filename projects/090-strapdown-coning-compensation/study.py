# Astron Built this AP
# Project 090 | Navigation | Strapdown coning compensation: algorithm design, drift error and update-rate sizing
# Author: Aditya (aditya-astron)
# Date: 2026-12-09 IST
"""Design the coning algorithms, check them against a 40-digit chained
quaternion simulation, then size the gyro sample rate for a launcher IMU:
1 deg/s coherent two-axis angular vibration anywhere in 10-500 Hz, coning
algorithm error budget 1e-4 deg/h (1 % of the true coning drift at 500 Hz)."""
from fractions import Fraction

import numpy as np

from coning import (MILLER, IGNAGNI_1PLUS1, design_lag_weights, drift_coefficient,
                    leading_error, lag_sums, lag_pairs, drift_error, simulate,
                    true_coning_drift)

RAD_S_TO_DEG_H = np.degrees(1.0) * 3600.0

A = np.radians(1.0)              # transverse rate amplitude, rad/s
F_BAND = (10.0, 500.0)           # Hz
SPEC = 1e-4 / RAD_S_TO_DEG_H     # rad/s


def algorithms():
    algs = [("first order (no coning term)", {}, 1)]
    algs.append(("1+1 (Ignagni, prev. sample)", IGNAGNI_1PLUS1, 1))
    algs.append(("2-sample (Miller)", MILLER[2], 2))
    algs.append(("3-sample (Miller 1983)", MILLER[3], 3))
    algs.append(("3-sample (optimal)", lag_pairs(design_lag_weights(3)[0], 3), 3))
    algs.append(("4-sample (Miller 1983)", MILLER[4], 4))
    algs.append(("4-sample (optimal)", lag_pairs(design_lag_weights(4)[0], 4), 4))
    K13 = design_lag_weights(1, 3)[0]
    algs.append(("1+3 (3 prev. samples)", {(1 - l, 1): k for l, k in enumerate(K13, 1)}, 1))
    return algs


def worst_error(pairs, n, fs, gyro):
    f = np.geomspace(*F_BAND, 4000)
    W = 2 * np.pi * f
    return np.max(np.abs(drift_error(pairs, n, A, W, 1.0 / fs, gyro)))


def min_sample_rate(pairs, n, gyro):
    """Lowest gyro sample rate meeting SPEC everywhere in the band (log
    scan, then bisection); None if no rate below 1 MHz does."""
    grid = np.geomspace(1.1 * F_BAND[1], 1e6, 400)
    ok = [fs for fs in grid if worst_error(pairs, n, fs, gyro) <= SPEC]
    if not ok:
        return None
    hi = ok[0]
    lo = grid[max(0, np.searchsorted(grid, hi) - 1)]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if worst_error(pairs, n, mid, gyro) <= SPEC else (mid, hi)
    return hi


def main():
    print("1. Lag weights from exact series matching (rational arithmetic)")
    print("   N+P    lag weights K_l                       drift error eps")
    for n, p in [(2, 0), (3, 0), (4, 0), (5, 0), (1, 1), (1, 2), (1, 3), (2, 1)]:
        K, c, order = design_lag_weights(n, p)
        D, q = drift_coefficient(n, p)
        T_den = Fraction(n ** q) / D            # eps = alpha^2 W (W T)^q / T_den
        print(f"   {n}+{p}  {', '.join(str(k) for k in K):38s}"
              f" {str(D):>9s} a^2 W lam^{q}  = a^2 W (W T)^{q} / {abs(T_den)}")
    print("   Published pair forms reduced to lag sums:")
    for n in (2, 3, 4):
        Ks = lag_sums(MILLER[n])
        c, p = leading_error(Ks, n)
        print(f"   Miller {n}-sample: K = {', '.join(str(k) for k in Ks):28s}"
              f" leading error {c} lam^{p}")

    print("\n2. Analytic drift vs 40-digit chained quaternion simulation")
    print("   (alpha = 1e-4 rad, W = 2 pi rad/s, 4 cone periods, slope at whole periods)")
    print("   algorithm                       lam    simulated     exact-in-lam   sim/theory     leading term")
    W = 2 * np.pi
    alpha = 1e-4
    for name, pairs, n in algorithms()[1:]:
        c, p = leading_error(lag_sums(pairs), n)
        for per_period in (12, 24):                # samples per cone period
            s, h = simulate(pairs, n, alpha, W, per_period // n, 4)
            lam = W * h
            pr = drift_error(pairs, n, W * np.sin(alpha), W, h)
            lead = float(c) / n * np.sin(alpha) ** 2 * W * lam ** (p - 1)
            print(f"   {name:31s} {lam:5.3f} {s: .5e}  {pr: .5e}  {s / pr:.9f}  {lead: .4e}")
    print("   increments from trapezoid-integrated rate samples instead:")
    for name, pairs, n in algorithms():
        for per_period in (12, 24):
            s, h = simulate(pairs, n, alpha, W, per_period // n, 4, gyro="trapezoid")
            pr = drift_error(pairs, n, W * np.sin(alpha), W, h, gyro="trapezoid")
            lead = -np.sin(alpha) ** 2 * W * (W * h) ** 2 / 12
            print(f"   {name:31s} {W * h:5.3f} {s: .5e}  {pr: .5e}  {s / pr:.9f}  {lead: .4e}")

    print("\n3. O(alpha^4) residual left after the alpha^2 theory: (sim - theory) / (alpha^4 W)")
    worst = 0.0
    for name, pairs, n in [algorithms()[2], algorithms()[4], algorithms()[6]]:
        for per_period in (12, 24, 48):
            r = []
            for a in (0.02, 0.04):
                s, h = simulate(pairs, n, a, W, per_period // n, 4)
                r.append((s - drift_error(pairs, n, W * np.sin(a), W, h)) / (a ** 4 * W))
            worst = max(worst, abs(r[0]), abs(r[1]))
            print(f"   {name:24s} lam {W * h:5.3f}: {r[0]: .4e} (a=0.02)  {r[1]: .4e} (a=0.04)")
    Wmin = 2 * np.pi * F_BAND[0]
    print(f"   design case: alpha^4 W = A^4 / W^3 is largest at 10 Hz; with |coef| <= {worst:.3f}"
          f" the residual is < {worst * A ** 4 / Wmin ** 3 * RAD_S_TO_DEG_H:.1e} deg/h")

    print("\n4. Launcher IMU sizing: A = 1 deg/s coherent, 10-500 Hz, budget 1e-4 deg/h")
    f = np.array(F_BAND)
    td = true_coning_drift(A, 2 * np.pi * f) * RAD_S_TO_DEG_H
    print(f"   true coning drift {td[0]:.3f} deg/h at 10 Hz, {td[1]:.4f} deg/h at 500 Hz")
    print("   algorithm                       gyro          min fs [Hz]  updates/s  cross/s   err@fs=2kHz [deg/h]")
    for gyro in ("integrating", "trapezoid"):
        for name, pairs, n in algorithms():
            fs = min_sample_rate(pairs, n, gyro)
            e2k = worst_error(pairs, n, 2000.0, gyro) * RAD_S_TO_DEG_H
            if fs is None:
                print(f"   {name:31s} {gyro:12s}  {'> 1e6':>11s}  {'-':>9s}  {'-':>7s}   {e2k:.3e}")
                continue
            print(f"   {name:31s} {gyro:12s}  {fs:11.0f}  {fs / n:9.0f}  {len(pairs) * fs / n:7.0f}   {e2k:.3e}")


if __name__ == "__main__":
    main()
