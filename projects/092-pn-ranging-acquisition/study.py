# Astron Built this AP
# Project 092 | Navigation / RF ranging | PN ranging code acquisition: component correlation, M-ary error and CRT range resolution
# Author: Aditya (aditya-astron)
# Date: 2026-12-10 IST
"""PN ranging acquisition study: T2B vs T4B.

1. Component sequences and their two-level autocorrelation.
2. Exact composite-to-component correlation from the CRT argument, checked
   against a direct sum over all 1 009 470 chips, and against the
   fair-coin approximation.
3. Acquisition error per component (orthogonal M-ary) and for the whole
   range, checked by chip-level Monte Carlo with CRT reconstruction.
4. Energy needed for 1e-3 acquisition failure, the C1 tracking power gain of
   T4B, and the tracking energy above which T4B wins overall.
5. Unambiguous range for a few chip rates.
"""
import sys
import time

import numpy as np

from pnrange import (LENGTHS, PERIOD, Fraction, acquisition_failure, components,
                     composite, crt, exact_component_correlation,
                     independent_model_correlation, periodic_autocorr,
                     required_prn0_T, simulate_acquisition)

C = 299_792_458.0
db = lambda x: 10 * np.log10(x)


def main(mc_trials=1500):
    comps = components()
    print(f"Component lengths {LENGTHS}, period {PERIOD} chips")
    print("\n1. Components")
    for c in comps:
        A = periodic_autocorr(c)
        print(f"   L = {len(c):2d}  sum = {int(c.sum()):+d}  off-peak autocorrelation {set(A[1:])}")

    print("\n2. Composite-to-component correlation (exact, one period)")
    corr = {}
    n = np.arange(PERIOD, dtype=np.int64)
    for v in (2, 4):
        R = exact_component_correlation(v, comps)
        corr[v] = R
        ind = independent_model_correlation(v)
        s = composite(v, comps=comps).astype(np.int64)
        print(f"   v = {v} ({'T2B' if v == 2 else 'T4B'}); P(s = +1) = {np.mean(s == 1):.6f}")
        print("     k   L   R_k(0)      R_k(off)     fair-coin R   direct sum")
        for k, c in enumerate(comps):
            L = len(c)
            z = np.bincount(n % L, weights=s, minlength=L)
            direct = [Fraction(int(round(np.dot(z, np.roll(c, -j)))), PERIOD) for j in range(L)]
            ok = "exact" if direct == R[k] else "MISMATCH"
            print(f"     {k + 1}  {L:2d}  {float(R[k][0]):.7f}  {float(R[k][1]):+.7f}"
                  f"   {float(ind[k]):.4f}        {ok}")
    gain = 20 * np.log10(float(corr[4][0][0]) / float(corr[2][0][0]))
    print(f"   C1 tracking power, T4B over T2B: {gain:+.3f} dB")

    print("\n3. Acquisition error, analytic vs chip-level Monte Carlo"
          f" ({mc_trials} trials, one period each)")
    rng = np.random.default_rng(92)
    for v, x_db in ((2, 19.0), (4, 31.0)):
        x = 10 ** (x_db / 10)
        pe, pfail = acquisition_failure(x, v, corr[v], comps)
        t0 = time.time()
        errs, rerr = simulate_acquisition(v, x, mc_trials, rng, comps=comps)
        print(f"   v = {v}, Pr T/N0 = {x_db:.1f} dB  ({time.time() - t0:.0f} s)")
        for k in range(6):
            p = errs[k] / mc_trials
            se = np.sqrt(pe[k] * (1 - pe[k]) / mc_trials)
            print(f"     C{k + 1} (L={LENGTHS[k]:2d}): analytic {pe[k]:.4f}   MC {p:.4f}"
                  f"   z = {(p - pe[k]) / se if se > 0 else 0:+.2f}")
        p = rerr / mc_trials
        se = np.sqrt(pfail * (1 - pfail) / mc_trials)
        print(f"     full range (CRT): analytic {pfail:.4f}   MC {p:.4f}   z = {(p - pfail) / se:+.2f}")

    print("\n4. Energy for P(acquisition failure) = 1e-3")
    req = {v: required_prn0_T(1e-3, v, corr[v]) for v in (2, 4)}
    for v in (2, 4):
        pe, _ = acquisition_failure(req[v], v, corr[v], comps)
        worst = int(np.argmax(pe))
        print(f"   v = {v}: Pr T/N0 = {db(req[v]):.3f} dB; per-component Pe "
              + ", ".join(f"{p:.1e}" for p in pe) + f" (C{worst + 1} dominates)")
    print(f"   T4B needs {db(req[4] / req[2]):.3f} dB more ({req[4] / req[2]:.2f}x the time)")
    print("   acquisition time [s] at Pr/N0:")
    for cn0 in (20, 30, 40, 50):
        t2, t4 = req[2] / 10 ** (cn0 / 10), req[4] / 10 ** (cn0 / 10)
        print(f"     {cn0} dB-Hz:  T2B {t2:9.4f}   T4B {t4:9.4f}")
    # Tracking quality K = Pr T_tr R1^2 / N0. Total energy = acq + K / R1^2.
    r2, r4 = float(corr[2][0][0]) ** 2, float(corr[4][0][0]) ** 2
    k_star = (req[4] - req[2]) / (1 / r2 - 1 / r4)
    print(f"   T4B is faster overall once the tracking needs Pr T R1^2/N0 > {db(k_star):.2f} dB")
    print(f"   (T2B tracking time at crossover = {k_star / r2 / req[2]:.2f}x its acquisition time)")

    print("\n5. Unambiguous two-way range c P / (2 fc)")
    for fc in (0.5e6, 1e6, 2e6, 4e6):
        print(f"   fc = {fc / 1e6:.1f} Mcps: period {PERIOD / fc:.4f} s, {C * PERIOD / (2 * fc) / 1e3:,.1f} km")

    print("\n   CRT spot check:", all(crt([t % L for L in LENGTHS]) == t
                                       for t in np.random.default_rng(1).integers(PERIOD, size=2000)))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
