# Astron Built this AP
# Project 109 | Kalman filtering and sensor fusion | Gyro and star tracker noise identification by autocovariance least squares
# Author: Aditya (aditya-astron)
# Date: 2026-12-16 IST
"""
Calibration scenario: a MEMS gyro + 5 Hz star tracker filter flown with
datasheet noise values that are wrong (ARW 3.2x low, RRW 10x high, tracker
noise 2x low). Two-hour innovation record from that filter; recover the true
noise and retune.

Truth: ARW sigma_v = 4.4e-5 rad/s^0.5 (0.15 deg/rt-h), RRW sigma_u =
3e-7 rad/s^1.5, tracker 10 arcsec (4.85e-5 rad) 1-sigma.
"""
import time
import numpy as np
from scipy.stats import chi2

from als import (model, q_matrix, kalman_gain, innovation_autocov, als_matrix,
                 sample_autocov, als_solve, simulate_innovations,
                 posterior_sigma, ljung_box, spectral_basis, periodogram,
                 fisher, whittle_ml)

DT = 0.2
SV2, SU2, R = 4.4e-5**2, 3e-7**2, 4.85e-5**2
TRUE = np.array([SV2, SU2, R])
NAMES = ("sv^2", "su^2", "R")
DEGH = np.degrees(1.0) * 3600     # rad/s -> deg/h


def mistuned_gain(A, C):
    L, _ = kalman_gain(A, C, q_matrix(DT, 0.1 * SV2, 100 * SU2), 0.25 * R)
    return L


def ratio_line(label, est):
    r = est / TRUE
    med = np.median(r, axis=0)
    sd = r.std(axis=0)
    cells = "  ".join(f"{m:7.3f} +- {s:6.3f}" for m, s in zip(med, sd))
    print(f"  {label:<22s} {cells}")


def main():
    t0 = time.time()
    A, C = model(DT)
    Q = q_matrix(DT, SV2, SU2)
    Lo, _ = kalman_gain(A, C, Q, R)
    Lm = mistuned_gain(A, C)

    print("Filter accuracy (1-sigma after update)")
    so = posterior_sigma(A, C, Lo, Q, R)
    sm = posterior_sigma(A, C, Lm, Q, R)
    print(f"  optimal gain    : attitude {so[0]*206265:6.3f} arcsec, "
          f"bias {so[1]*DEGH:6.3f} deg/h")
    print(f"  datasheet gain  : attitude {sm[0]*206265:6.3f} arcsec, "
          f"bias {sm[1]*DEGH:6.3f} deg/h "
          f"({sm[0]/so[0]:.3f}x, {sm[1]/so[1]:.2f}x)")
    print("  sensitivity to su^2 alone (attitude, bias ratio vs optimal):")
    for f in (0.01, 0.1, 0.3, 3, 10, 100):
        L, _ = kalman_gain(A, C, q_matrix(DT, SV2, f * SU2), R)
        s = posterior_sigma(A, C, L, Q, R)
        print(f"    su^2 x {f:<5g}  {s[0]/so[0]:.4f}  {s[1]/so[1]:.3f}")

    print("\nALS rank vs number of lags (one output, three unknowns)")
    for N in (1, 2, 3, 5):
        print(f"  N = {N}: rank {np.linalg.matrix_rank(als_matrix(A, C, Lm, DT, N))}")

    rng = np.random.default_rng(20261216)
    runs, hours = 200, 2.0
    n = int(hours * 3600 / DT)
    Y = simulate_innovations(A, C, Lm, DT, SV2, SU2, R, n, runs, rng)

    lb = np.array([ljung_box(y, 30) for y in Y])
    print(f"\nLjung-Box, 30 lags, 2 h record: datasheet gain rejected in "
          f"{np.mean(chi2.sf(lb, 30) < 0.05)*100:.0f} % of runs "
          f"(median Q = {np.median(lb):.0f}, 5 % critical {chi2.isf(0.05, 30):.1f})")

    print(f"\nEstimate / truth over {runs} runs of {hours:g} h (median +- std)")
    print(f"  {'':<22s} " + "  ".join(f"{s:>17s}" for s in NAMES))
    for N in (20, 50, 200):
        Acal = als_matrix(A, C, Lm, DT, N)
        ch = sample_autocov(Y, N)
        est = np.array([als_solve(Acal, c) for c in ch])
        ratio_line(f"ALS, {N} lags", est)
    Acal = als_matrix(A, C, Lm, DT, 200)
    als2h = np.array([als_solve(Acal, c) for c in sample_autocov(Y, 200)])
    Sb = spectral_basis(A, C, Lm, DT, n)
    I = periodogram(Y)
    wh2h = np.array([whittle_ml(Sb, I[r], als2h[r]) for r in range(runs)])
    print(f"  ALS returns su^2 = 0 exactly in {np.mean(als2h[:, 1] == 0)*100:.0f} % of runs")
    ratio_line("Whittle ML", wh2h)
    crb = np.sqrt(np.diag(np.linalg.inv(fisher(Sb, TRUE)))) / TRUE
    print(f"  {'Cramer-Rao bound':<22s} " +
          "  ".join(f"{'':7s} +- {c:6.3f}" for c in crb))

    print("\nRecord length (Whittle ML started from ALS, datasheet gain)")
    print("  hours  runs   su^2 median   su^2 std   CRB     sv^2 std  R std")
    results = {2.0: wh2h}
    for hours, runs_h in ((8.0, 120), (32.0, 50)):
        n_h = int(hours * 3600 / DT)
        Yh = simulate_innovations(A, C, Lm, DT, SV2, SU2, R, n_h, runs_h, rng)
        Sbh = spectral_basis(A, C, Lm, DT, n_h)
        Ih = periodogram(Yh)
        a0 = np.array([als_solve(Acal, c) for c in sample_autocov(Yh, 200)])
        results[hours] = np.array([whittle_ml(Sbh, Ih[r], a0[r])
                                   for r in range(runs_h)])
    for hours, est in results.items():
        n_h = int(hours * 3600 / DT)
        crb_h = np.sqrt(np.diag(np.linalg.inv(
            fisher(spectral_basis(A, C, Lm, DT, n_h), TRUE)))) / TRUE
        r = est / TRUE
        print(f"  {hours:5.0f}  {len(est):4d}   {np.median(r[:,1]):9.3f}   "
              f"{r[:,1].std():8.3f}   {crb_h[1]:6.3f}   {r[:,0].std():7.4f}  "
              f"{r[:,2].std():6.4f}")
    h20 = 2.0 * (crb[1] / 0.2) ** 2
    print(f"  CRB scaling: 20 % on su^2 (10 % on sigma_u) needs {h20:.1f} h")

    print("\nRetuned filter, sigma / optimal (median / 90th percentile)")
    print("  (zero estimates floored at 1e-6 x truth: with su^2 = 0 the filter")
    print("   stops tracking bias and the error grows without bound)")
    for label, est in (("ALS 200 lags, 2 h", als2h), ("Whittle ML, 2 h", wh2h),
                       ("Whittle ML, 8 h", results[8.0]),
                       ("Whittle ML, 32 h", results[32.0])):
        rb, ra = [], []
        for th in est:
            th = np.maximum(th, 1e-6 * TRUE)   # nnls may return exact zeros
            L, _ = kalman_gain(A, C, q_matrix(DT, th[0], th[1]), th[2])
            s = posterior_sigma(A, C, L, Q, R)
            ra.append(s[0] / so[0])
            rb.append(s[1] / so[1])
        print(f"  {label:<20s} bias {np.median(rb):.3f} / {np.percentile(rb, 90):.3f}"
              f"   attitude {np.median(ra):.4f} / {np.percentile(ra, 90):.4f}")
    print(f"\n[{time.time()-t0:.0f} s]")


if __name__ == "__main__":
    main()
