# Astron Built this AP
# Project 078 | Kalman filtering and sensor fusion | Gyro noise identification by Allan variance
# Author: Aditya (aditya-astron)
# Date: 2026-12-04 IST
"""
Identify the noise model of a navigation-grade gyro from a static record and
use it to predict attitude drift through a star tracker outage.

Truth (one axis, 10 Hz):
    ARW  N  = 0.001 deg/sqrt(h)
    bias Gauss-Markov  s = 0.010 deg/h, Tc = 300 s
    RRW  K  = 0.003 deg/h/sqrt(h)

1. Exact discrete AVAR of each term vs the continuous textbook curves.
2. Estimator statistics on a short record: exact mean and edf of the
   overlapping AVAR (Gaussian quadratic form) vs Riley's edf formulas and
   Monte Carlo; chi-square interval coverage.
3. Identification from an 8 h record: model fit vs IEEE-952 slope lines,
   Monte Carlo over records.
4. Record length: what 48 h buys for the random walk term.
5. Attitude drift in an outage: exact discrete vs continuous vs Monte Carlo,
   and what each identified model predicts.
"""
import argparse
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

import allan as A

D, H = A.DEG, A.HOUR
T0 = 0.1
TRUTH = (0.001 * D / np.sqrt(H), 0.010 * D / H, 300.0, 0.003 * D / H / np.sqrt(H))


def fmt_params(p):
    N, s, Tc, K = p
    return (f"N {A.arw_to_deg_rthr(N):.5f} deg/rt-h  s {A.rate_to_deg_hr(s):.5f} deg/h  "
            f"Tc {Tc:6.1f} s  K {A.rrw_to_deg_hr_rthr(K):.5f} deg/h/rt-h")


def section1():
    print("== 1. Exact discrete AVAR vs continuous forms (t0 = 0.1 s) ==")
    N, s, Tc, K = TRUTH
    m = np.array([1, 2, 10, 100, 3000, 30000])
    tau = m * T0
    rr = A.avar_rrw(K, T0, m) / A.avar_rrw_continuous(K, tau) - 1.0
    gm = A.avar_gm(s, Tc, T0, m) / A.avar_gm_continuous(s, Tc, tau) - 1.0
    print("   tau s   RRW disc/cont-1   t0^2/(2tau^2)   GM disc/cont-1")
    for i in range(len(m)):
        print(f"{tau[i]:8.1f}   {rr[i]:14.3e}   {T0**2 / (2 * tau[i]**2):13.3e}   {gm[i]:14.3e}")
    wh = A.avar_white(N, T0, m) * tau / N**2 - 1.0
    print(f"white: max |AVAR tau / N^2 - 1| = {np.max(np.abs(wh)):.1e}")

    # Gauss-Markov ADEV peak, continuous form
    f = lambda a: -np.sqrt(A.avar_gm_continuous(1.0, 1.0, a))
    r = minimize_scalar(f, bounds=(0.5, 5.0), method="bounded", options={"xatol": 1e-10})
    print(f"GM ADEV peak at tau = {r.x:.4f} Tc, ADEV = {-r.fun:.4f} s")

    taus = np.unique(np.round(np.logspace(0, np.log10(2e5), 4000))).astype(int)
    adev = np.sqrt(A.avar_model(TRUTH, T0, taus))
    i = np.argmin(adev)
    print(f"truth ADEV minimum {A.rate_to_deg_hr(adev[i]):.5f} deg/h at tau = {taus[i] * T0:.0f} s"
          f" (GM peak alone {A.rate_to_deg_hr(-r.fun * s):.5f} deg/h at {r.x * Tc:.0f} s)\n")
    return r.x, -r.fun


def section2(rng, trials):
    print("== 2. Overlapping AVAR estimator on n = 400 samples ==")
    n = 400
    cases = [("white", (TRUTH[0], 1e-30, 300.0, 0.0)),
             ("GM Tc=3s", (1e-30, TRUTH[1], 3.0, 0.0)),
             ("RRW", (1e-30, 1e-30, 300.0, TRUTH[3])),
             ("all", (TRUTH[0], TRUTH[1], 3.0, TRUTH[3]))]
    print(" process    m  mean/model-1  edf exact  Riley WFM  Riley RWFM  MC var/exact  "
          "90% cover exact  naive")
    rows = []
    for name, p in cases:
        C = A.rate_covariance(n, T0, *p)
        lam, V = np.linalg.eigh(C)                 # RW row 0 is singular
        L = V * np.sqrt(np.maximum(lam, 0.0))
        ms = [1, 4, 16, 64]
        y = (L @ rng.standard_normal((n, trials))).T
        est = A.avar_overlapping(y, T0, ms)
        for j, m in enumerate(ms):
            mean, var, edf = A.estimator_moments(C, T0, m)
            true = float(A.avar_model(p, T0, m))
            mc_var = np.var(est[:, j])
            lo, hi = chi2.ppf([0.95, 0.05], edf)
            cov_exact = np.mean((edf * est[:, j] / lo <= true) & (true <= edf * est[:, j] / hi))
            naive = n / m - 1.0
            lo2, hi2 = chi2.ppf([0.95, 0.05], naive)
            cov_naive = np.mean((naive * est[:, j] / lo2 <= true) & (true <= naive * est[:, j] / hi2))
            print(f" {name:9s} {m:3d}  {mean / true - 1:12.1e}  {edf:9.2f}  {A.edf_white_fm(n + 1, m):9.2f}"
                  f"  {A.edf_rw_fm(n + 1, m):10.2f}  {mc_var / var:12.3f}  {cov_exact:15.3f}  {cov_naive:.3f}")
            rows.append((name, m, mean / true - 1, mc_var / var, cov_exact))
    se = np.sqrt(2.0 / trials)
    print(f"(MC var ratio 1-sigma ~ {se:.3f} for Gaussian; heavier for few-edf cases;"
          f" coverage 1-sigma {np.sqrt(0.09 / trials):.3f})\n")
    return rows


def identify(rng, n, runs, label):
    m = A.tau_grid(n)
    p0 = (2 * TRUTH[0], 0.5 * TRUTH[1], 100.0, 2 * TRUTH[3])
    fits, lines = [], []
    first = None
    for k in range(runs):
        y = A.simulate(n, T0, *TRUTH, rng)
        av = A.avar_overlapping(y, T0, m)
        fits.append(A.fit_model(av, T0, m, n, p0))
        lines.append(A.slope_lines(av, T0, m))
        if first is None:
            first = av
    fits, lines = np.array(fits), np.array(lines)
    return m, first, fits, lines


def summarise(fits, lines):
    N, s, Tc, K = TRUTH
    conv = [A.arw_to_deg_rthr, A.rate_to_deg_hr, lambda x: x, A.rrw_to_deg_hr_rthr]
    names = ["N deg/rt-h", "s deg/h", "Tc s", "K deg/h/rt-h"]
    print("  parameter         truth   fit mean  fit sd/truth  fit bias/truth   lines mean  lines bias/truth")
    line_cols = {0: 0, 3: 1}
    for i in range(4):
        tv = conv[i](TRUTH[i])
        f = conv[i](fits[:, i])
        out = (f"  {names[i]:13s} {tv:9.5f}  {f.mean():9.5f}  {f.std() / tv:12.3f}"
               f"  {f.mean() / tv - 1:14.3f}")
        if i in line_cols:
            l = conv[i](lines[:, line_cols[i]])
            out += f"   {l.mean():10.5f}  {l.mean() / tv - 1:16.3f}"
        print(out)
    B = A.rate_to_deg_hr(lines[:, 2])
    print(f"  slope-line B = min ADEV / 0.664: {B.mean():.5f} deg/h (sd {B.std():.5f}),"
          f" minimum at tau {np.median(lines[:, 3]):.0f} s median")


def section3(rng, runs):
    print(f"== 3. Identification from an 8 h record at 10 Hz, {runs} records ==")
    n = int(8 * H / T0)
    m, av, fits, lines = identify(rng, n, runs, "8 h")
    model = A.avar_model(TRUTH, T0, m)
    fit0 = A.avar_model(fits[0], T0, m)
    print("  first record (deg/h):  tau s     ADEV est   ADEV truth   ADEV fit")
    for i in range(0, len(m), 4):
        print(f"                     {m[i] * T0:8.1f}   {A.rate_to_deg_hr(np.sqrt(av[i])):9.5f}"
              f"   {A.rate_to_deg_hr(np.sqrt(model[i])):9.5f}   {A.rate_to_deg_hr(np.sqrt(fit0[i])):9.5f}")
    print(f"  first-record fit: {fmt_params(fits[0])}")
    summarise(fits, lines)
    print()
    return fits, lines


def section4(rng, runs):
    print(f"== 4. Same with a 48 h record, {runs} records ==")
    n = int(48 * H / T0)
    _, _, fits, lines = identify(rng, n, runs, "48 h")
    summarise(fits, lines)
    print()
    return fits, lines


def outage_sigma(p, T):
    Kn = int(round(T / T0))
    return np.sqrt(sum(A.outage_angle_var(p, T0, Kn)))


def section5(rng, fits, lines, gm_peak, trials):
    print("== 5. Attitude drift with the bias estimate frozen at outage start ==")
    N, s, Tc, K = TRUTH
    Ts = np.array([60.0, 300.0, 1800.0])
    Kmax = int(Ts[-1] / T0)
    idx = (Ts / T0).astype(int)
    ang = []
    batch = 200
    for b in range(0, trials, batch):
        w, x, r = A.simulate(Kmax + 1, T0, *TRUTH, rng, shape=(batch,), components=True)
        e = w[:, 1:] + (x[:, 1:] - x[:, :1]) + (r[:, 1:] - r[:, :1])
        th = np.cumsum(e, axis=1) * T0
        ang.append(th[:, idx - 1])
    ang = np.concatenate(ang)
    print("   T s   white(arcsec)  GM     RRW    exact 1-sig   continuous    MC 1-sig (+-1se)")
    asec = 3600.0 / D
    for j, T in enumerate(Ts):
        wv, gv, rv = A.outage_angle_var(TRUTH, T0, int(T / T0))
        cont = np.sqrt(N * N * T + A.outage_gm_continuous(s, Tc, T) + K * K * T**3 / 3.0)
        mc = np.std(ang[:, j])
        print(f"{T:6.0f}   {np.sqrt(wv) * asec:11.3f}  {np.sqrt(gv) * asec:6.3f}  {np.sqrt(rv) * asec:6.3f}"
              f"   {np.sqrt(wv + gv + rv) * asec:10.3f}   {cont * asec:10.3f}   {mc * asec:8.3f} "
              f"(+-{mc / np.sqrt(2 * trials) * asec:.3f})")

    print("\n  3-sigma drift predicted by each identified model (arcsec):")
    print("   T s     truth   fit median [5%, 95%]        slope N,K only   slope N,K + GM from min")
    a_star, peak = gm_peak
    for T in Ts:
        tr = 3 * outage_sigma(TRUTH, T) * asec
        pf = np.array([3 * outage_sigma(p, T) * asec for p in fits])
        # slope lines: N and K only, then add a GM read off the ADEV minimum
        # (Tc = tau_min / a*, s = ADEV_min / peak) as a datasheet engineer would
        pl = np.array([3 * outage_sigma((l[0], 1e-30, 300.0, l[1]), T) * asec for l in lines])
        pg = np.array([3 * outage_sigma((l[0], l[2] * 0.664 / peak, l[3] / a_star, l[1]), T) * asec
                       for l in lines])
        q5, q50, q95 = np.percentile(pf, [5, 50, 95])
        print(f"{T:6.0f}  {tr:8.3f}   {q50:8.3f} [{q5:7.3f}, {q95:7.3f}]   {np.median(pl):12.3f}"
              f"   {np.median(pg):14.3f}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo runs")
    args = ap.parse_args()
    rng = np.random.default_rng(78)
    q = args.quick
    print("Truth: " + fmt_params(TRUTH) + "\n")
    gm_peak = section1()
    section2(rng, 4000 if q else 20000)
    fits8, lines8 = section3(rng, 40 if q else 200)
    section4(rng, 10 if q else 40)
    section5(rng, fits8, lines8, gm_peak, 1000 if q else 4000)


if __name__ == "__main__":
    main()
