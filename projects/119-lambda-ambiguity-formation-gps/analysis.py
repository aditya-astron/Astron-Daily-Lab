# Astron Built this AP
# Project 119 | Navigation | LAMBDA integer ambiguity resolution for formation-flying GPS
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""
How fast can an L1-only formation-flying GPS receiver pair fix its
double-difference ambiguities, and is the ratio test a safe gate?

Run: python3 analysis.py   (about 1-2 min)
"""
import time
import numpy as np
import gnss_model as g
import lambda_ils as lam

SIG_CODE = 0.5      # m, undifferenced C/A pseudorange noise
SIG_PHASE = 0.002   # m, undifferenced carrier phase noise
DT = 10.0           # s, epoch spacing
TARGET = 0.999      # required success rate
PF_MAX = 1e-3       # tolerated wrong-fix probability
L1 = (g.LAMBDA_L1,)
L1L2 = (g.LAMBDA_L1, g.LAMBDA_L2)


def q_float(u, vis, K, freqs):
    return np.linalg.inv(g.float_normals(u[:, :K], SIG_CODE, SIG_PHASE, freqs, vis[:, :K]))


def geometry_survey():
    print("== 1. Geometry survey: 96 windows, one every 15 min over 24 h ==")
    rows = []
    for t0 in np.arange(0, 86400, 900.0):
        u, vis, _ = g.track(t0 + np.arange(0, 1800, DT))
        Q1 = q_float(u, vis, 1, L1)
        Q2 = q_float(u, vis, 1, L1L2)
        pb1 = lam.success_bootstrap(lam.decorrelate(Q1)[2])
        pb2 = lam.success_bootstrap(lam.decorrelate(Q2)[2])
        # time to reach the target with L1 only, using the incremental normals
        N = 0.0
        k_fix = None
        for k in range(u.shape[1]):
            N = N + g.float_normals(u[:, k:k + 1], SIG_CODE, SIG_PHASE, L1, vis[:, k:k + 1])
            if lam.success_bootstrap(lam.decorrelate(np.linalg.inv(N))[2]) >= TARGET:
                k_fix = k + 1
                break
        rows.append((t0, u.shape[0], pb1, pb2, k_fix))
    rows = np.array([(r[0], r[1], r[2], r[3], np.nan if r[4] is None else r[4]) for r in rows])
    nsat = rows[:, 1]
    print(f"satellites in view at window start: min {nsat.min():.0f}, "
          f"median {np.median(nsat):.0f}, max {nsat.max():.0f}")
    print(" nsat  windows  single-epoch P_B (L1)      P_B (L1+L2)    epochs to {:.1%} (L1)".format(TARGET))
    for n in np.unique(nsat):
        r = rows[nsat == n]
        kf = r[:, 4]
        print(f"  {n:3.0f}  {len(r):5d}    median {np.median(r[:, 2]):.4f} min {r[:, 2].min():.4f}"
              f"   min {r[:, 3].min():.6f}    median {np.nanmedian(kf):4.0f}  max {np.nanmax(kf):4.0f}")
    kf = rows[:, 4]
    print(f"all windows: L1 instantaneous >= {TARGET} in {np.mean(kf == 1):.0%}; "
          f"time to fix median {np.nanmedian(kf) * DT:.0f} s, "
          f"95th pct {np.nanpercentile(kf, 95) * DT:.0f} s, max {np.nanmax(kf) * DT:.0f} s")
    print(f"L1+L2 instantaneous: min P_B {rows[:, 3].min():.6f} over all windows")
    return rows


def monte_carlo(u, vis, K, n_mc, rng):
    """Success rates of rounding, bootstrapping and ILS on a_hat ~ N(0, Q)."""
    Q = q_float(u, vis, K, L1)
    n = Q.shape[0]
    Z, Lz, Dz = lam.decorrelate(Q)
    L0, D0 = lam.ldl(Q)
    Qz = Z.T @ Q @ Z
    C = np.linalg.cholesky(Q)
    Zinv = np.linalg.inv(Z.T)
    ok_round = ok_br = ok_bz = ok_ils = 0
    ratio = np.empty(n_mc)
    correct = np.empty(n_mc, dtype=bool)
    for s in range(n_mc):
        a = C @ rng.standard_normal(n)      # true integers are 0
        ok_round += not np.any(np.rint(a))
        ok_br += not np.any(lam.bootstrap(a, L0, D0))
        zhat = Z.T @ a
        ok_bz += not np.any(lam.bootstrap(zhat, Lz, Dz))
        cand, sq = lam.search(zhat, Lz, Dz, 2)
        best = not np.any(cand[:, 0])
        ok_ils += best
        correct[s] = best
        ratio[s] = sq[1] / sq[0]
    p = dict(round=ok_round / n_mc, boot_raw=ok_br / n_mc, boot_z=ok_bz / n_mc,
             ils=ok_ils / n_mc)
    th = dict(boot_raw=lam.success_bootstrap(D0), boot_z=lam.success_bootstrap(Dz),
              upper=lam.success_ils_upper(Q), adop=lam.adop(Q), n=n,
              corr_raw=_max_corr(Q), corr_z=_max_corr(Qz))
    return p, th, ratio, correct


def _max_corr(Q):
    s = np.sqrt(np.diag(Q))
    R = Q / np.outer(s, s)
    return np.max(np.abs(R - np.eye(len(s))))


def weak_geometry_study(rows, rng, n_mc=50000):
    i = int(np.argmin(rows[:, 2]))
    t0 = rows[i, 0]
    u, vis, el = g.track(t0 + np.arange(0, 1800, DT))
    print(f"\n== 2. Weakest window: t0 = {t0:.0f} s, {u.shape[0]} satellites, "
          f"elevations {np.array2string(el[:, 0], precision=0)} deg ==")
    print(f"Monte Carlo, {n_mc} float vectors per row (binomial 1-sigma at p=0.5: "
          f"{0.5 / np.sqrt(n_mc):.4f})")
    print("  K  ADOP   max|rho| raw->Z   round  boot raw (MC/exact)  boot Z (MC/exact)"
          "   ILS MC  ILS upper")
    keep = {}
    for K in (1, 2, 3, 6, 12):
        p, th, ratio, correct = monte_carlo(u, vis, K, n_mc, rng)
        keep[K] = (ratio, correct)
        print(f" {K:2d}  {th['adop']:.3f}  {th['corr_raw']:.3f} -> {th['corr_z']:.3f}"
              f"   {p['round']:.4f}  {p['boot_raw']:.4f} / {th['boot_raw']:.4f}"
              f"     {p['boot_z']:.4f} / {th['boot_z']:.4f}    {p['ils']:.4f}   {th['upper']:.4f}")
    print("\nRatio test (accept if second-best / best squared norm >= c):")
    print("  K     c    P_success  P_fail  P_undecided   fail rate among accepted")
    for K, (ratio, correct) in keep.items():
        for c in (1.0, 2.0, 3.0):
            acc = ratio >= c
            ps = np.mean(acc & correct)
            pf = np.mean(acc & ~correct)
            pu = np.mean(~acc)
            far = pf / max(np.mean(acc), 1e-12)
            print(f" {K:2d}   {c:.0f}     {ps:.4f}    {pf:.4f}   {pu:.4f}       {far:.2e}")
    print(f"\nFixed-failure-rate threshold (P_fail <= {PF_MAX:g}, calibrated on the same samples):")
    print("  K   c*       P_success  P_fail")
    for K, (ratio, correct) in keep.items():
        c = ff_threshold(ratio, correct, PF_MAX)
        acc = ratio >= c
        print(f" {K:2d}   {c:8.2f}   {np.mean(acc & correct):.4f}    {np.mean(acc & ~correct):.4f}")
    return u, vis


def ff_threshold(ratio, correct, pf_max):
    """Smallest ratio threshold whose empirical failure rate is <= pf_max."""
    wrong = np.sort(ratio[~correct])[::-1]
    allowed = int(np.floor(pf_max * len(ratio)))
    if len(wrong) <= allowed:
        return 1.0
    return float(np.nextafter(wrong[allowed], np.inf))


def full_simulation(u, vis, rng, K=6, trials=400):
    print(f"\n== 3. End-to-end: noisy observations, float LSQ, LAMBDA, fixed baseline "
          f"(weakest window, K = {K}, {trials} trials) ==")
    u, vis = u[:, :K], vis[:, :K]
    M = u.shape[0] - 1
    Q = q_float(u, vis, K, L1)
    pb = lam.success_bootstrap(lam.decorrelate(Q)[2])
    b_true = np.array([[350.0, -120.0, 60.0]]) + np.arange(K)[:, None] * np.array([[0.2, 0.05, -0.1]])
    errs_f, errs_x, nis = [], [], []
    n_ok = 0
    for _ in range(trials):
        N_true = rng.integers(-2_000_000, 2_000_000, M).astype(float)
        a_f, b_f, Naa, blocks = g.simulate_and_solve(u, b_true, N_true, SIG_CODE, SIG_PHASE,
                                                     rng, L1, vis)
        e = a_f - N_true
        nis.append(e @ Naa @ e)
        a_fix, sq, _ = lam.lambda_ils(a_f, np.linalg.inv(Naa), 2)
        ok = np.array_equal(a_fix[:, 0], N_true)
        n_ok += ok
        b_x = g.fixed_baselines(blocks, a_fix[:, 0])
        errs_f.append(b_f[-1] - b_true[-1])
        if ok:
            errs_x.append(b_x[-1] - b_true[-1])
    errs_f, errs_x, nis = map(np.array, (errs_f, errs_x, nis))
    # predicted baseline covariance with ambiguities known, last epoch
    A_b, A_a, W = g.epoch_blocks(u[:, -1], SIG_CODE, SIG_PHASE, L1, vis[:, -1])
    pred_fix = np.sqrt(np.diag(np.linalg.inv(A_b.T @ W @ A_b))) * 1e3
    print(f"float ambiguity NIS mean {nis.mean():.2f} (expected {M}), "
          f"ILS success {n_ok / trials:.3f} (bootstrap bound {pb:.3f})")
    print(f"float baseline rms   x/y/z [mm]: {np.array2string(np.sqrt((errs_f ** 2).mean(0)) * 1e3, precision=1)}")
    print(f"fixed baseline rms   x/y/z [mm]: {np.array2string(np.sqrt((errs_x ** 2).mean(0)) * 1e3, precision=2)}"
          f"  (predicted {np.array2string(pred_fix, precision=2)})")


def main():
    t_start = time.time()
    rng = np.random.default_rng(119)
    print(f"L1 C/A: lambda = {g.LAMBDA_L1 * 100:.3f} cm, sigma code {SIG_CODE} m, "
          f"sigma phase {SIG_PHASE * 1e3:.0f} mm (undifferenced), epochs every {DT:.0f} s, "
          f"10 deg mask\n")
    rows = geometry_survey()
    u, vis = weak_geometry_study(rows, rng)
    full_simulation(u, vis, rng)
    print(f"\n({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
