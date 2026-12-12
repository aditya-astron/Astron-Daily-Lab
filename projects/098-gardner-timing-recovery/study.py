# Astron Built this AP
# Project 098 | Signal Processing | Gardner symbol timing recovery for a QPSK telemetry demodulator
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Gardner timing recovery for an RRC-shaped QPSK telemetry downlink.

  A. S-curve and detector gain: closed form vs quadrature vs time-domain sum
  B. Self-noise: exact statistics, its spectral null at DC, the resulting
     B_L^2 jitter floor and the bias it induces through the loop
  C. Interpolator error (linear, piecewise parabolic, cubic Farrow)
  D. Jitter vs Es/N0 against the linear-model prediction and the MCRB
  E. Loop bandwidth choice near the coded-link threshold

Run: python study.py   (about a minute)
"""
import math

import numpy as np

import gardner as g

ZETA = 1 / math.sqrt(2)
SPS = 4
TAU0 = 0.37          # puts the strobes near mu = 0.48, the worst case for interpolation


def kd_qpsk(a):
    return 2 * 2 * math.pi * g.scurve_amp_closed(a)


def closed_loop(a, esn0, blt, nsym=100000, seed=7, sps=SPS, ppm=0.0, skip=None):
    rng = np.random.default_rng(seed)
    y, _, tn = g.make_signal(nsym + 400, a, sps, esn0, rng, tau0=TAU0, ppm=ppm)
    kd = kd_qpsk(a)
    k1, k2 = g.loop_gains(blt, ZETA, kd)
    k0 = 20
    tk = g.run_loop(y, sps, (k0 + TAU0 + 0.15) * sps, k1, k2, nsym)
    eps = tk / sps - tn[k0:k0 + len(tk)]
    skip = skip or int(30 / blt)
    st = eps[skip:]
    slips = int(np.sum(np.abs(np.diff(np.round(eps)))))
    return float(st.mean()), float(st.std()), slips


def open_loop_acf(a, esn0, maxlag=40, nsym=200000, seed=11, sps=SPS, interp=g.interp_cubic):
    rng = np.random.default_rng(seed)
    y, _, tn = g.make_signal(nsym + 60, a, sps, esn0, rng, tau0=TAU0)
    e = g.ted_open_loop(y, sps, tn[20:20 + nsym] * sps, interp)
    e = e - e.mean()
    n = len(e) - maxlag
    return np.array([np.mean(e[:n] * e[l:n + l]) for l in range(maxlag + 1)])


def section_a():
    print("A. S-curve and detector gain (per rail, T = 1)")
    print("   alpha   4I closed     4I quadrature  max|sum - sinusoid|  K/rail   xi closed   xi quad")
    for a in (0.2, 0.35, 0.5, 1.0):
        e = np.linspace(-0.5, 0.5, 41)
        dev = np.max(np.abs(g.scurve_sum(e, a) + g.scurve_amp_closed(a) * np.sin(2 * np.pi * e)))
        print(f"   {a:4.2f}  {g.scurve_amp_closed(a):.12f} {g.scurve_amp_quad(a):.12f}   {dev:9.2e}"
              f"       {2 * math.pi * g.scurve_amp_closed(a):.4f}   {g.mcrb_xi_closed(a):.8f} {g.mcrb_xi_quad(a):.8f}")
    print("   Gain/alpha at 0.2, 0.35, 0.5: " + ", ".join(
        f"{2 * math.pi * g.scurve_amp_closed(a) / a:.3f}" for a in (0.2, 0.35, 0.5)) + "  (-> pi as alpha -> 0)\n")


def section_b():
    print("B. Self-noise (noise free, QPSK = 2 rails)")
    print("   alpha  E[e^2] closed   exact ACF lag0   open-loop sim   S_self(0) = sum_l R(l)")
    for a in (0.2, 0.35, 0.5):
        R = g.self_noise_acf(a, 80)
        rng = np.random.default_rng(3)
        y, _, tn = g.make_signal(800060, a, SPS, None, rng, tau0=0.0)
        e = g.ted_open_loop(y, SPS, tn[20:800020] * SPS)
        print(f"   {a:4.2f}   {2 * g.ted_var_lock_closed(a, 0.0):.6f}       {2 * R[0]:.6f}         {e.var():.6f}"
              f"        {2 * (R[0] + 2 * R[1:].sum()):.1e}")
    print("   The self-noise spectrum has a null at DC, so a narrow loop sees only its")
    print("   high-frequency tail and the jitter floor scales as B_L T, not sqrt(B_L T).\n")

    a = 0.35
    kd = kd_qpsk(a)
    R = 2 * g.self_noise_acf(a, 80)
    print(f"   alpha = {a}, closed loop with no noise, 100 ppm clock offset, cubic Farrow at {SPS} sps")
    print("   B_L T  (actual)   sigma sim   sigma pred   ratio   bias sim    bias exact")
    rows = []
    for blt in (0.02, 0.01, 0.005, 0.0025):
        k1, k2 = g.loop_gains(blt, ZETA, kd)
        h = g.loop_impulse(k1, k2, kd, 40000)
        pred = math.sqrt(g.predicted_var(R, h))
        bias = g.self_noise_bias(a, h, kd)
        m, s, slips = closed_loop(a, None, blt, nsym=200000, ppm=100.0)
        rows.append((blt, s))
        print(f"   {blt:6.4f} ({g.loop_blt(k1, k2, kd):.5f})  {s:.6f}    {pred:.6f}    {s / pred:.3f}   {m:.6f}   {bias:.6f}")
    x = np.log([r[0] for r in rows])
    yv = np.log([r[1] for r in rows])
    print(f"   log-log slope of sigma vs B_L T: {np.polyfit(x, yv, 1)[0]:.3f}"
          " (white-noise TED would give 0.5)\n")


def section_c():
    print("C. Interpolator error on the noise-free matched-filter output (alpha = 0.35)")
    a = 0.35
    rng = np.random.default_rng(5)
    nsym = 20000
    print("   (TED columns: open loop, strobes fixed at tau0 = 0.37 T: mu = 0.48 at 4 sps, 0.74 at 2 sps)")
    print("   sps  interpolator        SNR_interp (dB)   TED bias (T)    TED var / exact")
    exact_var = 2 * g.ted_var_lock_closed(a, 0.0)
    kd = kd_qpsk(a)
    for sps in (2, 4):
        y, sym, tn = g.make_signal(nsym, a, sps, None, rng, tau0=0.0)
        t = np.sort(rng.uniform(40, nsym - 40, 50000))
        n = np.arange(-20, 21)
        k = np.round(t)[:, None] + n[None, :]
        k = k.astype(int)
        exact = np.sum(sym[k] * g.rc_pulse(t[:, None] - k, a), axis=1)
        P = 1 - a / 4               # mean power per rail of the raised-cosine waveform
        for name, f in (("linear", g.interp_linear), ("parabolic a=0.5", g.interp_parabolic),
                        ("cubic Farrow", g.interp_cubic)):
            err = f(y, t * sps) - exact
            mse = np.mean(err.real ** 2 + err.imag ** 2) / 2
            yy, _, tt = g.make_signal(100060, a, sps, None, np.random.default_rng(9), tau0=TAU0)
            e = g.ted_open_loop(yy, sps, tt[20:100020] * sps, f)
            print(f"   {sps}    {name:16s}   {10 * math.log10(P / mse):7.2f}           {e.mean() / kd:+.2e}      {e.var() / exact_var:.4f}")
    print()


def section_d():
    print("D. Jitter vs Es/N0, B_L T = 0.01 (sigma in units of T)")
    blt = 0.01
    print("   alpha  Es/N0  sigma sim   sigma lin   sigma MCRB   var/MCRB (dB)   bias")
    for a in (0.2, 0.35, 0.5, 1.0):
        kd = kd_qpsk(a)
        k1, k2 = g.loop_gains(blt, ZETA, kd)
        h = g.loop_impulse(k1, k2, kd, 20000)
        for esn0 in (0, 3, 6, 10, 15, 20, 30):
            R = open_loop_acf(a, esn0)
            pred = math.sqrt(g.predicted_var(R, h))
            m, s, slips = closed_loop(a, esn0, blt)
            mc = math.sqrt(g.mcrb(blt, 10 ** (esn0 / 10), a))
            if slips:
                print(f"   {a:4.2f}   {esn0:3d}   {'--':7s}    {pred:.5f}     {mc:.5f}      {'--':>6s}      cycle slips: {slips}")
                continue
            print(f"   {a:4.2f}   {esn0:3d}   {s:.5f}    {pred:.5f}     {mc:.5f}      {10 * math.log10(s * s / mc / mc):6.2f}      {m:+.4f}")
        print()
    # alpha = 1: y_mid = (a_{k-1} + a_k)/2 exactly, so there is no self-noise, and the
    # noise samples at half-symbol spacing are correlated only at +-T/2 (rho = 1/2).
    # Collecting the coefficient of each symbol in sum_k e_k gives the per-rail DC PSD
    # Var(n_{+1/2} - n_{-1/2} + n_{-1}/2 - n_{+1}/2) = (2.5 - 1) sigma^2 = 1.5 sigma^2.
    kd = kd_qpsk(1.0)
    ratio = 2 * (2 * 1.5) / kd ** 2 * 8 * math.pi ** 2 * g.mcrb_xi_closed(1.0)
    print(f"   alpha = 1 high-SNR limit: S_e(0) = 1.5 sigma^2 per rail, var/MCRB = {10 * math.log10(ratio):.3f} dB")
    print("   (the Gardner detector reads two samples of the matched-filter output per symbol,")
    print("   not the derivative-matched filter, so it sits above the MCRB even with no self-noise)\n")


def section_e():
    print("E. Loop bandwidth for a rate-1/2 coded link near threshold (alpha = 0.35, Es/N0 = 2 dB)")
    a, esn0, target = 0.35, 2.0, 0.02
    kd = kd_qpsk(a)
    R = open_loop_acf(a, esn0, nsym=400000)

    def sig(blt, R=R):
        k1, k2 = g.loop_gains(blt, ZETA, kd)
        return math.sqrt(g.predicted_var(R, g.loop_impulse(k1, k2, kd, int(60 / blt))))

    def solve(R):
        lo, hi = 1e-5, 0.05
        for _ in range(50):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if sig(mid, R) < target else (lo, mid)
        return lo

    blt = solve(R)
    blt_white = solve(R[:1])
    mc = math.sqrt(g.mcrb(blt, 10 ** (esn0 / 10), a))
    S0 = R[0] + 2 * R[1:].sum()
    print(f"   largest B_L T for sigma <= {target} T: {blt:.5f} (MCRB at that bandwidth {mc:.4f} T)")
    print(f"   TED noise PSD at DC {S0:.3f} vs R(0) = {R[0]:.3f}: treating the TED output as white")
    print(f"   would cap the loop at B_L T = {blt_white:.5f}, {blt / blt_white:.1f}x narrower than needed")
    for sps in (4, 2):
        m, s, slips = closed_loop(a, esn0, blt, nsym=300000, ppm=100.0, sps=sps, seed=21)
        print(f"   closed loop at {sps} sps, 100 ppm clock offset: sigma = {s:.4f} T, bias {m:+.4f} T, slips {slips}")

if __name__ == "__main__":
    section_a()
    section_b()
    section_c()
    section_d()
    section_e()
