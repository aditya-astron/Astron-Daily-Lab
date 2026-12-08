# Astron Built this AP
# Project 089 | Embedded firmware / Signal processing | Fixed-point elliptic IIR cascade for a 16-bit MCU
# Author: Aditya (aditya-astron)
# Date: 2026-12-08 IST
"""Take an 8th-order elliptic anti-alias filter for a 1 kHz gyro channel down
to Q15 firmware and check every fixed-point decision against a bit-exact
simulation: section order, scaling norm, coefficient word length, rounding
mode and zero-input limit cycles."""
import numpy as np
from scipy import signal

import iir_fixed as fx


def db10(v):
    return 10 * np.log10(v)


def main():
    rng = np.random.default_rng(89)
    lsb_var = fx.Q15 ** 2 / 12

    sos = fx.design()
    print("== Design: elliptic low-pass, fs %.0f Hz, pass %.0f Hz / %.1f dB, stop %.0f Hz / %.0f dB"
          % (fx.FS, fx.F_PASS, fx.RP_DB, fx.F_STOP, fx.RS_DB))
    print("order %d (%d biquads, scipy pairing)" % (2 * len(sos), len(sos)))
    print(" sec   pole r    f0 [Hz]    Q")
    for k, (r, f0, q) in enumerate(fx.pole_table(sos)):
        print(" %d    %.6f  %7.3f   %6.2f" % (k, r, f0, q))

    # ---- noise-gain machinery cross-check on the sharpest section
    a = sos[3, 3:]
    cf = fx.l2sq_allpole_closed_form(a[1], a[2])
    ly = fx.l2sq([(np.array([1.0, 0, 0]), a)])
    h = fx.impulse([(np.array([1.0, 0, 0]), a)], 20000)
    print("\n== ||1/A||^2 of section 3: closed form %.10f, Lyapunov %.10f, impulse sum %.10f"
          % (cf, ly, (h ** 2).sum()))

    # ---- section ordering under L-infinity scaling
    rows = sorted(fx.ordering_study(sos), key=lambda r: r[1])
    default = [r for r in rows if r[0] == (0, 1, 2, 3)][0]
    print("\n== Section ordering (Linf scaling, Q14 coefficients): output noise re q^2/12")
    print("best    %s  %+.2f dB" % (rows[0][0], db10(rows[0][1] / lsb_var)))
    print("scipy   %s  %+.2f dB" % (default[0], db10(default[1] / lsb_var)))
    print("worst   %s  %+.2f dB" % (rows[-1][0], db10(rows[-1][1] / lsb_var)))
    print("spread over all %d orders: %.2f dB" % (len(rows), db10(rows[-1][1] / rows[0][1])))
    best = list(rows[0][0])

    sos_inf = fx.scale(sos[best], "linf")
    sos_l1 = fx.scale(sos[best], "l1")
    out = {}
    for name, s in (("linf", sos_inf), ("l1", sos_l1)):
        f = fx.coef_frac_bits(s)
        si, sq = fx.quantize(s, f)
        gain = fx.linf(fx.as_sections(sq))
        var = fx.predicted_noise_var(sq)
        snr = db10(0.5 * gain ** 2 / var)
        out[name] = (f, si, sq, gain, var, snr)
        print("%-4s scaling: coef Q%d, overall peak gain %.4f, noise %+.2f dB, full-scale sine SNR %.2f dB"
              % (name, f, gain, db10(var / lsb_var), snr))
    print("L1 scaling costs %.2f dB of SNR for guaranteed no-overflow"
          % (out["linf"][5] - out["l1"][5]))

    # ---- bit-exact simulation vs. prediction
    f, si, sq, gain, var, _ = out["linf"]
    n = 200_000
    x = fx.to_q15(0.3 * rng.standard_normal(n).clip(-3, 3))
    y, sat = fx.df1_cascade_fixed(x, si, f)
    yref = signal.sosfilt(sq, x * fx.Q15)
    err = (y * fx.Q15 - yref)[5000:]
    print("\n== Bit-exact DF1 cascade, %d samples of Gaussian input" % n)
    print("predicted noise var %.4e, measured %.4e (ratio %.3f), mean %.2e LSB, saturations %d"
          % (var, err.var(), err.var() / var, err.mean() / fx.Q15, sat))

    for mode in ("floor", "magnitude"):
        yq, _ = fx.df1_cascade_fixed(x[:50_000], si, f, mode)
        e = (yq * fx.Q15 - yref[:50_000])[5000:]
        print("  %-9s quantizer: mean %+.2f LSB, var %.2f x the rounding prediction"
              % (mode, e.mean() / fx.Q15, e.var() / var))

    # Overflow: a full-scale tone at the cascade's peak frequency, then the
    # worst-case bounded input x[n] = sign(h[N-n]) aimed at each section output.
    _, H = signal.sosfreqz(sq, worN=fx.GRID, fs=fx.FS)
    fpk = fx.GRID[np.argmax(np.abs(H))]
    t = np.arange(20000)
    ramp = np.minimum(1.0, t / 2000.0)
    tone = 0.999 * np.sin(2 * np.pi * fpk / fx.FS * t)
    _, sat_ramp = fx.df1_cascade_fixed(fx.to_q15(ramp * tone), si, f)
    _, sat_step = fx.df1_cascade_fixed(fx.to_q15(tone), si, f)
    print("\n== Overflow checks (section-output target %.2f)" % fx.HEADROOM)
    print("0.999 FS tone at the peak %.3f Hz: ramped on %d saturations, switched on abruptly %d"
          % (fpk, sat_ramp, sat_step))
    for name in ("linf", "l1"):
        fq, siq, sqq = out[name][:3]
        secs = fx.as_sections(sqq)
        total, worst = 0, 0.0
        for k in range(len(secs)):
            hk = fx.impulse(secs[:k + 1], fx.impulse_length(secs[:k + 1]))
            worst = max(worst, np.abs(hk).sum())
            xw = fx.to_q15(0.999 * np.sign(hk[::-1]))
            total += fx.df1_cascade_fixed(np.r_[xw, np.zeros(200, np.int64)], siq, fq)[1]
        print("%-4s scaling: worst section L1 gain %.3f; sign-matched worst-case inputs -> %d saturations"
              % (name, worst, total))

    # ---- coefficient quantization: cascade vs. one 8th-order direct form
    b, a = signal.sos2tf(sos)
    p, S = fx.pole_sensitivity(a)
    da = np.zeros_like(a)
    da[4] = 1e-9
    i = np.argmax(np.abs(p))
    dp_pred = S[i, 3] * 1e-9
    p2 = np.roots(a + da)
    dp_true = p2[np.argmin(np.abs(p2 - p[i]))] - p[i]
    print("\n== Coefficient sensitivity")
    print("direct form |a_k| max %.2f -> %d integer bits; first-order dp vs exact for da_4 = 1e-9: %.4e vs %.4e"
          % (np.abs(a).max(), fx.int_bits_needed(a), abs(dp_pred), abs(dp_true)))
    print("max |dp/da| direct form %.3e, max over biquads %.3e"
          % (np.abs(S).max(), max(np.abs(fx.pole_sensitivity(s[3:])[1]).max() for s in sos)))
    fmin_c = fx.min_frac_bits_sos(sos_inf)
    fmin_d = fx.min_frac_bits_direct(b, a)
    print("min fractional bits to keep spec (ripple <= 0.15 dB, atten >= 59.5 dB):")
    print("  biquad cascade: F = %d -> %d-bit words" % (fmin_c, fmin_c + 1 + fx.int_bits_needed(sos_inf)))
    print("  direct form   : F = %d -> %d-bit words" % (fmin_d, fmin_d + 1 + fx.int_bits_needed(a)))
    fdf = 15 - fx.int_bits_needed(a)
    rq = abs(np.roots(fx.quantize(a, fdf)[1])).max()
    print("  direct form in 16 bits (Q%d): max pole radius %.4f -> %s"
          % (fdf, rq, "UNSTABLE" if rq >= 1 else "stable"))
    rip, att, rmax = fx.spec_metrics(sq)
    print("  shipped Q%d cascade: ripple %.4f dB, atten %.2f dB, max pole radius %.6f" % (f, rip, att, rmax))

    # ---- zero-input limit cycles of the sharpest section
    k3 = best.index(3)
    a1i, a2i = int(si[k3, 4]), int(si[k3, 5])
    a1q, a2q = a1i / 2.0 ** f, a2i / 2.0 ** f
    print("\n== Zero-input limit cycles, section 3 (a1 = %d, a2 = %d in Q%d)" % (a1i, a2i, f))
    print("Jackson effective-value estimate 0.5/(1-a2) = %.1f LSB" % (0.5 / (1 - a2q)))
    for mode, emax in (("round", 0.5), ("floor", 1.0), ("magnitude", 1.0)):
        bound = fx.limit_cycle_bound(a1q, a2q, emax)
        amp, cycles = fx.zero_input_cycles(a1i, a2i, f, mode, int(np.ceil(bound)))
        periods = sorted({len(c) for c in cycles})
        print("%-9s: L1 bound %.1f LSB, exhaustive max %d LSB over %d nonzero cycles, periods %s"
              % (mode, bound, amp, len(cycles), periods[:6] + (["..."] if len(periods) > 6 else [])))


if __name__ == "__main__":
    main()
