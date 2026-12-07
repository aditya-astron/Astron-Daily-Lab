# Astron Built this AP
# Project 086 | Electronics and circuit analysis | Photodiode transimpedance amplifier: bandwidth, stability and noise
# Author: Aditya (aditya-astron)
# Date: 2026-12-07 IST
"""TIA study for a 25 Mbit/s 1550 nm OOK receiver: design each input stage
for a Butterworth response at f3 = 0.7 x bit rate, cross-check the closed
forms against an independent nodal solver, a Lyapunov H2 norm and brute
quadrature, then see which stage wins as the bit rate changes."""
import numpy as np
from tia import (AMPS, Photodiode, c_in, second_order, f3db, design, noise_terms,
                 noise_lyapunov, noise_quadrature, nodal_tia, nodal_f3, nodal_peaking_db,
                 zt, step_overshoot, overshoot, q_for_ber, receiver, butterworth_design)

PD = Photodiode()
BITRATE = 25e6
F3 = 0.7 * BITRATE
CF_MIN = 0.10e-12    # shunt capacitance of an 0402 thin-film resistor


def header(t):
    print("\n" + t + "\n" + "-" * len(t))


def main():
    print(f"Photodiode Cd {PD.cd*1e12:.1f} pF + pcb {PD.c_pcb*1e12:.1f} pF, "
          f"R {PD.resp} A/W, Id {PD.i_dark*1e9:.0f} nA, T 300 K")
    print(f"Target: {BITRATE/1e6:.0f} Mbit/s NRZ, f3 = {F3/1e6:.2f} MHz, BER 1e-9 "
          f"(Q = {q_for_ber(1e-9):.4f})")

    header("1. Butterworth design per input stage (A = wt/s model)")
    print(f"{'stage':16s} {'GBW':>8s} {'Cin':>7s} {'Rf':>9s} {'Cf':>8s} {'zeta':>6s} "
          f"{'f3':>7s} {'Cf>=0.1p?':>9s}")
    for a in AMPS:
        cin = c_in(a, PD)
        rf, cf = butterworth_design(F3, a.wt, cin)
        w0, z = second_order(rf, cf, cin, a.wt)
        print(f"{a.name:16s} {a.gbw/1e6:6.0f}M {cin*1e12:5.2f}p {rf/1e3:7.2f}k "
              f"{cf*1e15:6.1f}f {z:6.4f} {f3db(w0, z)/1e6:6.3f}M {'yes' if cf >= CF_MIN else 'NO':>9s}")

    header("2. Noise budget at 25 Mbit/s (input-referred, nA rms), Cf >= 0.10 pF enforced")
    keys = ["op-amp in", "Rf thermal", "dark shot", "en / Rf", "en w CT", "total"]
    print(f"{'stage':16s} {'Rf':>8s} {'Cf':>7s} {'zeta':>6s}" + "".join(f"{k:>11s}" for k in keys)
          + f" {'sens dBm':>9s}")
    for a in AMPS:
        r = receiver(BITRATE, a, PD, cf_min=CF_MIN)
        n = r["noise"]
        print(f"{a.name:16s} {r['rf']/1e3:6.2f}k {r['cf']*1e15:5.0f}f {r['zeta']:6.3f}"
              + "".join(f"{n[k]*1e9:11.3f}" for k in keys) + f" {r['sens']:9.2f}"
              + ("  (Cf floored)" if r["floored"] else ""))

    header("3. Cross-checks of the closed forms")
    for a in AMPS:
        rf, cf, _ = design(F3, a, PD, CF_MIN)
        cin = c_in(a, PD)
        f = np.logspace(4, 9.5, 400)
        h_cf = zt(f, rf, cf, cin, a.wt)
        h_mna = nodal_tia(f, rf, cf, a, PD, ideal=True)
        e_rel = np.max(np.abs(h_mna / h_cf - 1))
        # en path: output / en should equal Zt (1/Rf + s CT) up to sign
        g_en = nodal_tia(f, rf, cf, a, PD, ideal=True, source="en")
        g_pred = -h_cf * (1 / rf + 2j * np.pi * f * (cin + cf))
        e_en = np.max(np.abs(g_en / g_pred - 1))
        tot = noise_terms(rf, cf, a, PD)["total"]
        ly = noise_lyapunov(rf, cf, a, PD)
        qu = noise_quadrature(rf, cf, a, PD)
        print(f"{a.name:16s} nodal Zt err {e_rel:.1e}, en-path identity err {e_en:.1e}, "
              f"noise closed {tot*1e9:.4f} nA, Lyapunov {ly/tot-1:+.1e}, quadrature {qu/tot-1:+.1e}")
    a = AMPS[1]
    rf, cf = butterworth_design(F3, a.wt, c_in(a, PD))
    print(f"Butterworth step overshoot (JFET design): {step_overshoot(rf, cf, a, PD)*100:.4f} % "
          f"vs exp(-pi) = {overshoot(1/np.sqrt(2))*100:.4f} %")

    header("4. Realistic op-amp (A0 = 1e5, second pole) vs the A = wt/s design")
    print(f"{'stage':16s} {'f2':>7s} {'f3 ideal':>9s} {'f3 nodal':>9s} {'peak ideal':>10s} {'peak nodal':>10s}")
    for a in AMPS:
        rf, cf, _ = design(F3, a, PD, CF_MIN)
        print(f"{a.name:16s} {a.f2/1e6:5.0f}M {nodal_f3(rf, cf, a, PD, True)/1e6:8.3f}M "
              f"{nodal_f3(rf, cf, a, PD)/1e6:8.3f}M {nodal_peaking_db(rf, cf, a, PD, True):9.3f}dB "
              f"{nodal_peaking_db(rf, cf, a, PD):9.3f}dB")

    header("5. What the Cf floor costs: JFET stage, Butterworth Cf vs 0.10 pF resistor")
    a = AMPS[1]
    for br in (1e6, 3e6, 10e6):
        r0 = receiver(br, a, PD, cf_min=0.0)
        r1 = receiver(br, a, PD, cf_min=CF_MIN)
        print(f"{br/1e6:4.0f} Mbit/s: ideal Rf {r0['rf']/1e3:7.2f}k Cf {r0['cf']*1e15:5.1f}f "
              f"{r0['sens']:7.2f} dBm | floored Rf {r1['rf']/1e3:7.2f}k zeta {r1['zeta']:.3f} "
              f"{r1['sens']:7.2f} dBm ({r1['sens']-r0['sens']:+.2f} dB)")

    header("6. Sensitivity (dBm, BER 1e-9) vs bit rate, Cf >= 0.10 pF")
    print("* = design not realisable: with A0 and the second pole the nodal f3 misses")
    print("    the target by > 5 % or peaks > 1 dB")
    rates = [1e6, 3e6, 10e6, 25e6, 50e6, 100e6, 200e6]
    print(f"{'Mbit/s':>8s}" + "".join(f"{a.name:>17s}" for a in AMPS) + "   best (valid)")
    worst_shot = 0.0
    for br in rates:
        s, ok = [], []
        for a in AMPS:
            r = receiver(br, a, PD, cf_min=CF_MIN)
            f3n = nodal_f3(r["rf"], r["cf"], a, PD)
            pk = nodal_peaking_db(r["rf"], r["cf"], a, PD)
            ok.append(abs(f3n / r["f3"] - 1) < 0.05 and pk < 1.0)
            s.append(r["sens"])
            # signal shot noise on a '1' (I1 = 2 R Pavg) relative to circuit noise
            n = r["noise"]
            bw = n["Rf thermal"] ** 2 / (4 * 1.380649e-23 * 300 / r["rf"])
            i1 = 2 * PD.resp * 1e-3 * 10 ** (r["sens"] / 10)
            worst_shot = max(worst_shot, np.sqrt(2 * 1.602176634e-19 * i1 * bw) / n["total"])
        valid = [i for i in range(len(AMPS)) if ok[i]]
        best = min(valid, key=lambda i: s[i])
        print(f"{br/1e6:8.0f}" + "".join(f"{v:16.2f}{' ' if g else '*'}" for v, g in zip(s, ok))
              + "   " + AMPS[best].name)
    print(f"signal shot noise on a '1' at sensitivity is at most {worst_shot*100:.1f} % of the circuit "
          f"noise (rms): a {10*np.log10(np.sqrt(1+worst_shot**2)):.3f} dB penalty, so the "
          "thermal-limited formula holds")

    # crossover between bipolar (in-limited) and JFET (en w CT-limited)
    from scipy.optimize import brentq
    d = lambda lbr: (receiver(10**lbr, AMPS[0], PD, cf_min=CF_MIN)["sens"]
                     - receiver(10**lbr, AMPS[1], PD, cf_min=CF_MIN)["sens"])
    x = brentq(d, 6, 8.5)
    print(f"bipolar/JFET crossover: {10**x/1e6:.2f} Mbit/s")
    d2 = lambda lbr: (receiver(10**lbr, AMPS[0], PD, cf_min=CF_MIN)["sens"]
                      - receiver(10**lbr, AMPS[2], PD, cf_min=CF_MIN)["sens"])
    print(f"bipolar/CMOS crossover: {10**brentq(d2, 6, 7.5)/1e6:.2f} Mbit/s")


if __name__ == "__main__":
    main()
