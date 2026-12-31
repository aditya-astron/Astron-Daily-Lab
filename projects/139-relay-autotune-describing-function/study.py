# Astron Built this AP
# Project 139 | PID and control systems | Relay autotuning: exact limit cycle vs describing function
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Run: python3 study.py
#
# Case: propellant feed-line heater. A 10 W heater tape on a hydrazine line is
# driven by an on/off thermostat around a 5 W bias, which is exactly a relay
# of amplitude d = 5 W. The thermostat point sits downstream of the tape, so
# the line looks like a wall lag (900 s), a sensor/clamp lag (150 s) and 60 s
# of conduction dead time. Gain 2.4 K/W.

import numpy as np

import relay as R

K, T1, T2, L = 2.4, 900.0, 150.0, 60.0
D = 5.0
EPS = 0.10     # thermostat hysteresis, K


def pct(x, ref):
    return 100.0 * (x / ref - 1.0)


def section(title):
    print()
    print(title)
    print("-" * len(title))


def main():
    p = R.Plant(K, T1, T2, L)
    wu, Ku = p.ultimate()
    Tu = 2 * np.pi / wu

    section("1. Feed-line heater: exact relay cycle and cross-checks")
    print(f"plant {K} K/W, T1 {T1:.0f} s, T2 {T2:.0f} s, L {L:.0f} s, relay +/-{D} W")
    print(f"true ultimate point: wu = {wu:.6e} rad/s (Tu = {Tu:.2f} s), Ku = {Ku:.4f} W/K")
    for eps in (0.0, EPS):
        h, a, cyc = R.relay_cycle(p, D, eps)
        hs, as_, _ = R.simulate_relay(p, D, eps, n_switch=80)
        wt = R.tsypkin_frequency(p, D, eps, 0.8 * np.pi / h, 1.2 * np.pi / h)
        print(f"eps = {eps:.2f} K: period {2*h:.4f} s, amplitude {a:.5f} K")
        print(f"   event-driven sim from rest: dh = {abs(hs-h)/h:.1e} (rel), da = {abs(as_-a)/a:.1e} (rel)")
        print(f"   Tsypkin series frequency:   dw = {abs(wt-np.pi/h)/(np.pi/h):.1e} (rel)")
        Kdf = 4 * D / (np.pi * a)
        if eps == 0.0:
            print(f"   DF reading: Ku = {Kdf:.4f} ({pct(Kdf, Ku):+.2f} %), "
                  f"wu = {np.pi/h:.6e} ({pct(np.pi/h, wu):+.2f} %)")
        else:
            psi = np.degrees(np.arcsin(eps / a))
            Gt = p.G(np.pi / h)
            Gdf = -(np.pi / (4 * D)) * (np.sqrt(a * a - eps * eps) + 1j * eps)
            print(f"   DF point at phase -180 + {psi:.2f} deg: |G| {abs(Gdf):.5f} vs true "
                  f"{abs(Gt):.5f} ({pct(abs(Gdf), abs(Gt)):+.2f} %), true phase "
                  f"{np.degrees(p.phase(np.pi / h)):.2f} deg")
            print(f"   reading it as the ultimate point: Ku {Kdf:.4f} ({pct(Kdf, Ku):+.2f} %), "
                  f"wu ({pct(np.pi/h, wu):+.2f} %)")

    section("2. Describing-function error vs normalised dead time (eps = 0)")
    print("FOPDT limits by hand: L/T -> 0 gives Ku_df/Ku = 8/pi^2 = "
          f"{8/np.pi**2:.4f}; L/T -> inf gives 4/pi = {4/np.pi:.4f}")
    print(f"{'L/T1':>7} | {'FOPDT Ku':>9} {'wu':>7} | {'T2=T1/5 Ku':>10} {'wu':>7} | "
          f"{'T2=T1 Ku':>9} {'wu':>7}   (DF error, %)")
    for r in (0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 20.0):
        row = []
        for t2 in (0.0, 0.2, 1.0):
            q = R.Plant(1.0, 1.0, t2, r)
            w0, K0 = q.ultimate()
            hh, aa, _ = R.relay_cycle(q, 1.0, 0.0)
            row += [pct(4 / (np.pi * aa), K0), pct(np.pi / hh, w0)]
        print(f"{r:7.2f} | {row[0]:+9.2f} {row[1]:+7.2f} | {row[2]:+10.2f} {row[3]:+7.2f} | "
              f"{row[4]:+9.2f} {row[5]:+7.2f}")
    # zero crossing of the FOPDT Ku error
    from scipy.optimize import brentq

    def kerr(r):
        q = R.Plant(1.0, 1.0, 0.0, r)
        hh, aa = R.fopdt_cycle(1.0, 1.0, r, 1.0)
        return 4 / (np.pi * aa) / q.ultimate()[1] - 1
    r0 = brentq(kerr, 0.1, 5.0, xtol=1e-12)
    print(f"FOPDT Ku reading is exact at L/T = {r0:.4f} and crosses from low to high there")

    section("3. Hysteresis sweep: which Nyquist point does the relay find?")
    print(f"{'eps K':>6} {'eps/a':>6} | {'w rad/s':>10} | {'DF |G|':>8} {'true |G|':>8} "
          f"{'err %':>6} | {'DF ph':>8} {'true ph':>8}")
    for eps in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8):
        h, a, _ = R.relay_cycle(p, D, eps)
        w = np.pi / h
        Gdf = -(np.pi / (4 * D)) * (np.sqrt(a * a - eps * eps) + 1j * eps)
        Gt = p.G(w)
        ph_df = -180.0 + np.degrees(np.arcsin(eps / a))
        print(f"{eps:6.2f} {eps/a:6.3f} | {w:10.4e} | {abs(Gdf):8.5f} {abs(Gt):8.5f} "
              f"{pct(abs(Gdf), abs(Gt)):+6.2f} | {ph_df:8.2f} {np.degrees(p.phase(w)):8.2f}")

    section("4. Tuning the heater loop from the relay test (evaluated on the true plant)")
    h0, a0, _ = R.relay_cycle(p, D, 0.0)
    pts = {"true point": (Ku, wu), "DF, eps=0": (4 * D / (np.pi * a0), np.pi / h0)}
    rules = {"ZN PID": R.zn_pid, "Tyreus-Luyben PI": R.tyreus_luyben_pi,
             "PM 45, ideal-PID rule": lambda k, w: R.pm_pid(k, w, 45.0),
             "PM 45, N=10 exact": lambda k, w: R.pm_pid(k, w, 45.0, N=10.0)}
    print("set-point 1 K at t = 0, 1 W load step at 15 Tu, derivative filter N = 10")
    print(f"{'rule':>20} {'from':>11} | {'Kp':>7} {'Ti s':>7} {'Td s':>6} | {'PM deg':>6} "
          f"{'GM dB':>6} {'Ms':>5} | {'OS %':>5} {'IAE load':>8}")
    for rn, rule in rules.items():
        for pn, (k, w) in pts.items():
            Kp, Ti, Td = rule(k, w)
            pm, gm, ms, _ = R.margins(p, Kp, Ti, Td, N=10.0)
            _, _, _, _, iae_ld, os_ = R.simulate_pid(p, Kp, Ti, Td, N=10.0)
            print(f"{rn:>20} {pn:>11} | {Kp:7.3f} {Ti:7.1f} {Td:6.1f} | {pm:6.2f} {gm:6.2f} "
                  f"{ms:5.2f} | {100*os_:5.1f} {iae_ld:8.1f}")
    Kp, Ti, Td = R.pm_pid(Ku, wu, 45.0, N=10.0)
    print(f"check, N=10 PM 45 rule from the true point: PM = "
          f"{R.margins(p, Kp, Ti, Td, N=10.0)[0]:.6f} deg")

    section("5. PM 45 design (N = 10) from the eps = 0 relay reading across plants")
    print("achieved worst-crossing PM deg / Ms on the true plant; the same design from")
    print("the true ultimate point gives PM 45.00 by construction (its Ms in brackets)")
    print(f"{'L/T1':>6} | {'T2 = T1/5':>20} | {'T2 = T1':>20}")
    for r in (0.01, 0.03, 0.1, 0.2, 0.3, 0.5):
        cells = []
        for t2 in (0.2, 1.0):
            q = R.Plant(1.0, 1.0, t2, r)
            w0, K0 = q.ultimate()
            hh, aa, _ = R.relay_cycle(q, 1.0, 0.0)
            Kp, Ti, Td = R.pm_pid(4 / (np.pi * aa), np.pi / hh, 45.0, N=10.0)
            pm, gm, ms, _ = R.margins(q, Kp, Ti, Td, N=10.0)
            ms0 = R.margins(q, *R.pm_pid(K0, w0, 45.0, N=10.0), N=10.0)[2]
            cells.append(f"{pm:6.2f} / {ms:4.2f} ({ms0:4.2f})")
        print(f"{r:6.2f} | " + " | ".join(cells))
    q = R.Plant(1.0, 1.0, 0.0, 0.1)
    w0, K0 = q.ultimate()
    _, gm0, ms0, _ = R.margins(q, *R.pm_pid(K0, w0, 45.0, N=10.0), N=10.0)
    print(f"FOPDT left out: at L/T = 0.1 the true-point design already has GM {gm0:.2f} dB and")
    print(f"Ms {ms0:.1f}: a filtered derivative on a first-order lag keeps the loop gain near")
    print("Kp N K / (T w) well past crossover, where the delay wraps the phase")


if __name__ == "__main__":
    main()
