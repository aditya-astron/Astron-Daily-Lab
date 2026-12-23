# Astron Built this AP
# Project 125 | Electronics and circuit analysis | Charge-pump PLL sampling limit for a frequency synthesizer
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""
Sampling limits of an S-band integer-N synthesizer loop.

1 MHz PFD, N = 2200 (2.2 GHz), Kv = 2 pi 40 MHz/V, Icp = 2 mA, third-order
passive filter designed for a 50 deg phase margin with the usual
continuous-time formulas, swept from wc = w_ref/40 to w_ref/3.
"""

import numpy as np
from scipy.optimize import brentq

from pll import (design_second, design_third, gardner_limit_wn, margin,
                 phase_step_linear, phase_step_continuous, PFDSim,
                 stability_boundary)

T = 1e-6
WI = 2 * np.pi / T
ICP, KV, N = 2e-3, 2 * np.pi * 40e6, 2200
PM = 50.0


def third(r, pm=PM):
    return design_third(r * WI, pm, ICP, KV, N, T)


def second(r, pm=PM):
    return design_second(r * WI, pm, ICP, KV, N, T)


def pm_loss_estimate(r, pm=PM):
    """Leading-order sampled phase-margin loss (deg) for the 3rd-order design.

    Aliased images of L add  sum_{k != 0} L(j k w_ref) ~ -(K tau2/tau1) pi^2 / (3 w_ref^2),
    a real negative term; with the phase peak at wc and K tau2/tau1 = wc^2 (sec + tan),
    the phase drops by  (pi^2/3) (sec pm + tan pm) sin pm (wc/w_ref)^2.
    """
    p = np.radians(pm)
    return np.degrees(np.pi**2 / 3 * (1 / np.cos(p) + np.tan(p)) * np.sin(p) * r**2)


def step_metrics(e, theta_r):
    """Overshoot (fraction of the step) and 1 % settling (cycles)."""
    over = max(0.0, -e.min() / theta_r)
    bad = np.nonzero(abs(e) > 0.01 * theta_r)[0]
    settle = bad[-1] + 1 if len(bad) else 0
    return over, settle


def discrete_pm(loop, r):
    try:
        return margin(loop.Ld, 0.2 * r * WI, 0.49999 * WI)
    except ValueError:
        return np.nan, np.nan


def main():
    print("Charge-pump PLL: 1 MHz PFD, N = 2200, Kv = 2 pi 40 MHz/V, Icp = 2 mA")
    print("Third-order passive filter designed for 50 deg PM (continuous model)\n")

    print("1. Continuous design vs exact sampled loop")
    print(" wc/wref    R [ohm]  C1 [pF]  C2 [pF]  wc_d/wc  PM_d [deg]  loss  est.  "
          "wcT/2   rho   over_c over_d  ts_c ts_d")
    rows = [1 / 40, 1 / 20, 1 / 10, 1 / 8, 1 / 6, 1 / 5, 1 / 4]
    for r in rows:
        L = third(r)
        wcd, pmd = discrete_pm(L, r)
        th = 1e-3
        n = 400
        oc, tc = step_metrics(phase_step_continuous(L, th, n), th)
        od, td = step_metrics(phase_step_linear(L, th, n), th)
        p = L.parts
        print(f" 1/{1/r:<5.0f} {p['R']:9.0f} {p['C1']*1e12:8.2f} {p['C2']*1e12:8.1f}"
              f"  {wcd/(r*WI):6.3f}  {pmd:9.2f}  {PM-pmd:5.2f} {pm_loss_estimate(r):5.2f}"
              f" {np.degrees(r*np.pi):6.1f}  {L.spectral_radius():5.3f}"
              f"  {oc:5.3f}  {od:5.3f}  {tc:4d} {td:4d}")
    print("   (loss = 50 - PM_d; est. = (pi^2/3)(sec+tan) sin PM (wc/wref)^2;"
          " wcT/2 = half-sample-delay rule;\n    over/ts = phase-step overshoot and"
          " 1 % settling in reference cycles, continuous vs sampled)\n")

    print("2. Stability boundary wc/wref (spectral radius = 1)")
    print("  PM [deg]  3rd order  2nd order  Gardner (2nd)")
    for pm in [30, 40, 50, 60, 70]:
        b3 = stability_boundary(lambda r: third(r, pm), 0.05, 0.49)
        b2 = stability_boundary(lambda r: second(r, pm), 0.05, 0.99)
        # Gardner: wn^2 = K and tau2 = tan(pm)/wc; solve for wc at the limit
        def g(r):
            L = second(r, pm)
            K = KV * ICP / (2 * np.pi * N * L.parts['C'])
            return np.sqrt(K) - gardner_limit_wn(T, L.parts['tau2'])
        bg = brentq(g, 0.05, 0.99, xtol=1e-14)
        print(f"  {pm:6.0f}    {b3:8.5f}   {b2:8.5f}   {bg:8.5f}")
    print()

    print("3. Pre-distorted design: continuous PM needed for 50 deg sampled PM")
    print(" wc/wref  design PM  rho    over_d  ts_d")
    for r in [1 / 10, 1 / 8, 1 / 6, 1 / 5]:
        f = lambda pm: discrete_pm(third(r, pm), r)[1] - PM
        try:
            pmc = brentq(f, PM, 80.0, xtol=1e-9)
        except ValueError:
            print(f" 1/{1/r:<5.0f}  not reachable below 80 deg")
            continue
        L = third(r, pmc)
        od, td = step_metrics(phase_step_linear(L, 1e-3, 400), 1e-3)
        print(f" 1/{1/r:<5.0f} {pmc:8.2f}  {L.spectral_radius():5.3f}  {od:5.3f}  {td:4d}")
    print()

    print("4. Event-driven PFD simulation vs sampled and continuous models")
    L = third(1 / 10)
    sim = PFDSim(L)
    for th in [1e-1, 1e-2, 1e-3]:
        es = sim.run(th, 40)
        el = phase_step_linear(L, th, 40)
        ec = phase_step_continuous(L, th, 40)
        print(f"  wc = wref/10, step {th:.0e} rad: max|sim - sampled| / step = "
              f"{np.max(abs(es-el))/th:.2e},  max|sim - continuous| / step = "
              f"{np.max(abs(es-ec))/th:.3f}")
    b3 = stability_boundary(third, 0.05, 0.49)
    for f in [0.97, 1.03]:
        L = third(b3 * f)
        es = PFDSim(L).run(1e-7, 60)
        k = np.arange(20, 60)
        rate = np.exp(np.polyfit(k, np.log(abs(es[k])), 1)[0])
        print(f"  wc = {f:.2f} x boundary ({b3*f:.4f} wref): simulated growth "
              f"{rate:.4f}/cycle, spectral radius {L.spectral_radius():.4f}")
    print()

    print("5. Second-order R-C filter: the impulse model does not hold")
    print("   UP pulse width / lag = 1/(1+a), a = 2 pi (wc/wref) sin PM; DN width = lag")
    print(" wc/wref    a    UP sim  1/(1+a)  DN sim   rho_imp  sim decay  "
          "ts_imp ts_sim ts_cont")
    for r in [1 / 40, 1 / 20, 1 / 10, 1 / 6.67, 1 / 5]:
        L = second(r)
        a = 2 * np.pi * r * np.sin(np.radians(PM))
        sim = PFDSim(L)
        up = sim.run(1e-6, 1)[0] / 1e-6
        dn = sim.run(-1e-6, 1)[0] / -1e-6
        e = sim.run(1e-2, 200) / 1e-2
        k = np.nonzero(abs(e) > 1e-7)[0]
        k = k[k >= 5]
        rate = np.exp(np.polyfit(k, np.log(abs(e[k])), 1)[0])
        _, ti = step_metrics(phase_step_linear(L, 1.0, 400), 1.0)
        _, ts = step_metrics(e, 1.0)
        _, tc = step_metrics(phase_step_continuous(L, 1.0, 400), 1.0)
        print(f" 1/{1/r:<5.4g} {a:5.3f}  {up:6.4f}  {1/(1+a):6.4f}  {dn:6.4f}"
              f"   {L.spectral_radius():6.4f}   {rate:6.4f}    {ti:4d}  {ts:4d}  {tc:4d}")
    ra = 1 / (2 * np.pi * np.sin(np.radians(PM)))
    print(f"   a = 1 at wc/wref = {ra:.4f}: beyond it a DN pulse drives the VCO"
          " below zero frequency,\n   so Gardner's 0.2503 limit is outside the"
          " physical range of this filter.")


if __name__ == "__main__":
    main()
