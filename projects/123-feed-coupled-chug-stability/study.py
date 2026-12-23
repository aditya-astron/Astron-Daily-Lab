# Astron Built this AP
# Project 123 | Rocket propulsion and staging | Feed-coupled chug stability of a pressure-fed engine
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""Run: python3 study.py   (about a minute)"""
import math

import numpy as np

from chug import (Engine, critical_delta, fit_mode, nyquist_count, open_loop,
                  rigid_boundary, rigid_root_lambert, rightmost, roots_in_box,
                  simulate)

# Operating point: 1.5 MPa, 5 kg/s pressure-fed engine, lumped as one
# equivalent propellant branch (mixture ratio held fixed).
PC, MDOT = 1.5e6, 5.0
LSTAR, CSTAR, GAMMA = 1.2, 1750.0, 1.2
TAU = 2.5e-3                       # combustion time lag [s]
RHO, D_LINE, A_WAVE = 900.0, 0.025, 1000.0   # propellant, line bore, wave speed
V_MAN, K_EFF = 3e-4, 1e9           # manifold volume, effective bulk modulus
DELTA_L = 0.03                     # tank outlet / valve drop over p_c

GAM = math.sqrt(GAMMA) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / (2 * (GAMMA - 1)))
THETA_G = LSTAR / (CSTAR * GAM**2)          # = L* c* / (R T), with R T = (c* Gamma)^2
A_LINE = math.pi * D_LINE**2 / 4
Z_C = A_WAVE / A_LINE * MDOT / PC
THETA_M = RHO * V_MAN / K_EFF * PC / MDOT


def engine(delta, line="rigid", length=2.0, **kw):
    e = Engine(THETA_G, TAU, delta, line, THETA_M, Z_C, length / A_WAVE, DELTA_L)
    return e.with_(**kw) if kw else e


def hz(w):
    return w / (2 * math.pi)


def fmt_root(s):
    return f"{s.real:+8.2f} {'+' if s.imag >= 0 else '-'} {abs(s.imag):7.1f}i"


def section(title):
    print(f"\n== {title} " + "=" * max(0, 70 - len(title)))


def main():
    section("Operating point")
    theta_l = Z_C * 2.0 / A_WAVE
    print(f"Gamma(1.2) = {GAM:.5f}, theta_g = L*/(c* Gamma^2) = {THETA_G*1e3:.4f} ms, "
          f"tau/theta_g = {TAU/THETA_G:.4f}")
    print(f"2 m line: z_c = {Z_C:.4f}, T = {2.0/A_WAVE*1e3:.2f} ms, theta_l = {theta_l*1e3:.3f} ms; "
          f"theta_m = {THETA_M*1e6:.2f} us")
    print(f"lumped feed resonance 1/(2 pi sqrt(theta_l theta_m)) = "
          f"{1/(2*math.pi*math.sqrt(theta_l*THETA_M)):.1f} Hz, "
          f"line half-wave a/(2l) = {A_WAVE/4:.0f} Hz")

    section("Rigid feed: critical injector drop vs time lag")
    print("  tau/theta_g   delta_crit   f_chug*theta_g   (closed form; Nyquist bisection)")
    for k in (0.25, 0.5, 1.0, TAU / THETA_G, 2.0, 4.0, 10.0, 100.0):
        dc, x = rigid_boundary(k)
        dn = critical_delta(Engine(1.0, k, 0.3), lo=0.005, step=0.01)
        print(f"  {k:10.4f}   {dc:9.5f}   {x/(2*math.pi):12.5f}       {dn:9.5f}")
    dc, x = rigid_boundary(TAU / THETA_G)
    print(f"engine: delta_crit = {dc:.4f} at {hz(x/THETA_G):.1f} Hz; "
          "delta >= 0.5 is stable for any lag")

    print("\n  delta   Lambert W0 root        Newton rightmost       nonlinear sim (sigma, w)")
    # small kick for the growing case, larger for the decaying one so the
    # tail stays well above round-off on P_c ~ 1
    for d, t_end, kick in ((0.15, 0.06, 1e-9), (0.35, 0.20, 1e-6)):
        e = engine(d)
        sl, sn = rigid_root_lambert(e), rightmost(e)
        t, x = simulate(e, t_end, 1e-5, kick=kick)
        sg, w = fit_mode(t, x, 0.3 * t_end)
        print(f"  {d:.2f}   {fmt_root(sl)}   {fmt_root(sn)}   {sg:+8.2f}, {w:7.1f}")

    section("Baseline: delta = 0.15, 2 m line")
    print("  feed          rightmost root [1/s]    f [Hz]  RHP roots  delta_crit")
    for line in ("rigid", "lumped", "distributed"):
        e = engine(0.15, line)
        s = rightmost(e)
        dc = critical_delta(e)
        print(f"  {line:12s}  {fmt_root(s)}  {hz(s.imag):7.1f}  {nyquist_count(e):6d}"
              f"     {'<0.01' if dc <= 0.0101 else f'{dc:.4f}'}")

    section("Line length sweep (delta_l = 0.03); '<0.01' = stable down to 0.01")
    print("  l [m]   lumped   distributed   critical mode [Hz]   w T / pi")
    rows = []
    for l in np.arange(0.5, 8.01, 0.5):
        out = []
        for line in ("lumped", "distributed"):
            dc = critical_delta(engine(0.15, line, l))
            out.append(dc)
        dd = out[1]
        txt = [("   <0.01" if v <= 0.0101 else f"{v:8.4f}") for v in out]
        if dd > 0.0101:
            s = rightmost(engine(dd, "distributed", l))
            mode = f"{hz(s.imag):10.1f}         {s.imag*l/A_WAVE/math.pi:6.3f}"
        else:
            mode = ""
        rows.append((l, *out))
        print(f"  {l:4.1f}  {txt[0]}   {txt[1]}       {mode}")
    worst = max(rows, key=lambda r: r[2])
    print(f"worst distributed line {worst[0]:.1f} m needs delta = {worst[2]:.4f} "
          f"(rigid {dc_rigid():.4f}); lumped is stable down to 0.01 at every length")

    section("Fixes for a 4 m line at the 0.15 design drop")
    print("  tank-end drop delta_l   delta_crit")
    for dl in (0.0, 0.03, 0.1, 0.2, 0.3, 0.4):
        dc = critical_delta(engine(0.15, "distributed", 4.0, delta_l=dl))
        print(f"  {dl:10.2f}            {'<0.01' if dc <= 0.0101 else f'{dc:.4f}'}")
    print("  manifold compliance x   delta_crit (distributed)   lumped")
    for k in (1, 10, 100, 1000):
        dd = critical_delta(engine(0.15, "distributed", 4.0, theta_m=THETA_M * k))
        dl = critical_delta(engine(0.15, "lumped", 4.0, theta_m=THETA_M * k))
        f = lambda v: "   <0.01" if v <= 0.0101 else f"{v:8.4f}"
        print(f"  {k:10d}            {f(dd)}                {f(dl)}")

    section("Passivity: delta >= 0.5 is stable for any passive feed")
    rng = np.random.default_rng(123)
    n, bad, worst_L, unstable_015 = 400, 0, 0.0, 0
    for _ in range(n):
        line = rng.choice(["lumped", "distributed"])
        e = Engine(THETA_G * rng.uniform(0.3, 3), TAU * rng.uniform(0.2, 5), 0.5, line,
                   THETA_M * 10 ** rng.uniform(-1, 3), Z_C * rng.uniform(0.2, 5),
                   rng.uniform(0.1, 8) / A_WAVE, rng.uniform(0.0, 0.3))
        w = np.linspace(0, 20 / e.theta_g, 20000)
        worst_L = max(worst_L, float(np.abs(open_loop(e, 1j * w)).max()))
        bad += nyquist_count(e) != 0
        unstable_015 += nyquist_count(e.with_(delta=0.15)) != 0
    print(f"{n} random feeds at delta = 0.5: {bad} unstable, max |L(iw)| = {worst_L:.4f}; "
          f"same feeds at 0.15: {unstable_015} unstable")

    section("Nonlinear time-domain check of the linear roots")
    print("  case                     linear root            sim sigma   sim w     err sigma  err w")
    cases = [("rigid 0.35", engine(0.35), 0.20),
             ("lumped 0.25 m 0.15", engine(0.15, "lumped", 0.25), 0.20),
             ("distrib 2 m 0.15", engine(0.15, "distributed", 2.0), 0.25),
             ("distrib 2 m 0.05", engine(0.05, "distributed", 2.0), 0.25),
             ("distrib 4 m 0.20", engine(0.20, "distributed", 4.0), 0.25)]
    for name, e, t_end in cases:
        s = rightmost(e)
        t, x = simulate(e, t_end, 1e-5, kick=1e-7)
        sg, w = fit_mode(t, x, 0.3 * t_end)
        print(f"  {name:22s} {fmt_root(s)}   {sg:+8.3f}  {w:8.2f}   {sg-s.real:+7.3f}  "
              f"{(w-s.imag)/s.imag*100:+6.3f} %")


def dc_rigid():
    return rigid_boundary(TAU / THETA_G)[0]


if __name__ == "__main__":
    main()
