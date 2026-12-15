# Astron Built this AP
# Project 107 | Attitude control | Propellant slosh vs attitude control: pendulum model, stability map, damping and notch design
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
"""
Upper stage in a 30 kN burn with one 2 m diameter LOX tank, gimballed engine
4 m aft of the vehicle CG, PD attitude loop through a 50 ms gimbal actuator.

1. Tank: slosh modes over the burn.
2. Where can the slosh mass sit? Slosh-mode damping vs station, band edges.
3. How much liquid damping does the band need?
4. Nonlinear check of the linear growth and decay rates.
5. Over the burn: frequency drift, baffles vs a fixed notch.
"""
import numpy as np
from scipy.optimize import brentq
from slosh import (slosh_modes, Vehicle, Controller, closed_loop, plant_ss,
                   slosh_root, damping_ratio, required_zeta, simulate,
                   envelope_rate)

R, RHO = 1.0, 1141.0          # tank radius m, LOX density kg/m^3
F = 30e3                      # thrust N
DRY = 2000.0                  # dry stage mass kg
I_RIGID = 8000.0              # pitch inertia of the rigid part kg m^2
XE = -4.0                     # gimbal station from vehicle CG m
TAU = 0.05                    # gimbal actuator lag s
H_NOM = 1.0                   # liquid depth at the analysis point m
FILLS = np.array([2.0, 1.75, 1.5, 1.25, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2])
FINE = np.linspace(2.0, 0.2, 61)


def vehicle(h, xm, zeta=0.0):
    _, frac, L = slosh_modes(R, h)
    ml = RHO * np.pi * R**2 * h
    m = frac[0] * ml
    v = Vehicle(DRY + ml - m, I_RIGID, m, L[0], xm, XE, F)
    v.c = v.damper_for_zeta(zeta)
    return v


def open_loop_slosh_w(v):
    lam = np.linalg.eigvals(plant_ss(v)[0])
    return np.max(np.abs(lam.imag))


def loop_gain(v, ctl, w):
    """Loop transfer broken at the gimbal command, negative-feedback sign."""
    A, B, Ct, Cd = plant_ss(v)
    Ac, Bc, Cc = ctl.ss()
    out = np.empty(len(w), complex)
    for i, wi in enumerate(w):
        s = 1j * wi
        x = np.linalg.solve(s * np.eye(4) - A, B)
        y = np.array([Ct @ x, Cd @ x])
        out[i] = -(Cc @ np.linalg.solve(s * np.eye(Ac.shape[0]) - Ac, Bc @ y))[0]
    return out


def phase_margin(v, ctl):
    w = np.logspace(-2, 1.5, 40000)
    G = loop_gain(v, ctl, w)
    g = np.abs(G)
    i = np.where((g[:-1] >= 1) & (g[1:] < 1))[0][0]
    return w[i], 180.0 + np.degrees(np.angle(G[i]))


def max_real(v, ctl):
    return np.max(np.linalg.eigvals(closed_loop(v, ctl)).real)


def section1():
    print("1. Tank slosh modes (R = 1 m, LOX) over the burn")
    print("   h m  liquid kg  m1/mliq  m2/mliq  m3/mliq    L1 m  a m/s^2  w1 rad/s  f1 Hz")
    for h in FILLS:
        xi, frac, L = slosh_modes(R, h)
        ml = RHO * np.pi * R**2 * h
        a = F / (DRY + ml)
        w = np.sqrt(a / L[0])
        print(f"  {h:4.2f}  {ml:9.0f}  {frac[0]:7.4f}  {frac[1]:7.4f}  {frac[2]:7.4f}"
              f"  {L[0]:6.3f}  {a:7.3f}  {w:8.3f}  {w/2/np.pi:5.3f}")
    print(f"   xi_1..3 = {', '.join(f'{x:.4f}' for x in xi)}; modes 2+ carry"
          " under 7 % of the slosh mass, so one pendulum is kept.\n")


def section2():
    v0 = vehicle(H_NOM, 0.0)
    print(f"2. Slosh-mode damping ratio vs slosh-mass station (h = {H_NOM} m,"
          f" m = {v0.m:.0f} kg, M = {v0.M:.0f} kg, L = {v0.L:.3f} m)")
    wcs = [0.5, 1.0, 2.0]
    print("   xm m " + "".join(f"   wc={w:<4}" for w in wcs) + "   (tau = 50 ms, zeta_liquid = 0)")
    for xm in [-3.0, -2.0, -1.0, -0.5, -0.3, 0.0, 0.2, 0.5, 1.0, 2.0, 3.0]:
        row = []
        for wc in wcs:
            v = vehicle(H_NOM, xm)
            row.append(damping_ratio(slosh_root(v, Controller(v, wc, tau=TAU))[0]))
        print(f"  {xm:+5.1f} " + "".join(f"  {z:+9.4f}" for z in row))
    print("\n   unstable band edges (bisection) against the two geometric points")
    print("   wc   tau s   lower edge    hinge at rigid CG   upper edge   gimbal percussion pt")
    for wc, tau in [(0.3, 0.0), (1.0, 0.05), (2.0, 0.05), (1.0, 0.2)]:
        tau_ = max(tau, 1e-6)
        f = lambda xm: damping_ratio(slosh_root(vehicle(H_NOM, xm),
                                                Controller(vehicle(H_NOM, xm), wc, tau=tau_))[0])
        lo = brentq(f, -1.5, -0.05, xtol=1e-13)
        hi = brentq(f, 0.05, 1.5, xtol=1e-13)
        v = vehicle(H_NOM, 0.0)
        hinge = -v.L * v.M / (v.M + v.m)
        k = v.m * (1 + v.m / v.M)                 # Itot = I + k xm^2
        B = (v.M + v.m) * (-XE)
        perc = 2 * v.I / (B + np.sqrt(B * B - 4 * k * v.I))
        print(f"  {wc:3.1f}  {tau:5.2f}  {lo:+11.6f}  {hinge:+11.6f}        {hi:+11.6f}   {perc:+11.6f}")
    print()


def section3():
    print("3. Liquid damping ratio needed for stability (bisection on max Re)")
    print("   xm m    wc=0.5    wc=1.0    wc=1.5    wc=2.0")
    for xm in [-0.3, 0.0, 0.2]:
        row = [required_zeta(lambda z: vehicle(H_NOM, xm, z),
                             lambda v: Controller(v, wc, tau=TAU))
               for wc in [0.5, 1.0, 1.5, 2.0]]
        print(f"  {xm:+5.1f}  " + "".join(f"  {100*z:6.3f}%" for z in row))
    print()


def section4():
    print("4. Nonlinear planar simulation vs linear slosh eigenvalue (phi0 = 1 deg,"
          " wc = 1, envelope fit 10-60 s)")
    print("   xm m  zeta_l   linear Re     nonlinear rate   rel diff")
    for xm, z in [(0.0, 0.0), (0.0, 0.02), (2.0, 0.0), (-0.3, 0.005)]:
        v = vehicle(H_NOM, xm, z)
        c = Controller(v, 1.0, tau=TAU)
        lam = slosh_root(v, c)[0]
        s = simulate(v, c, np.radians(1.0), 60.0)
        t = np.linspace(10, 60, 40001)
        rate = envelope_rate(t, s.sol(t)[3])
        print(f"  {xm:+4.1f}  {z:5.3f}  {lam.real:+.6f}   {rate:+.6f}        {abs(rate/lam.real-1):.1e}")
    print()


def section5():
    print("5. Over the burn with the slosh mass held at the CG (xm = 0, inside the band)")
    wol = np.array([open_loop_slosh_w(vehicle(h, 0.0)) for h in FINE])
    wn = np.sqrt(wol.min() * wol.max())
    print(f"   open-loop slosh frequency {wol.min():.3f}-{wol.max():.3f} rad/s"
          f" ({100*(wol.max()/wol.min()-1):.0f} % spread); notch centred at {wn:.3f} rad/s")
    print("   h m   w_ol    zeta_req wc=0.5  zeta_req wc=1.0")
    zr = {0.5: [], 1.0: []}
    for h in FILLS:
        w = open_loop_slosh_w(vehicle(h, 0.0))
        for wc in zr:
            zr[wc].append(required_zeta(lambda z: vehicle(h, 0.0, z),
                                        lambda v: Controller(v, wc, tau=TAU)))
        print(f"  {h:4.2f}  {w:5.3f}   {100*zr[0.5][-1]:7.3f}%        {100*zr[1.0][-1]:7.3f}%")
    print(f"   baffles must give {100*max(zr[0.5]):.2f} % (wc 0.5) or"
          f" {100*max(zr[1.0]):.2f} % (wc 1.0) over the whole burn\n")

    zl = 0.001
    v = vehicle(H_NOM, 0.0, zl)
    c = Controller(v, 1.0, tau=TAU, notch=(open_loop_slosh_w(v), 0.0, 0.3))
    lam = slosh_root(v, c)[0]
    print(f"   notch tuned exactly to the slosh pole at h = {H_NOM}: closed-loop slosh"
          f" zeta = {100*damping_ratio(lam):.4f} % vs liquid {100*zl:.3f} %"
          " (the notch stops the pumping but adds almost nothing)")
    print(f"\n   fixed notch at {wn:.3f} rad/s, liquid zeta = {100*zl:.1f} %, gains rescheduled"
          f" with mass; worst max Re over {len(FINE)} fill levels 2.0-0.2 m")
    print("   wc    zp    worst max Re   stable   PM at h=1 (deg)  crossover rad/s")
    for wc in [0.5, 1.0]:
        vv = vehicle(H_NOM, 0.0, zl)
        wcx, pm0 = phase_margin(vv, Controller(vv, wc, tau=TAU))
        worst0 = max(max_real(vehicle(h, 0.0, zl), Controller(vehicle(h, 0.0, zl), wc, tau=TAU))
                     for h in FINE)
        print(f"  {wc:3.1f}  none  {worst0:+.5f}      {'yes' if worst0 < 0 else 'no ':3s}"
              f"      {pm0:6.1f}          {wcx:.3f}")
        for zp in [0.1, 0.2, 0.3, 0.5, 0.8]:
            worst = max(max_real(vehicle(h, 0.0, zl),
                                 Controller(vehicle(h, 0.0, zl), wc, tau=TAU, notch=(wn, 0.0, zp)))
                        for h in FINE)
            wcx, pm = phase_margin(vv, Controller(vv, wc, tau=TAU, notch=(wn, 0.0, zp)))
            print(f"  {wc:3.1f}  {zp:4.2f}  {worst:+.5f}      {'yes' if worst < 0 else 'no ':3s}"
                  f"      {pm:6.1f}          {wcx:.3f}")


if __name__ == "__main__":
    section1()
    section2()
    section3()
    section4()
    section5()
