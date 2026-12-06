# Astron Built this AP
# Project 083 | Orbital mechanics | LEO drag decay and orbit lifetime
# Author: Aditya (aditya-astron)
# Date: 2026-12-06 IST
"""Drag decay study: closed form vs averaged vs Cartesian, King-Hele series
accuracy, co-rotating atmosphere, eccentric-orbit circularisation and a
lifetime map against the 5- and 25-year disposal rules."""
import time
import numpy as np
from scipy.optimize import brentq
from scipy.special import ive

from decay import (MU, RE, H_REENTRY, density, scale_height, circular_lifetime,
                   circular_lifetime_quad, per_rev_quad, per_rev_king_hele,
                   propagate_averaged, propagate_cartesian, rotation_factor,
                   state_to_ae)

DAY, YEAR = 86400.0, 365.25 * 86400.0
B_REF = 2.2 * 0.01  # Cd A / m for a 1 kg-per-100 cm^2 CubeSat face-on, m^2/kg


def section(title):
    print(f"\n{title}\n" + "-" * len(title))


def circular_checks():
    section("1. Circular decay from 300 km, B = 0.022 m^2/kg (m/CdA = 45.5 kg/m^2)")
    a = RE + 300e3
    rho = density(300e3)
    print(f"density at 300 km          {rho:.4e} kg/m^3, H = {scale_height(300e3)/1e3:.3f} km")
    print(f"decay per rev 2 pi B a^2 rho {2*np.pi*B_REF*a*a*rho:8.2f} m")
    # one-layer hand estimate for 300 -> 250 km with sqrt(a) frozen at 300 km
    H, r250 = scale_height(250e3), density(250e3)
    hand = H * (np.exp(50e3 / H) - 1) / (B_REF * r250 * np.sqrt(MU * (RE + 275e3)))
    print(f"300 -> 250 km: hand (sqrt a at 275 km) {hand/DAY:8.4f} d, "
          f"Dawson {circular_lifetime(300e3, B_REF, 250e3)/DAY:8.4f} d")

    t_daw = circular_lifetime(300e3, B_REF)
    t_trap = circular_lifetime_quad(300e3, B_REF)
    t_avg = propagate_averaged(300e3, 300e3, B_REF)[0][-1]
    t0 = time.time()
    sol = propagate_cartesian(300e3, 300e3, B_REF)
    t_cart = sol.t[-1]
    a_end, e_end = state_to_ae(sol.y[:3, -1], sol.y[3:, -1])
    print(f"lifetime to {H_REENTRY/1e3:.0f} km:")
    print(f"  Dawson closed form     {t_daw/DAY:12.6f} d")
    print(f"  trapezoid, 2e5 pts     {t_trap/DAY:12.6f} d   ({(t_trap/t_daw-1):+.1e})")
    print(f"  averaged (a, e) ODE    {t_avg/DAY:12.6f} d   ({(t_avg/t_daw-1):+.1e})")
    print(f"  Cartesian truth        {t_cart/DAY:12.6f} d   ({(t_cart/t_daw-1):+.1e}, "
          f"{time.time()-t0:.1f} s, e at end {e_end:.1e})")
    revs = t_cart / (2 * np.pi * np.sqrt(a ** 3 / MU))
    print(f"  about {revs:.0f} revolutions")
    return t_daw


def king_hele_accuracy():
    section("2. King-Hele Bessel series vs exact quadrature (per-revolution Da)")
    H, h_p = 60e3, 350e3
    r_p = RE + h_p
    rho_p = density(h_p)

    def pure_exp(h):
        return rho_p * np.exp(-(h - h_p) / H)

    print("single exponential layer, H = 60 km, perigee 350 km:")
    print("      e     c=ae/H   Da exact [m]   KH O(e^2) rel err   KH O(1) rel err")
    for e in [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2]:
        a = r_p / (1 - e)
        da_q, _ = per_rev_quad(a, e, B_REF, rho_fn=pure_exp)
        c = a * e / H
        I = [ive(n, c) for n in range(3)]
        da_kh = -2 * np.pi * B_REF * a * a * rho_p * (I[0] + 2*e*I[1] + 0.75*e*e*(I[0]+I[2]))
        da_0 = -2 * np.pi * B_REF * a * a * rho_p * I[0]
        print(f"  {e:6.3f}  {c:8.2f}  {da_q:12.3f}   {da_kh/da_q-1:+14.2e}   {da_0/da_q-1:+14.2e}")

    print("table atmosphere (scale height grows with altitude), perigee 250 km:")
    print("      e   apogee km   Da exact [m]   Da KH [m]   KH/exact")
    for e in [0.001, 0.005, 0.01, 0.02, 0.04]:
        a = (RE + 250e3) / (1 - e)
        da_q, _ = per_rev_quad(a, e, B_REF)
        da_kh, _ = per_rev_king_hele(a, e, B_REF)
        print(f"  {e:6.3f}  {(a*(1+e)-RE)/1e3:9.1f}  {da_q:12.3f}  {da_kh:10.3f}   {da_kh/da_q:7.4f}")


def eccentric_decay():
    section("3. Eccentric orbit 250 x 800 km, B = 0.022: circularisation and lifetime")
    tq, aq, eq = propagate_averaged(250e3, 800e3, B_REF)
    tk, ak, ek = propagate_averaged(250e3, 800e3, B_REF, rate=per_rev_king_hele)
    t0 = time.time()
    sol = propagate_cartesian(250e3, 800e3, B_REF)
    run = time.time() - t0
    print("  day   Cartesian hp/ha [km]    averaged-quad hp/ha     averaged-KH hp/ha")
    for d in [0, 20, 40, 60, 80, 100, 110]:
        t = d * DAY
        y = sol.sol(t)
        # osculating -> compare at the same epoch; the short-period scatter is a few hundred m
        ac, ec = state_to_ae(y[:3], y[3:])
        rows = []
        for tt, aa, ee in [(tq, aq, eq), (tk, ak, ek)]:
            if t <= tt[-1]:
                ai, ei = np.interp(t, tt, aa), np.interp(t, tt, ee)
                rows.append(f"{(ai*(1-ei)-RE)/1e3:7.1f} / {(ai*(1+ei)-RE)/1e3:6.1f}")
            else:
                rows.append("      (re-entered)")
        print(f"  {d:4d}   {(ac*(1-ec)-RE)/1e3:7.1f} / {(ac*(1+ec)-RE)/1e3:6.1f}       "
              f"{rows[0]}       {rows[1]}")
    print(f"  lifetime: Cartesian {sol.t[-1]/DAY:.3f} d ({run:.0f} s), averaged-quad "
          f"{tq[-1]/DAY:.3f} d ({tq[-1]/sol.t[-1]-1:+.1e}), "
          f"averaged-KH {tk[-1]/DAY:.3f} d ({tk[-1]/sol.t[-1]-1:+.1%})")
    # equivalent circular orbit with the same perigee would last much less
    print(f"  circular at 250 km lasts {circular_lifetime(250e3, B_REF)/DAY:.2f} d; "
          f"circular at the 525 km mean altitude {circular_lifetime(525e3, B_REF)/YEAR:.2f} yr")


def rotating_atmosphere():
    section("4. Co-rotating atmosphere, circular 300 km at 51.6 deg")
    inc = np.radians(51.6)
    F = rotation_factor(RE + 300e3, inc)
    t_static = circular_lifetime(300e3, B_REF)
    sol = propagate_cartesian(300e3, 300e3, B_REF, inc=inc, rotating=True)
    print(f"  F = (1 - r w cos i / v)^2 = {F:.5f}")
    print(f"  static lifetime / F       {t_static/F/DAY:.4f} d")
    print(f"  Cartesian, rotating atm.  {sol.t[-1]/DAY:.4f} d  ({sol.t[-1]/(t_static/F)-1:+.2e})")
    print(f"  ignoring rotation underestimates lifetime by {1/F-1:.1%}; at i = 97.8 deg "
          f"(SSO) F = {rotation_factor(RE+300e3, np.radians(97.8)):.4f}")


def lifetime_map():
    section("5. Circular lifetime map (static mean-activity atmosphere, rotation ignored)")
    betas = [20, 50, 100, 200]  # m / (Cd A), kg/m^2
    alts = [300, 350, 400, 450, 500, 550, 600, 650, 700]
    print("   h [km] " + "".join(f"  beta={b:3d}" for b in betas) + "   (years)")
    for h in alts:
        print(f"   {h:6d} " + "".join(f"  {circular_lifetime(h*1e3, 1/b)/YEAR:9.3f}" for b in betas))
    print("  highest circular altitude meeting a disposal rule:")
    for b in betas:
        out = []
        for yrs in (5, 25):
            h = brentq(lambda h: circular_lifetime(h, 1 / b) / YEAR - yrs, 200e3, 999e3)
            out.append(f"{yrs:2d} yr: {h/1e3:6.1f} km")
        print(f"   beta {b:3d} kg/m^2   " + "   ".join(out))


if __name__ == "__main__":
    circular_checks()
    king_hele_accuracy()
    eccentric_decay()
    rotating_atmosphere()
    lifetime_map()
