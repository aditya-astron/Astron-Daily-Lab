# Astron Built this AP
# Project 133 | Thermal analysis | Lunar-night survival: RHU count vs heater battery with a thermal switch
# Author: Aditya (aditya-astron)
# Date: 2026-12-28 IST
#
# Survival-mass trade for a small lander's warm electronics box: how many
# 1 W RHUs to carry, how big a radiator that forces, and what battery the
# heater still needs over a 354 h lunar night.

from dataclasses import replace

import numpy as np

from survive import (Lander, NIGHT_S, SIGMA, L_env, design_mass, min_area_for,
                     night_hold_power, quasi_steady_coast, rad_temp,
                     rhu_needed, simulate_night, simulate_thermostat,
                     web_loss)


def h(s):
    return s / 3600.0


def main():
    p = Lander()
    print(f"Night length {h(NIGHT_S):.1f} h, WEB C1 = {p.C1/1e3:.1f} kJ/K, "
          f"radiator C2 = {p.C2/1e3:.1f} kJ/K")

    # --- 1. night heat-loss budget at the survival limit -------------------
    Tm = p.T_min
    T2 = rad_temp(p, Tm, p.G_off, p.Ts_night)
    mli = p.eps_mli * SIGMA * p.A_box * (Tm**4 - p.Te_night**4)
    leg = p.G_leg * (Tm - p.Te_night)
    sw = p.G_off * (Tm - T2)
    print(f"\n1. Night loss at T1 = {Tm:.0f} K (radiator {p.A_r} m^2, switch open)")
    print(f"   MLI {mli:6.2f} W   legs/harness {leg:6.2f} W   "
          f"open switch {sw:5.2f} W (radiator at {T2:.1f} K)")
    print(f"   total {mli+leg+sw:6.2f} W, minus {p.Q_night:.0f} W keep-alive -> "
          f"{mli+leg+sw-p.Q_night:.2f} W deficit, {rhu_needed(p)} RHUs to close it")
    stuck = web_loss(p, Tm, p.G_on, p.Ts_night, p.Te_night)
    n0 = rhu_needed(p)
    print(f"   switch stuck closed: {stuck:6.2f} W loss "
          f"({stuck/(mli+leg+sw):.1f}x); with {n0} RHUs the heater needs "
          f"{h(night_hold_power(replace(p, G_off=p.G_on), n0)*NIGHT_S):.0f} Wh")

    # --- 2. trade: RHU count, minimum radiator, battery --------------------
    print("\n2. Survival mass vs RHU count (radiator sized to reject "
          f"{p.Q_day:.0f} W + RHUs at {p.T_max:.0f} K noon)")
    print("    n   A_r m^2   T1 sunset  switch opens  heater on   "
          "QS coast   E_heat Wh   mass kg")
    rows = []
    for n in range(0, 18):
        A = min_area_for(p, n)
        q = replace(p, A_r=A)
        r = simulate_night(q, n)
        d = design_mass(q, n)
        qs = (h(quasi_steady_coast(q, n, q.T_open, q.T_min))
              if r["t_hold"] else float("nan"))
        rows.append((n, A, d, r))
        th = f"{h(r['t_hold']):8.2f} h" if r["t_hold"] else "   never  "
        coast = (f"{qs:6.2f}/{h(r['t_hold']-r['t_open']):6.2f}"
                 if r["t_hold"] else "      -      ")
        print(f"   {n:2d}   {A:.4f}    {r['T1_0']:6.2f} K   {h(r['t_open']):7.3f} h"
              f"   {th}  {coast}  {d['E_wh']:8.1f}   {d['total']:7.3f}")
    best = min(rows, key=lambda r: r[2]["total"])
    base = rows[0]
    print(f"   QS coast = quasi-steady radiator estimate / simulated, from switch "
          f"opening to {p.T_min:.0f} K")
    print(f"   battery only (n=0): {base[2]['E_wh']:.0f} Wh, {base[2]['total']:.2f} kg;"
          f" best n={best[0]}: {best[2]['total']:.3f} kg "
          f"({base[2]['total']/best[2]['total']:.0f}x lighter)")
    dE = (rows[0][2]["E_wh"] - rows[10][2]["E_wh"]) / 10
    dA = (rows[10][1] - rows[0][1]) / 10
    print(f"   each RHU saves {dE:.1f} Wh ({dE/p.batt_wh_per_kg:.2f} kg battery)"
          f" for {p.m_rhu*1e3:.0f} g + {dA*1e4:.1f} cm^2 of radiator "
          f"({dA*p.rad_kg_per_m2*1e3:.0f} g)")
    E_flat = h(night_hold_power(replace(p, A_r=base[1]), 0) * NIGHT_S)
    print(f"   n=0 hold power x full night: {E_flat:.0f} Wh; the sunset coast "
          f"credits {E_flat - base[2]['E_wh']:.0f} Wh")

    # --- 3. thermostat vs ideal hold ----------------------------------------
    n = 8
    q = replace(p, A_r=min_area_for(p, n))
    r = simulate_night(q, n)
    i = np.searchsorted(r["t"], r["t_hold"])
    T1h, T2h = r["y"][i][0], r["y"][i][1]
    E_ideal = (r["E_heat"]) / 3600
    print(f"\n3. Bang-bang 30 W heater vs ideal hold, n={n}, from heater-on "
          f"to sunrise (ideal {E_ideal:.1f} Wh)")
    for band in (4.0, 1.0, 0.25):
        E = simulate_thermostat(q, n, 30.0, band, T1h, T2h, NIGHT_S - r["t_hold"])
        print(f"   band {band:4.2f} K: {E/3600:8.1f} Wh  "
              f"({(E/3600/E_ideal-1)*100:+.2f} %)")

    # --- 4. sensitivity of the RHU-only design ------------------------------
    print("\n4. RHUs for a heater-free night and the matching radiator")
    print("   eps_mli  G_leg W/K  G_off W/K   loss W   n_RHU   A_r m^2   mass kg")
    for em, gl, go in [(0.010, 0.05, 0.02), (0.025, 0.05, 0.02),
                       (0.050, 0.05, 0.02), (0.025, 0.02, 0.02),
                       (0.025, 0.10, 0.02), (0.025, 0.05, 0.10),
                       (0.025, 0.05, 0.30)]:
        q = replace(p, eps_mli=em, G_leg=gl, G_off=go)
        # night loss depends on A_r through the open switch; iterate n <-> A
        n = rhu_needed(q)
        for _ in range(10):
            A = min_area_for(q, n)
            n_new = rhu_needed(replace(q, A_r=A))
            if n_new == n:
                break
            n = n_new
        qa = replace(q, A_r=A)
        loss = web_loss(qa, qa.T_min, qa.G_off, qa.Ts_night, qa.Te_night)
        d = design_mass(qa, n)
        print(f"   {em:6.3f}   {gl:6.2f}    {go:6.2f}    {loss:6.2f}   {n:4d}"
              f"    {A:.4f}    {d['total']:.3f}")


if __name__ == "__main__":
    main()
