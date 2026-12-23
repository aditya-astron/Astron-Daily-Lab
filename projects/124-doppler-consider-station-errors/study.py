# Astron Built this AP
# Project 124 | Kalman filtering and sensor fusion | Schmidt consider filter for station-location errors in Doppler navigation
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""Run: python3 study.py   (a few seconds)"""
import math
from dataclasses import replace

import numpy as np

from consider import NX, Scenario, monte_carlo, run_filter, true_covariance

KINDS = ("naive", "schmidt", "augmented")


def sigmas(sc):
    """Reported naive sigma and true sigmas of all three filters (final epoch)."""
    out = {}
    for k in KINDS:
        g, P = run_filter(sc, k)
        Pt = P if k == "augmented" else true_covariance(sc, g)
        out[k] = np.sqrt(np.diag(Pt)[:NX])
        if k == "naive":
            out["naive_rep"] = np.sqrt(np.diag(P))
    return out


def km(sc, ang):
    return ang * sc.distance / 1e3


def main():
    sc = Scenario()
    t = sc.sample_times()
    print("Doppler navigation with station-location and troposphere consider parameters")
    print(f"station r_s {sc.r_s/1e3:.3f} km  z {sc.z/1e3:.3f} km  lon {math.degrees(sc.lam):.4f} E;"
          f"  spacecraft dec {math.degrees(sc.dec):.0f} deg at {sc.distance/1.495978707e11:.1f} AU")
    print(f"{len(t)} Doppler points over {sc.days:.0f} days ({len(t)/sc.days*sc.dt/3600:.1f} h per pass,"
          f" mask {math.degrees(sc.el_mask):.0f} deg), sigma {sc.sigma_dop*1e3:.2f} mm/s")
    print(f"consider sigmas: r_s {sc.sigma_rs} m, lon {sc.sigma_lam*sc.r_s:.2f} m of arc,"
          f" zenith troposphere {sc.sigma_trop*100:.0f} cm\n")

    floor_dec = sc.sigma_rs / (sc.r_s * math.tan(sc.dec))
    print("Hamilton-Melbourne consider floors (exact for any pass, see tests):")
    print(f"  dec   sigma_rs / (r_s tan dec) = {floor_dec*1e9:7.1f} nrad = {km(sc, floor_dec):6.1f} km")
    print(f"  alpha sigma_lam                = {sc.sigma_lam*1e9:7.1f} nrad = {km(sc, sc.sigma_lam):6.1f} km\n")

    # --- A: day by day ----------------------------------------------------
    print("A. End of each pass, plane-of-sky 1-sigma (km at 1.5 AU)")
    print("   day | dec: naive rep  naive true  Schmidt  augmented | alpha: naive rep  naive true  Schmidt  augmented")
    for d in range(1, 8):
        s = sigmas(replace(sc, days=d))
        print(f"   {d:3d} |      {km(sc,s['naive_rep'][3]):8.1f}  {km(sc,s['naive'][3]):10.1f}"
              f"  {km(sc,s['schmidt'][3]):7.1f}  {km(sc,s['augmented'][3]):9.1f}"
              f" |        {km(sc,s['naive_rep'][2]):8.1f}  {km(sc,s['naive'][2]):10.1f}"
              f"  {km(sc,s['schmidt'][2]):7.1f}  {km(sc,s['augmented'][2]):9.1f}")
    base = sigmas(sc)

    # --- B: declination ----------------------------------------------------
    print("\nB. Declination sweep, 7 days (dec sigma in km)")
    print("   dec  | noise only | HM floor | Schmidt true | naive rep | naive true | naive optimism")
    for dd in (2, 5, 10, 20, 30, 45, 60):
        s2 = replace(sc, dec=math.radians(dd))
        noise = sigmas(replace(s2, consider_on=(False, False, False)))["naive"][3]
        s = sigmas(s2)
        fl = s2.sigma_rs / (s2.r_s * math.tan(s2.dec))
        print(f"   {dd:3d}  | {km(sc,noise):10.1f} | {km(sc,fl):8.1f} | {km(sc,s['schmidt'][3]):12.1f}"
              f" | {km(sc,s['naive_rep'][3]):9.1f} | {km(sc,s['naive'][3]):10.1f} | {s['naive'][3]/s['naive_rep'][3]:7.1f}x")

    # --- C: arc length ------------------------------------------------------
    print("\nC. Arc length at dec 20 deg (dec sigma in km): data shrink the noise, not the floor")
    print("   days | naive rep | naive true | Schmidt | augmented | naive optimism")
    for d in (1, 2, 4, 7, 14, 28):
        s = sigmas(replace(sc, days=d))
        print(f"   {d:4d} | {km(sc,s['naive_rep'][3]):9.1f} | {km(sc,s['naive'][3]):10.1f}"
              f" | {km(sc,s['schmidt'][3]):7.1f} | {km(sc,s['augmented'][3]):9.1f} | {s['naive'][3]/s['naive_rep'][3]:7.1f}x")

    # --- D: troposphere and the elevation mask ----------------------------
    print("\nD. Troposphere only (station terms off), 7 days: elevation mask trade")
    print("   mask | dec km: naive true  Schmidt  augmented | rdot um/s: naive true  Schmidt  augmented")
    for m in (5, 10, 15, 20, 25, 30):
        s = sigmas(replace(sc, el_mask=math.radians(m), consider_on=(False, False, True)))
        print(f"   {m:4d} |         {km(sc,s['naive'][3]):10.1f}  {km(sc,s['schmidt'][3]):7.1f}"
              f"  {km(sc,s['augmented'][3]):9.1f} |            {s['naive'][0]*1e6:10.2f}  {s['schmidt'][0]*1e6:7.2f}"
              f"  {s['augmented'][0]*1e6:9.2f}")

    # --- E: Monte Carlo -----------------------------------------------------
    runs = 5000
    E = monte_carlo(sc, runs, seed=2026)
    print(f"\nE. Monte Carlo, {runs} runs of the actual filters on simulated data (7 days, all consider terms)")
    print("   filter    | RMS / own reported sigma: rdot  alpha   dec | RMS / true sigma: rdot  alpha   dec")
    for k in KINDS:
        g, P = run_filter(sc, k)
        rep = np.sqrt(np.diag(P)[:NX])
        tru = base[k]
        rms = np.sqrt(np.mean(E[k] ** 2, axis=0))
        r1, r2 = rms / rep, rms / tru
        print(f"   {k:9s} |                     {r1[0]:6.2f} {r1[2]:6.2f} {r1[3]:6.2f} |"
              f"                 {r2[0]:6.2f} {r2[2]:6.2f} {r2[3]:6.2f}")
    print(f"   (sampling sd of an RMS ratio: {1/math.sqrt(2*runs):.3f})")

    print("\nF. Final range-rate (um/s, true 1-sigma) with every consider term:")
    print(f"   naive {base['naive'][0]*1e6:.2f}  Schmidt {base['schmidt'][0]*1e6:.2f}"
          f"  augmented {base['augmented'][0]*1e6:.2f}")


if __name__ == "__main__":
    main()
