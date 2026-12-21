# Astron Built this AP
# Project 121 | Orbital mechanics | Optimal plane-change split for LEO to GEO transfers
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""Run: python3 study.py"""
import math
import numpy as np

import transfer as T
from propagate import fly, elements

D = math.degrees
R = math.radians
r1 = T.RE + 300.0
r2 = T.R_GEO

print("LEO 300 km circular -> GEO, impulsive, burns on the node line\n")

Ri, Ra = T.bielliptic_crossovers()
print(f"Coplanar bi-elliptic crossovers: R_inf = {Ri:.6f}, R_any = {Ra:.5f}"
      f"   (LEO->GEO ratio {r2 / r1:.3f})")
h1, h2 = T.hohmann(r1, r2)
print(f"Coplanar Hohmann: {h1:.4f} + {h2:.4f} = {h1 + h2:.4f} km/s, "
      f"{T.transfer_time_h(r1, r2):.2f} h\n")

print(" site        di  | apogee-only | optimum split (a1)        | 3-imp rb<=100Mm: rb[Mm] a1/a2/a3 deg       dv    t[h]")
for site, lat in (("Kourou", 5.2), ("Canaveral", 28.5), ("Baikonur", 45.6),
                  ("Plesetsk", 62.8)):
    di = R(lat)
    apo = sum(T.two_impulse_cost(r1, r2, di, 0.0))
    a1, best = T.two_impulse_optimum(r1, r2, di)
    rb, ang, dv3 = T.three_impulse_optimum(r1, r2, di, 100_000.0)
    a3 = lat - D(ang[0]) - D(ang[1])
    print(f" {site:10s} {lat:5.1f} | {apo:8.4f}    | {best:8.4f} ({D(a1):5.2f} deg, "
          f"-{1000 * (apo - best):3.0f} m/s) | {rb / 1000:7.2f} "
          f"{D(ang[0]):4.2f}/{D(ang[1]):5.2f}/{a3:4.2f} {dv3:8.4f} "
          f"{T.transfer_time_h(r1, r2, rb):6.1f}")

print("\nCrossover inclination where three-impulse wins, vs apogee cap:")
for cap in (50_000, 400_000):
    print(f"  rb <= {cap / 1000:5.0f} Mm : {D(T.crossover_inclination(r1, r2, cap)):6.2f} deg")
print(f"  slope at rb = r2 turns negative: {D(T.slope_crossover_inclination(r1, r2)):6.2f} deg")
print(f"  rb -> inf      : {D(T.crossover_inclination_inf(r1, r2)):6.2f} deg"
      f"  (limit {(math.sqrt(2) - 1) * (T.vcirc(r1) + T.vcirc(r2)):.4f} km/s)")

di = R(38.5)
rb, ang, dv = T.best_supersynchronous(r1, r2, di, 400_000.0)
print(f"\nBetween the two, e.g. di = 38.5 deg: best rb = {rb / 1000:.1f} Mm, {dv:.4f} km/s vs "
      f"two-impulse {T.two_impulse_optimum(r1, r2, di)[1]:.4f} and rb->inf "
      f"{(math.sqrt(2) - 1) * (T.vcirc(r1) + T.vcirc(r2)):.4f}")

print("\nCanaveral: dv vs supersynchronous apogee (angles re-optimised)")
di = R(28.5)
best2 = T.two_impulse_optimum(r1, r2, di)[1]
for rb in (42_164, 50_000, 60_000, 80_000, 120_000, 200_000):
    ang, dv = T.three_impulse_angles(r1, r2, rb, di)
    print(f"  rb {rb / 1000:6.1f} Mm : {dv:.4f} km/s ({1000 * (dv - best2):+5.0f} m/s vs 2-imp), "
          f"a2 = {D(ang[1]):5.2f} deg, t = {T.transfer_time_h(r1, r2, rb):5.1f} h")

print("\n3D flight check, Canaveral optimum (two-impulse):")
a1, best = T.two_impulse_optimum(r1, r2, di)
v1, vp, va, v2 = T.two_impulse_speeds(r1, r2)
dvs, s, arr = fly([r1, r2], [vp, v2], [a1, di - a1], di)
a, e, inc = elements(s)
print(f"  |dv| sum {dvs.sum():.10f} vs analytic {best:.10f}; arrive r = {arr[0]:.6f} km; "
      f"final a = {a:.6f}, e = {e:.2e}, i = {D(inc):.2e} deg")

print("3D flight check, Plesetsk three-impulse with rb = 100 Mm:")
di = R(62.8)
rb = 100_000.0
ang, dv3 = T.three_impulse_angles(r1, r2, rb, di)
v1, vp1, va1, va2, vp2, v2 = T.three_impulse_speeds(r1, r2, rb)
dvs, s, arr = fly([r1, rb, r2], [vp1, va2, v2], [ang[0], ang[1], di - ang.sum()], di)
a, e, inc = elements(s)
print(f"  |dv| sum {dvs.sum():.10f} vs analytic {dv3:.10f}; arrivals {arr[0]:.4f}, {arr[1]:.6f} km; "
      f"final a = {a:.6f}, e = {e:.2e}, i = {D(inc):.2e} deg")
