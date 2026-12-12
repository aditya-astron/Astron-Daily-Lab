# Astron Built this AP
# Project 096 | Orbital Mechanics | Continuous global coverage: polar streets of coverage vs Walker delta patterns
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Study:
  A. Iridium from first principles: street half-width, plane spacing and
     seam from Rider's street-of-coverage relations, then the exact
     worst-case coverage radius of the as-flown 31.6 deg geometry.
  B. Is Rider's closed form exact? Worst-case coverage radius of optimal
     polar designs from the convex-hull engine vs the analytic theta, plus
     what is lost with even RAAN spread or in-phase planes.
  C. Minimum polar constellations for LEO global coverage at 10 deg mask.
  D. Walker delta search, T = 5..15: every T/P/F, inclination optimised,
     compared with Walker's RAE TR 82116 table; brute-force grid check of
     the best 10-satellite pattern.
  E. Walker vs polar satellite counts from LEO to GEO-like altitudes.
"""
import time

import numpy as np

from coverage import (altitude_for_cap, best_polar, cap_half_angle,
                      coverage_radius_hull_center, elevation_for_cap,
                      orbital_period_s, polar_streets, positions,
                      rider_design, rider_planes_needed, street_half_width,
                      walker_delta, walker_optimise, walker_patterns,
                      worst_coverage_radius)

d, r = np.degrees, np.radians

# Walker, RAE TR 82116 (1982), Table 10, smallest R_max,1 for delta patterns
WALKER_REF = {5: ("5/5/1", 69.2, 43.7), 6: ("6/6/4", 66.4, 53.1),
              7: ("7/7/5", 60.3, 55.7), 8: ("8/8/6", 56.5, 61.9),
              9: ("9/9/7", 54.8, 70.5), 10: ("10/5/2", 52.2, 57.1),
              11: ("11/11/4", 47.6, 53.8), 12: ("12/3/1", 47.9, 50.7),
              13: ("13/13/5", 43.8, 58.4), 14: ("14/7/4", 42.0, 54.0),
              15: ("15/3/1", 42.1, 53.5)}


def fibonacci_sphere(n):
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    phi = np.pi * (1 + 5 ** 0.5) * k
    rho = np.sqrt(1 - z * z)
    return np.stack([rho * np.cos(phi), rho * np.sin(phi), z], axis=1)


def part_a():
    print("A. Iridium (780 km, 8.2 deg mask, 6 planes x 11)")
    h, eps = 780.0, r(8.2)
    th = cap_half_angle(h, eps)
    c = street_half_width(th, 11)
    print(f"   cap half-angle theta        {d(th):8.3f} deg")
    print(f"   street half-width c         {d(c):8.3f} deg")
    print(f"   co-rotating spacing th+c    {d(th + c):8.3f} deg   (flown 31.6)")
    print(f"   seam 180 - 5(th+c)          {d(np.pi - 5 * (th + c)):8.3f} deg   (flown ~22)")
    print(f"   planes needed               {rider_planes_needed(th, 11):8d}")
    for label, dr, inc in [("Rider-optimal spacing", d(th + c), 90.0),
                           ("flown 31.6 deg, polar", 31.6, 90.0),
                           ("flown 31.6 deg, 86.4 inc", 31.6, 86.4)]:
        w, _ = worst_coverage_radius(polar_streets(6, 11, r(dr), r(inc)), 720)
        print(f"   {label:26s} worst R = {d(w):7.3f} deg -> "
              f"needs eps <= {d(elevation_for_cap(w, h)):5.2f} deg")
    print()


def part_b():
    print("B. Rider closed form vs exact worst-case radius (polar, 90 deg)")
    print("    p   s   theta_Rider   R_exact      diff     spread-even  in-phase")
    for p, s in [(2, 5), (3, 7), (4, 9), (6, 11), (8, 14), (12, 24)]:
        th, c, dr, seam = rider_design(p, s)
        w, _ = worst_coverage_radius(polar_streets(p, s, dr), 360)
        we, _ = worst_coverage_radius(polar_streets(p, s, np.pi / p), 360)
        wp, _ = worst_coverage_radius(polar_streets(p, s, dr, phase=0.0), 360)
        print(f"   {p:2d}  {s:2d}   {d(th):10.5f}  {d(w):10.5f}  {d(w - th):9.1e}"
              f"   {d(we):9.3f}  {d(wp):9.3f}")
    print("   (spread-even: RAAN step 180/p; in-phase: no pi/s offset)")
    print()


def part_c():
    print("C. Minimum polar constellations, 10 deg elevation mask")
    print("   h [km]  theta [deg]  T = p x s   period [min]")
    for h in [500, 650, 800, 1000, 1200, 1500]:
        th = cap_half_angle(h, r(10.0))
        n, p, s = best_polar(th)
        print(f"   {h:6d}   {d(th):9.3f}   {n:4d} = {p:2d} x {s:2d}"
              f"   {orbital_period_s(h) / 60:9.1f}")
    print()


def part_d():
    print("D. Walker delta single global coverage, all T/P/F, inclination optimised")
    print("   T   best      R_max [deg]  i [deg]  | Walker 82116: pattern  R    i")
    t0 = time.time()
    table = {}
    for T in range(5, 16):
        best = None
        for P, F in walker_patterns(T):
            R, inc = walker_optimise(T, P, F)
            if best is None or R < best[0]:
                best = (R, inc, P, F)
        table[T] = best
        ref = WALKER_REF[T]
        pat = f"{T}/{best[2]}/{best[3]}"
        print(f"   {T:2d}  {pat:<8s} {d(best[0]):9.3f}  {d(best[1]):7.2f}"
              f"  |  {ref[0]:>8s}  {ref[1]:5.1f} {ref[2]:5.1f}")
    print(f"   search time {time.time() - t0:.0f} s")

    # 10/5/2 is the table entry; 10/10/7 is what the search returns
    R52, i52 = walker_optimise(10, 5, 2)
    print(f"   10/5/2 at its optimum: R = {d(R52):.3f} deg at i = {d(i52):.2f} deg")
    R, inc, P, F = table[10]
    const = walker_delta(10, P, F, inc)
    w, du = worst_coverage_radius(const, 4000, refine=8)
    V = positions(const, du)
    rad, centre = coverage_radius_hull_center(V)
    G = fibonacci_sphere(2_000_000)
    grid = np.arccos(np.clip((G @ V.T).max(axis=1), -1, 1)).max()
    print(f"   10/{P}/{F} check: 4000-sample worst R = {d(w):.4f} deg; "
          f"2e6-point grid at that instant = {d(grid):.4f} deg "
          f"(grid spacing ~{d(np.sqrt(4 * np.pi / len(G))):.3f} deg)")
    print()
    return table


def part_e(table):
    print("E. Fewest satellites for continuous global coverage, 10 deg mask")
    print("   h [km]   theta [deg]   Walker (T<=15)   polar p x s")
    for h in [5000, 8000, 10000, 14000, 20200, 27000, 35786]:
        th = cap_half_angle(h, r(10.0))
        fits = [T for T, b in table.items() if b[0] <= th]
        wk = f"{min(fits)}/{table[min(fits)][2]}/{table[min(fits)][3]}" if fits else ">15"
        n, p, s = best_polar(th)
        print(f"   {h:6d}   {d(th):9.3f}     {wk:>10s}      {n:3d} = {p} x {s}")
    th5 = table[5][0]
    print(f"   lowest altitude for 5 satellites (5/5/1): "
          f"{altitude_for_cap(th5, r(10.0)):.0f} km")
    print()


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    table = part_d()
    part_e(table)
