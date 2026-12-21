# Astron Built this AP
# Project 120 | Thermal analysis | Deployable radiator view factors by contour integration
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""
Deployable two-sided radiator hinged on the bottom edge of a spacecraft side
wall. What deployment angle rejects the most heat, and how much does the
body's backload cost compared with a radiator in free space?

Geometry (hinge along +x, length L):
  side wall      x in [0, L], y = 0, z in [0, Hw], outward normal +y
  bottom panel   x in [0, L], z = 0, y in [-D, 0], outward normal -z
  radiator       x in [0, L], s*(0, sin th, cos th), s in [0, W]
th is the included angle between wall and radiator front face: 0 stowed flat
against the wall, 90 horizontal, 180 hanging straight down. The front face
sees the wall (included angle th); the back face sees the bottom panel
(included angle 270 - th). Wall and bottom are MLI outer layers treated as
adiabatic re-radiating surfaces. No sun or planet load: this is the
eclipse/cold-sky rejection case.

Run: python3 radiator.py
"""
import math
import time
import numpy as np
from scipy.optimize import minimize_scalar, brentq
import viewfactor as vf

SIGMA = 5.670374419e-8   # W m^-2 K^-4


def geometry(th, L=1.0, Hw=1.2, D=1.0, W=0.8):
    ex = np.array([1.0, 0.0, 0.0])
    d = np.array([0.0, math.sin(th), math.cos(th)])
    wall = vf.rectangle([0, 0, 0], [0, 0, Hw], [L, 0, 0])            # normal +y
    bottom = vf.rectangle([0, 0, 0], [L, 0, 0], [0, -D, 0])           # normal -z
    front = vf.rectangle([0, 0, 0], L * ex, W * d)                     # normal (0,-cos,sin)
    back = vf.rectangle([0, 0, 0], W * d, L * ex)                      # opposite normal
    return front, back, wall, bottom


def radiosity_rejection(A_r, eps_r, T_r, A_b, F_rb, eps_b, T_b=None, T_space=3.0):
    """Net heat out of a gray radiator face that sees one flat body panel and
    space, from the radiosity equations.

    Radiator:  J_r = eps_r E_r + (1 - eps_r)(F_rb J_b + F_rs E_s)
    Panel, T_b given:   J_b = eps_b E_b + (1 - eps_b)(F_br J_r + F_bs E_s)
    Panel, T_b None (adiabatic, q_b = 0):  J_b = F_br J_r + F_bs E_s,
    which does not involve eps_b at all, and then E_b = J_b.
    Returns (Q_r, T_b).
    """
    E_r, E_s = SIGMA * T_r ** 4, SIGMA * T_space ** 4
    F_rs = 1.0 - F_rb
    F_br = A_r * F_rb / A_b
    F_bs = 1.0 - F_br                  # flat panel: no self view
    if T_b is None:
        rho_b, src_b = 1.0, F_bs * E_s
    else:
        rho_b = 1.0 - eps_b
        src_b = eps_b * SIGMA * T_b ** 4 + rho_b * F_bs * E_s
    M = np.array([[1.0, -(1 - eps_r) * F_rb],
                  [-rho_b * F_br, 1.0]])
    rhs = np.array([eps_r * E_r + (1 - eps_r) * F_rs * E_s, src_b])
    J_r, J_b = np.linalg.solve(M, rhs)
    # Net out = emitted+reflected minus incident: J_r - G_r
    Q = A_r * (J_r - (F_rb * J_b + F_rs * E_s))
    if T_b is None:
        T_b = (J_b / SIGMA) ** 0.25
    return Q, T_b


def network_rejection(A_r, eps_r, T_r, A_b, F_rb, T_space=3.0):
    """Same answer from the series/parallel resistance network (the textbook
    re-radiating-surface result)."""
    F_rs = 1.0 - F_rb
    F_bs = 1.0 - A_r * F_rb / A_b
    R_surf = (1 - eps_r) / (eps_r * A_r)
    # Direct path to space in parallel with the path that bounces off the panel
    G_direct = A_r * F_rs
    G_via_b = 1.0 / (1.0 / (A_r * F_rb) + 1.0 / (A_b * F_bs)) if F_rb > 0 else 0.0
    R_space = 1.0 / (G_direct + G_via_b)
    return SIGMA * (T_r ** 4 - T_space ** 4) / (R_surf + R_space)


def evaluate(th, T_r=290.0, eps_r=0.85, L=1.0, Hw=1.2, D=1.0, W=0.8,
             T_wall=None, eps_wall=0.8):
    """T_wall None: adiabatic MLI wall. Otherwise the wall is held at T_wall."""
    front, back, wall, bottom = geometry(th, L, Hw, D, W)
    A_r, A_w, A_b = L * W, L * Hw, L * D
    F_fw = vf.view_factor_contour(front, wall) if th < math.pi - 1e-9 else 0.0
    F_bb = vf.view_factor_contour(back, bottom) if th > math.pi / 2 + 1e-9 else 0.0
    Qf, Tw = radiosity_rejection(A_r, eps_r, T_r, A_w, F_fw, eps_wall, T_wall)
    Qb, Tb = radiosity_rejection(A_r, eps_r, T_r, A_b, F_bb, 0.8)
    Q_free = 2 * eps_r * SIGMA * A_r * (T_r ** 4 - 3.0 ** 4)
    return dict(th=th, F_fw=F_fw, F_bb=F_bb, Qf=Qf, Qb=Qb, Q=Qf + Qb,
                eff=(Qf + Qb) / Q_free, Tw=Tw, Tb=Tb, Q_free=Q_free)


def main():
    print("=== Contour integration vs closed forms vs Monte Carlo (1e6 rays) ===")
    rng = np.random.default_rng(120)
    cases = [
        ("parallel 1x1, gap 1", vf.rectangle([0, 0, 0], [1, 0, 0], [0, 1, 0]),
         vf.rectangle([0, 0, 1], [0, 1, 0], [1, 0, 0]), vf.vf_parallel_rectangles(1, 1, 1)),
        ("parallel 2x0.5, gap 0.3", vf.rectangle([0, 0, 0], [2, 0, 0], [0, .5, 0]),
         vf.rectangle([0, 0, .3], [0, .5, 0], [2, 0, 0]), vf.vf_parallel_rectangles(2, .5, .3)),
        ("perpendicular l=1 w=2 h=3", vf.rectangle([0, 0, 0], [1, 0, 0], [0, 2, 0]),
         vf.rectangle([0, 0, 0], [0, 0, 3], [1, 0, 0]), vf.vf_perpendicular_rectangles(1, 2, 3)),
        ("perpendicular l=4 w=0.5 h=1", vf.rectangle([0, 0, 0], [4, 0, 0], [0, .5, 0]),
         vf.rectangle([0, 0, 0], [0, 0, 1], [4, 0, 0]), vf.vf_perpendicular_rectangles(4, .5, 1)),
    ]
    print(f"{'case':30s} {'closed form':>12s} {'contour':>12s} {'|diff|':>9s} {'MC':>9s} {'z':>6s}")
    for name, P1, P2, ref in cases:
        Fc = vf.view_factor_contour(P1, P2)
        Fm, sd = vf.view_factor_mc(P1, P2, 1_000_000, rng)
        print(f"{name:30s} {ref:12.9f} {Fc:12.9f} {abs(Fc - ref):9.1e} {Fm:9.5f} {(Fm - ref) / sd:6.2f}")

    print("\nCoaxial disks r1 = r2 = 1, gap 1 (exact 0.381966) approximated by n-gons:")
    exact = vf.vf_coaxial_disks(1, 1, 1)
    for n in (8, 32, 128):
        P1 = vf.regular_polygon([0, 0], 1, n, True, 0.0)
        P2 = vf.regular_polygon([0, 0], 1, n, False, 1.0)
        # Compare with n-gons of equal area so the error is the shape, not the area
        r = math.sqrt(2 * math.pi / (n * math.sin(2 * math.pi / n)))
        P1e = vf.regular_polygon([0, 0], r, n, True, 0.0)
        P2e = vf.regular_polygon([0, 0], r, n, False, 1.0)
        print(f"  n = {n:3d}: inscribed {vf.view_factor_contour(P1, P2):.6f}, "
              f"equal-area {vf.view_factor_contour(P1e, P2e):.6f}  (exact {exact:.6f})")

    print("\n=== Finite hinge length vs the 2D crossed-strings result (th = 90 deg, equal widths) ===")
    F2d = vf.vf_hinged_strips_2d(1, 1, math.pi / 2)
    print(f"  2D: 1 - sin(45 deg) = {F2d:.6f}")
    for Lw in (0.5, 1, 2, 5, 20, 100):
        P1 = vf.rectangle([0, 0, 0], [Lw, 0, 0], [0, 1, 0])
        P2 = vf.rectangle([0, 0, 0], [0, 0, 1], [Lw, 0, 0])
        Fc = vf.view_factor_contour(P1, P2)
        print(f"  L/W = {Lw:5g}: contour {Fc:.6f}, closed form {vf.vf_perpendicular_rectangles(Lw, 1, 1):.6f},"
              f" {100 * (1 - Fc / F2d):5.2f} % below 2D")

    print("\n=== Deployable radiator: L = 1.0 m hinge, W = 0.8 m, wall 1.2 m, bottom 1.0 m ===")
    print("    eps = 0.85, T_rad = 290 K, space 3 K, wall/bottom adiabatic MLI")
    t0 = time.time()
    print(f"{'th deg':>7s} {'F front-wall':>12s} {'F back-bot':>11s} {'Q front W':>10s} {'Q back W':>9s}"
          f" {'Q total W':>10s} {'vs free':>8s} {'T wall K':>9s} {'T bot K':>8s}")
    for deg in (90, 105, 120, 135, 150, 165, 180):
        r = evaluate(math.radians(deg))
        print(f"{deg:7d} {r['F_fw']:12.5f} {r['F_bb']:11.5f} {r['Qf']:10.2f} {r['Qb']:9.2f}"
              f" {r['Q']:10.2f} {100 * r['eff']:7.2f}% {r['Tw']:9.1f} {r['Tb']:8.1f}")
    print(f"  free-space two-sided rejection: {r['Q_free']:.2f} W  ({time.time() - t0:.2f} s for 7 angles)")

    opt = minimize_scalar(lambda t: -evaluate(t)["Q"], bounds=(math.radians(95), math.radians(175)),
                          method="bounded", options={"xatol": 1e-6})
    ro = evaluate(opt.x)
    print(f"\n  optimum deployment angle {math.degrees(opt.x):.2f} deg: {ro['Q']:.2f} W "
          f"({100 * ro['eff']:.2f} % of free space)")

    # Same problem with a square wall and bottom, where symmetry puts the optimum at 135 deg
    sym = minimize_scalar(lambda t: -evaluate(t, Hw=1.0, D=1.0)["Q"],
                          bounds=(math.radians(95), math.radians(175)), method="bounded",
                          options={"xatol": 1e-7})
    print(f"  symmetric check (wall = bottom = 1.0 m): optimum {math.degrees(sym.x):.4f} deg (expect 135)")

    print("\n=== Hot case: wall is a sunlit MLI outer layer held at 330 K (eps 0.8), radiator shaded ===")
    print(f"{'th deg':>7s} {'Q front W':>10s} {'Q back W':>9s} {'Q total W':>10s} {'vs free':>8s}")
    for deg in (90, 105, 120, 135, 150, 165, 180):
        r = evaluate(math.radians(deg), T_wall=330.0)
        print(f"{deg:7d} {r['Qf']:10.2f} {r['Qb']:9.2f} {r['Q']:10.2f} {100 * r['eff']:7.2f}%")
    hot = minimize_scalar(lambda t: -evaluate(t, T_wall=330.0)["Q"],
                          bounds=(math.radians(95), math.radians(179.9)), method="bounded",
                          options={"xatol": 1e-6})
    rh = evaluate(hot.x, T_wall=330.0)
    print(f"  hot-case optimum {math.degrees(hot.x):.2f} deg: {rh['Q']:.2f} W; "
          f"at the cold-case optimum {math.degrees(opt.x):.2f} deg: "
          f"{evaluate(opt.x, T_wall=330.0)['Q']:.2f} W")

    print("\n=== Radiator width to reject 300 W at 290 K (hinge 1.0 m) ===")
    print(f"{'th deg':>7s} {'cold W m':>9s} {'hot W m':>9s}")
    for deg in (90.0, round(math.degrees(opt.x), 2), 150.0, round(math.degrees(hot.x), 2), 180.0):
        th = math.radians(deg)
        w_c = brentq(lambda w: evaluate(th, W=w)["Q"] - 300.0, 0.05, 3.0, xtol=1e-9)
        w_h = brentq(lambda w: evaluate(th, W=w, T_wall=330.0)["Q"] - 300.0, 0.05, 3.0, xtol=1e-9)
        print(f"{deg:7.2f} {w_c:9.4f} {w_h:9.4f}")
    Wfree = 300.0 / (2 * 0.85 * SIGMA * 1.0 * (290.0 ** 4 - 3.0 ** 4))
    print(f"  free space: {Wfree:.4f} m")


if __name__ == "__main__":
    main()
