# Astron Built this AP
# Project 100 | Rocket propulsion | Combustion chamber acoustic modes, temperature stratification and injector baffles
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Chamber acoustics study for a 300 mm diameter, 350 mm long chamber with
hot-gas sound speed 1250 m/s (LOX/kerosene class, ~3500 K, gamma 1.2).

  A. Verification: Bessel zeros, FV order, 3-D vs 2-D assembly, sector modes
  B. Temperature-stratified chamber: exact Bessel/cosine and shooting checks
  C. Cold injector zone: shift and trapping of transverse modes
  D. Radial blade baffles: 1T branches, compartment modes, face velocity
  E. Grid convergence of the baffle results

Takes about 5 minutes on two cores (D and E are 3-D eigen-solves).
"""
import time
import numpy as np
from scipy.optimize import brentq

import chamber_modes as C

R, L, CH = 0.15, 0.35, 1250.0          # m, m, m/s
TWO_PI = 2 * np.pi


def order(e):
    e = np.abs(np.asarray(e))
    return np.log2(e[:-1] / e[1:])


def section_a():
    print("A. Verification")
    ref = {(1, 1): 1.8411837813, (2, 1): 3.0542369282, (0, 1): 3.8317059702,
           (3, 1): 4.2011889412, (1, 2): 5.3314427735}
    for (m, n), a in ref.items():
        print(f"   J'_{m} zero {n}: {C.jnp_zero(m, n):.10f}  table {a:.10f}")
    print(f"   J'_1.5 zero 1 (120 deg sector): {C.jnp_zero(1.5, 1):.10f}")

    # 2-D (r, z) FV at continuous m against the closed cylinder, R = 1, L = 2
    a11 = C.jnp_zero(1, 1)
    exact = [a11, np.hypot(a11, np.pi / 2), C.jnp_zero(0, 1)]
    errs = []
    for N in (8, 16, 32, 64):
        res = []
        for m2, k in ((1.0, 0), (1.0, 1), (0.0, None)):
            K, M = C.assemble_rz(1.0, 2.0, N, 2 * N, m2)
            lam, _ = C.lowest_modes(K, M, 6)
            w = np.sqrt(lam)
            if k is not None:
                res.append(w[k])
            else:                     # first m = 0 mode with radial structure
                res.append(min(w, key=lambda x: abs(x - exact[2])))
        errs.append(np.array(res) - exact)
    errs = np.array(errs)
    print("   2-D FV vs analytic (R = 1, L = 2), error in kR for 1T, 1T1L, 1R:")
    for N, e in zip((8, 16, 32, 64), errs):
        print(f"     Nr = {N:3d}: {e[0]: .3e} {e[1]: .3e} {e[2]: .3e}")
    print("     observed order (last pair):", np.round(order(errs[-2:, :]).ravel(), 2))

    # 3-D assembly equals the union of 2-D problems with the discrete theta eigenvalue
    g = C.Grid3(1.0, 1.5, 8, 12, 10)
    K, M = C.assemble_3d(g)
    lam3, _ = C.lowest_modes(K, M, 16)
    pool = []
    for m in range(g.Nth // 2 + 1):
        m2 = (2 - 2 * np.cos(m * g.dth)) / g.dth**2
        K2, M2 = C.assemble_rz(1.0, 1.5, 8, 10, m2)
        l2, _ = C.lowest_modes(K2, M2, 8)
        pool += list(l2) * (1 if m in (0, g.Nth // 2) else 2)
    pool = np.sort(pool)[:16]
    print(f"   3-D vs 2-D-per-m eigenvalues, max |diff| = {np.abs(lam3 - pool).max():.1e}")

    # full-length blades: sector modes J'_nu with nu = N/2 (or 1R if lower)
    print("   full-length blades, lowest non-constant kR (theta-r plane):")
    for Nb in (3, 4, 6):
        ex = min(C.jnp_zero(Nb / 2, 1), C.jnp_zero(0, 1))
        e = []
        for Nr in (16, 32, 64):
            g = C.Grid3(1.0, 1.0, Nr, 3 * Nr // 2 if Nb != 4 else 2 * Nr, 1)
            K, M = C.assemble_3d(g, n_blades=Nb, Lb=1.0)
            lam, _ = C.lowest_modes(K, M, Nb + 1)
            e.append(np.sqrt(lam[Nb]) - ex)
        print(f"     N = {Nb}: exact {ex:.6f}, errors {e[0]: .2e} {e[1]: .2e} {e[2]: .2e}"
              f", order {order(e)[-1]:.2f}  (N-fold zero mode = sealed sectors)")


def section_b():
    print("\nB. Stratified chamber checks (c0 = 625 m/s at the face, 1250 m/s hot)")
    for Lc in (L, 0.10):
        prof = C.Profile(625.0, CH, Lc)
        ex = C.longitudinal_exact(prof, L, 100, 60000)[:3]
        sh = C.axial_shooting(prof, L, 0.0, 100, 60000)[:3]
        print(f"   Lc = {Lc:.2f} m, longitudinal: exact {np.round(ex / TWO_PI, 4)} Hz,"
              f" shooting - exact max {np.abs(sh - ex).max() / TWO_PI:.1e} Hz")
        e = []
        for N in (175, 350, 700, 1400):
            lam, _, _ = C.axial_fv(prof, L, 0.0, N, 4)
            e.append((np.sqrt(lam[1:4]) - ex) / ex)
        e = np.array(e)
        print("     FV relative error 1L/2L/3L at Nz = 175..1400:")
        for N, r in zip((175, 350, 700, 1400), e):
            print(f"       {N:5d}: {r[0]: .2e} {r[1]: .2e} {r[2]: .2e}")
        print("       order:", np.round(order(e[-2:]).ravel(), 2))
    prof = C.Profile(625.0, CH, 0.10)
    kT = C.jnp_zero(1, 1) / R
    sh = C.axial_shooting(prof, L, kT, 1000, 40000)[:2]
    e = []
    for N in (175, 350, 700, 1400):
        lam, _, _ = C.axial_fv(prof, L, kT, N, 3)
        e.append((np.sqrt(lam[:2]) - sh) / sh)
    e = np.array(e)
    print(f"   1T and 1T1L, Lc = 0.10 m: shooting {np.round(sh / TWO_PI, 3)} Hz, FV rel. error"
          f" at 1400: {e[-1][0]: .1e} {e[-1][1]: .1e}, order {np.round(order(e[-2:]).ravel(), 2)}")


def section_c():
    print("\nC. Cold injector zone: c^2 (temperature) linear from c0 at the face to 1250 m/s at Lc")
    modes = [("1L", 0, 0), ("1T", 1, 1), ("2T", 2, 1), ("1R", 0, 1)]
    print("   c0     Lc    " + "  ".join(f"{n:>14s}" for n, _, _ in modes)
          + "   1T(c_avg)  2T(c_avg)")
    for c0, Lc in ((CH, 0.0), (900.0, 0.05), (900.0, 0.10), (900.0, 0.15),
                   (625.0, 0.05), (625.0, 0.10), (625.0, 0.15)):
        prof = C.Profile(c0, CH, Lc)
        cells = []
        for name, m, n in modes:
            kT = 0.0 if n == 0 else C.jnp_zero(m, n) / R
            lam, vec, zc = C.axial_fv(prof, L, kT, 1400, 3)
            i = 1 if n == 0 else 0
            Z = np.abs(vec[:, i])
            cells.append(f"{np.sqrt(lam[i]) / TWO_PI:7.1f} ({Z[-1] / Z.max():.2f})")
        cavg = np.sqrt(prof.c2(zc)).mean()
        est = [C.jnp_zero(m, 1) * cavg / (TWO_PI * R) for m in (1, 2)]
        print(f"   {c0:5.0f} {Lc:5.2f}  " + "  ".join(cells)
              + f"   {est[0]:8.1f}  {est[1]:8.1f}")
    print("   (number in brackets: |p| at the nozzle end / peak |p|; peak is at the face)")


def solve_case(g, Nb, Lb, nev=14):
    K, M = C.assemble_3d(g, lambda z: CH**2 + 0 * z, Nb, Lb)
    mask = C.blade_mask(g, Nb, Lb)
    lam, vec = C.lowest_modes(K, M, nev, (CH / R)**2)
    out = []
    for i in range(1, nev):
        m, am, ez, face = C.mode_metrics(g, vec[:, i], mask, Lb)
        out.append((np.sqrt(lam[i]) / TWO_PI, m, am, ez, face))
    return out


def branches(modes, Nb, fmax=3200.0):
    """Distinct-frequency modes with dominant |m| = 1, then the lowest
    compartment-localised mode with 2 <= |m| <= N/2. With N = 3 the
    out-of-phase sector patterns are pure m = 1 (m = 2 aliases to -1), so
    that column only exists for N >= 4."""
    m1, seen = [], []
    for f, m, am, ez, face in modes:
        if m == 1 and f < fmax and all(abs(f - s) > 0.5 for s in seen):
            m1.append((f, ez, face)); seen.append(f)
    hi = [(f, m, ez) for f, m, am, ez, face in modes if 2 <= m <= Nb // 2 and ez > 0.8]
    return m1, (hi[0] if hi else None)


def section_d(g):
    print(f"\nD. Radial blade baffles from the injector face, grid {g.Nr}x{g.Nth}x{g.Nz}")
    print("   uniform: 1L %.1f, 1T %.1f, 1T1L %.1f, 2T %.1f, 1R %.1f Hz" % tuple(
        C.cylinder_freq(m, n, q, R, L, CH) for m, n, q in
        ((0, 0, 1), (1, 1, 0), (1, 1, 1), (2, 1, 0), (0, 1, 0))))
    t0 = time.time()
    base = solve_case(g, 0, 0.0)
    m1, _ = branches(base, 0)
    print("   3-D unbaffled: 1T %.1f, 1T1L %.1f Hz (face u_T ratio %.3f)" % (m1[0][0], m1[1][0], m1[0][2]))
    print("   N  Lb/R  c/4Lb |  m=1 branch 1: f, Ez, u_face | m=1 branch 2: f, Ez, u_face |"
          " compartment 2<=|m|<=N/2: f, m")
    fits = []
    for Nb in (3, 4, 6):
        for Lb in (0.025, 0.05, 0.075, 0.10, 0.15, 0.20):
            m1, hi = branches(solve_case(g, Nb, Lb), Nb)
            s = f"   {Nb}  {Lb / R:4.2f}  {CH / (4 * Lb):5.0f} |"
            for f, ez, face in m1[:2]:
                s += f"   {f:7.1f}  {ez:4.2f}  {face:4.2f}       |"
            s += f"   {hi[0]:7.1f}  {hi[1]}" if hi else "   -"
            print(s, flush=True)
            if Lb >= 0.15:
                fits.append((Nb, Lb, m1[0][0], hi[0] if hi else np.nan))
    print("   end correction from c/(4 (Lb + d)) on the compartment-dominated modes:")
    for Nb, Lb, f1, f2 in fits:
        d1 = CH / (4 * f1) - Lb
        d2 = CH / (4 * f2) - Lb if np.isfinite(f2) else np.nan
        print(f"     N = {Nb}, Lb = {Lb:.2f} m: d(m=1) = {d1 * 1e3:5.1f} mm ({d1 / R:.2f} R)"
              + (f", d(m>=2) = {d2 * 1e3:5.1f} mm ({d2 / R:.2f} R)" if np.isfinite(d2) else ""))
    print(f"   (3-D solves took {time.time() - t0:.0f} s)")


def section_e():
    print("\nE. Grid convergence, N = 4 blades")
    grids = [(10, 24, 28), (15, 36, 42), (20, 48, 56)]
    for Lb in (0.05, 0.15):
        vals = []
        for nr, nt, nz in grids:
            g = C.Grid3(R, L, nr, nt, nz)
            m1, hi = branches(solve_case(g, 4, Lb), 4)
            vals.append([m1[0][0], m1[1][0], hi[0] if hi else np.nan])
        v = np.array(vals)
        # h = 1/Nr ratios 2 : 4/3 : 1; fit f = f0 + A h^p on the three grids
        h = np.array([1 / g[0] for g in grids])
        for j, name in enumerate(("m=1 branch 1", "m=1 branch 2", "m=2 compartment")):
            if not np.all(np.isfinite(v[:, j])):
                continue
            r = lambda p: ((v[0, j] - v[1, j]) / (h[0]**p - h[1]**p)
                           - (v[1, j] - v[2, j]) / (h[1]**p - h[2]**p))
            try:
                p = brentq(r, 0.5, 4.0)
                A = (v[1, j] - v[2, j]) / (h[1]**p - h[2]**p)
                f0 = v[2, j] - A * h[2]**p
                tail = f"order {p:.2f}, extrapolated {f0:.1f} Hz, fine-grid error {v[2, j] - f0:+.1f} Hz"
            except ValueError:
                tail = "non-monotone"
            print(f"   Lb = {Lb:.2f} {name}: {v[0, j]:.1f} {v[1, j]:.1f} {v[2, j]:.1f} Hz  {tail}")


if __name__ == "__main__":
    section_a()
    section_b()
    section_c()
    section_d(C.Grid3(R, L, 20, 48, 56))
    section_e()
