# Astron Built this AP
# Project 102 | Orbital mechanics / Numerical methods | Spherical harmonic gravity: pole-safe normalized Cunningham recursion and omission error
# Author: Aditya (aditya-astron)
# Date: 2026-12-13 IST
"""
Study:
1. Normalized Legendre functions: scipy cross-check and orthonormality.
2. Cunningham vs spherical gradient vs finite differences, Laplace check.
3. Behaviour approaching the pole (naive cos(phi), exact cos(phi), V/W).
4. Closed-form omission error checked exactly on a Gauss grid.
5. Degree needed for a given acceleration accuracy vs altitude.
"""
import time

import numpy as np
from scipy.special import factorial, lpmv

import gravity as g


def rel(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def section1():
    print("1. Normalized associated Legendre functions")
    t = np.linspace(-0.999, 0.999, 41)
    P = g.legendre_normalized(30, t)
    err = 0.0
    for n in range(31):
        for m in range(n + 1):
            N = np.sqrt((2 - (m == 0)) * (2 * n + 1) * factorial(n - m) / factorial(n + m))
            ref = N * (-1) ** m * lpmv(m, n, t)
            err = max(err, np.max(np.abs(P[n, m] - ref)) / max(1.0, np.max(np.abs(ref))))
    print(f"   vs scipy lpmv (n <= 30, 41 latitudes): max error {err:.1e}")
    for nmax in (100, 360):
        tq, w = np.polynomial.legendre.leggauss(nmax + 1)
        P = g.legendre_normalized(nmax, tq)
        worst = 0.0
        for m in (0, 1, nmax // 3, nmax):
            G = 0.5 * np.einsum("ik,jk,k->ij", P[m:, m], P[m:, m], w)
            worst = max(worst, np.max(np.abs(G - (2.0 if m else 1.0) * np.eye(nmax + 1 - m))))
        print(f"   orthonormality on {nmax + 1}-point Gauss grid, nmax {nmax:4d}: "
              f"max |Gram - I| {worst:.1e}")
    print()


def section2():
    print("2. Acceleration: two recursions, finite differences, Laplace")
    C, S = g.kaula_field(120, seed=21)
    rng = np.random.default_rng(5)
    p = rng.normal(size=(200, 3))
    p = p / np.linalg.norm(p, axis=1)[:, None] * (g.R_EARTH + 300e3)
    t0 = time.perf_counter()
    a1, U1 = g.accel_spherical(p, C, S)
    t1 = time.perf_counter()
    a2, U2 = g.accel_cunningham(p, C, S)
    t2 = time.perf_counter()
    pert = a2 - g.accel_cunningham(p, C[:1, :1], S[:1, :1])[0]
    print(f"   degree 120 Kaula field, 200 points at 300 km")
    print(f"   Cunningham vs spherical: |da| max {np.max(np.abs(a1 - a2)):.1e} m/s^2 "
          f"(perturbation max {np.max(np.abs(pert)):.2e}), dU/U {np.max(np.abs(U1 - U2) / U1):.1e}")
    print(f"   vectorized time: spherical {1e3 * (t1 - t0):.0f} ms, Cunningham {1e3 * (t2 - t1):.0f} ms")
    h = 2.0
    worst_g, worst_l = 0.0, 0.0
    for x in p[:6]:
        a = g.accel_cunningham(x, C, S)[0]
        grad = np.empty(3)
        tr = 0.0
        for k in range(3):
            e = np.zeros(3)
            e[k] = h
            grad[k] = (g.accel_cunningham(x + e, C, S)[1] - g.accel_cunningham(x - e, C, S)[1]) / (2 * h)
            e[k] = 50.0
            tr += (g.accel_cunningham(x + e, C, S)[0][k] - g.accel_cunningham(x - e, C, S)[0][k]) / 100.0
        worst_g = max(worst_g, np.max(np.abs(grad - a)))
        worst_l = max(worst_l, abs(tr) / (g.GM_EARTH / np.linalg.norm(x) ** 3))
    print(f"   central-difference grad U (h = 2 m) vs a: max {worst_g:.1e} m/s^2")
    print(f"   trace of gravity gradient / (GM/r^3): max {worst_l:.1e}")
    print()


def section3():
    print("3. Approaching the north pole (degree 120, r = 7000 km, along +x)")
    C, S = g.kaula_field(120, seed=21)
    r = 7.0e6
    ref = g.accel_cunningham(np.array([0.0, 0.0, r]), C, S)[0]
    print(f"   V/W recursion exactly on the axis: a = [{ref[0]:.6e}, {ref[1]:.6e}, {ref[2]:.6e}]")
    print(f"   {'offset':>8s}  {'naive cos(phi)':>15s}  {'exact cos(phi)':>15s}  {'V/W':>9s}   (|a - a_VW(offset)| / |a_h|)")
    for d in (1e4, 1e2, 1.0, 1e-2, 1e-4, 1e-6, 0.0):
        x = np.array([d, 0.0, np.sqrt(r * r - d * d)])
        aw = g.accel_cunningham(x, C, S)[0]
        ah = np.hypot(aw[0], aw[1])
        with np.errstate(all="ignore"):
            ae = g.accel_spherical(x, C, S)[0]
            # naive: cos(phi) rebuilt from sin(phi) inside the Legendre recursion
            t = x[2] / r
            un = np.sqrt(max(0.0, 1 - t * t))
            P = g.legendre_normalized(121, np.array([t]), np.array([un]))[..., 0]
            an = _spherical_from_P(x, C, S, P, un)
        e1 = np.linalg.norm(an - aw) / ah
        e2 = np.linalg.norm(ae - aw) / ah
        print(f"   {d:8.0e}  {e1:15.1e}  {e2:15.1e}  {'finite' if np.all(np.isfinite(aw)) else 'nan':>9s}")
    print("   nan: the exact variant divides by cos(phi) = 0 on the axis; the naive")
    print("   variant rebuilds cos(phi) = sqrt(1 - sin^2 phi), which carries a relative")
    print("   error ~1e-16 / cos^2(phi) and rounds to zero below ~1e-8 rad (~0.1 m here).")
    print()


def _spherical_from_P(x, C, S, P, u):
    """Spherical gradient with a supplied Legendre table (for the naive case)."""
    nmax = C.shape[0] - 1
    r = np.linalg.norm(x)
    t = x[2] / r
    lam = np.arctan2(x[1], x[0])
    rho = g.R_EARTH / r
    dUr = dUphi = dUlam = 0.0
    tanphi = t / u
    for m in range(nmax + 1):
        cm, sm = np.cos(m * lam), np.sin(m * lam)
        k = 0.5 if m == 0 else 1.0
        for n in range(m, nmax + 1):
            c, s = C[n, m], S[n, m]
            if c == 0.0 and s == 0.0:
                continue
            rn = rho**n
            trig = c * cm + s * sm
            dP = np.sqrt(k * (n - m) * (n + m + 1)) * P[n, m + 1] - m * tanphi * P[n, m]
            dUr += -(n + 1) * rn * P[n, m] * trig
            dUphi += rn * dP * trig
            dUlam += rn * P[n, m] * m * (-c * sm + s * cm)
    gg = g.GM_EARTH / r**2
    ar, aphi, alam = gg * dUr, gg * dUphi, gg * dUlam / u
    cl, sl = np.cos(lam), np.sin(lam)
    return np.array([(u * ar - t * aphi) * cl - sl * alam,
                     (u * ar - t * aphi) * sl + cl * alam,
                     t * ar + u * aphi])


def section4():
    print("4. Omission error: closed form vs exact quadrature (degree 120 field)")
    nmax = 120
    C, S = g.kaula_field(nmax, seed=21)
    r = g.R_EARTH + 400e3
    pos, w = g.gauss_sphere_grid(nmax + 2, 2 * nmax + 4, r)
    print(f"   r = R + 400 km, {len(w)} grid points")
    for nlo in (21, 41, 71):
        Ct, St = C.copy(), S.copy()
        Ct[:nlo] = 0.0
        St[:nlo] = 0.0
        a = g.accel_cunningham(pos, Ct, St)[0]
        grid = np.sqrt(np.sum(w * np.sum(a * a, axis=1)))
        form = g.omission_rms(C, S, r, nlo)
        print(f"   degrees {nlo:3d}..{nmax}: grid RMS {grid:.6e}, formula {form:.6e}, "
              f"ratio - 1 = {grid / form - 1:+.1e}, max |a| {np.sqrt(np.max(np.sum(a * a, axis=1))):.2e}")
    print()


def section5():
    print("5. Degree needed for an RMS omission below a target (ideal Kaula field)")
    alts = (300e3, 400e3, 800e3, 1500e3, 20200e3, 35786e3)
    targets = (1e-5, 1e-6, 1e-7, 1e-8)
    print(f"   {'altitude km':>11s} " + " ".join(f"{t:>8.0e}" for t in targets)
          + "   J2 peak    RMS n>=3")
    for h in alts:
        r = g.R_EARTH + h
        row = []
        for tgt in targets:
            n = 2
            while g.kaula_omission_rms(r, n + 1) > tgt:
                n += 1
            row.append(n)
        aj2 = 3 * np.sqrt(5) * abs(g.EGM2008_LOW[(2, 0)][0]) * g.GM_EARTH / r**2 * (g.R_EARTH / r) ** 2
        print(f"   {h / 1e3:11.0f} " + " ".join(f"{n:8d}" for n in row)
              + f"   {aj2:.2e}   {g.kaula_omission_rms(r, 3):.2e}")
    print("   (table entries are the truncation degree N; J2 accel is the peak J2")
    print("    term, 3 sqrt(5)|C20| GM R^2/r^4, for scale)")
    print()


if __name__ == "__main__":
    section1()
    section2()
    section3()
    section4()
    section5()
