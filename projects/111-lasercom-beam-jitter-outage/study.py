# Astron Built this AP
# Project 111 | Laser communication | Truncated Gaussian transmit beam under pointing jitter
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
Transmit beam design for a small 1550 nm terminal (D = 40 mm, 20 %
linear obscuration) that body-points with jitter of a few to tens of
microradians. Which beam maximises the gain the link holds 99.9 % of the
time, and how much is lost by the usual designs: Klein-Degnan (alpha =
1.0745 here, ignores pointing), the untruncated-Gaussian rule
th_d = 2 sigma sqrt(ln 1/p), and a mean-received-power optimum?

    python3 study.py        (about 3 minutes)
"""
import numpy as np
from scipy.interpolate import CubicSpline

from beam import (best_alpha_mean, best_alpha_outage, best_defocus_outage,
                  curvature, db, gain, ideal_alpha, klein_degnan_opt,
                  outage_gain, theta_quantile)

LAM = 1550e-9
D = 0.040
GAMMA = 0.2
G_AREA = 4 * np.pi * (np.pi * D**2 / 4) / LAM**2   # 4 pi A / lambda^2
URAD = 1e-6
TO_X = np.pi * D / LAM                               # X per radian
NEP = 10 * np.log10(np.e)


def dbi(g):
    return db(G_AREA * g)


def half_width_e2(alpha, psi=0.0):
    """Far-field angle where g first drops to g(0)/e^2 [urad]."""
    Xg = np.linspace(0, 40, 40001)
    gg = gain(alpha, GAMMA, Xg, psi)
    return Xg[np.argmax(gg < gg[0] * np.exp(-2))] / TO_X / URAD


def main():
    a_kd0, g_kd0 = klein_degnan_opt(0.0)
    a_kd, g_kd = klein_degnan_opt(GAMMA)
    print(f"Terminal: lambda 1550 nm, D {D*1e3:.0f} mm, gamma {GAMMA}, "
          f"lambda/D {LAM/D/URAD:.2f} urad, 4piA/lambda^2 {db(G_AREA):.2f} dB")
    print(f"Klein-Degnan optimum: gamma 0   alpha {a_kd0:.4f}  g {g_kd0:.4f}")
    print(f"                      gamma 0.2 alpha {a_kd:.4f}  g {g_kd:.4f} "
          f"({dbi(g_kd):.2f} dBi peak, 1/e^2 half-width "
          f"{half_width_e2(a_kd):.1f} urad)")
    c = curvature(a_kd, GAMMA)
    print(f"  on-axis curvature c = {c:.4f}: pointing loss ~ {NEP*c:.3f} X^2 dB")

    p = 1e-3
    print(f"\nA. Zero bias, p = {p:g}. Penalties are dB below the waist-only optimum;"
          "\n   'defocus' is the joint (alpha, psi) optimum and its gain over it.")
    print(" sigma X_sig | a_opt G_p dBi | KD   ideal  mean | "
          "alpha  psi  G_p dBi  +dB | no-obsc")
    for s_urad in (2, 4, 6, 8, 10, 15, 20):
        xs = s_urad * URAD * TO_X
        xp = theta_quantile(xs, 0.0, p)
        a_o, g_o = best_alpha_outage(GAMMA, xs, 0.0, p)
        pen_kd = db(g_o / outage_gain(a_kd, GAMMA, xs, 0.0, p))
        pen_id = db(g_o / outage_gain(max(ideal_alpha(xp), 0.4), GAMMA, xs, 0.0, p))
        a_m, _ = best_alpha_mean(GAMMA, xs, 0.0)
        pen_m = db(g_o / outage_gain(a_m, GAMMA, xs, 0.0, p))
        a_d, s_d, g_d = best_defocus_outage(GAMMA, xs, 0.0, p)
        _, g_free = best_alpha_outage(0.0, xs, 0.0, p)
        print(f" {s_urad:4.0f} {xs:5.3f} | {a_o:5.3f} {dbi(g_o):6.2f} | "
              f"{pen_kd:5.2f} {pen_id:5.2f} {pen_m:5.2f} | "
              f"{a_d:5.3f} {s_d:5.2f} {dbi(g_d):6.2f} {db(g_d/g_o):5.2f} | "
              f"{dbi(g_free):6.2f}")

    print(f"\nB. Bias = sigma, p = {p:g} (waist only)")
    print(" sigma  bias | a_opt G_p dBi | KD pen  ideal a  pen")
    for s_urad in (2, 4, 6, 8, 10):
        xs = s_urad * URAD * TO_X
        xp = theta_quantile(xs, xs, p)
        a_o, g_o = best_alpha_outage(GAMMA, xs, xs, p)
        a_id = max(ideal_alpha(xp), 0.4)
        print(f" {s_urad:4.0f} {s_urad:5.0f} | {a_o:5.3f} {dbi(g_o):6.2f} | "
              f"{db(g_o/outage_gain(a_kd, GAMMA, xs, xs, p)):6.2f}  {a_id:6.3f} "
              f"{db(g_o/outage_gain(a_id, GAMMA, xs, xs, p)):5.2f}")

    print("\nC. Small-jitter check at KD alpha (zero bias, p = 1e-3):")
    for s_urad in (0.5, 1, 2):
        xp = theta_quantile(s_urad * URAD * TO_X, 0.0, p)
        exact = -db(gain(a_kd, GAMMA, xp)[0] / g_kd)
        print(f"  sigma {s_urad:3.1f} urad: Xp {xp:.4f}  exact {exact:.5f} dB  "
              f"c Xp^2 {NEP*c*xp**2:.5f} dB")

    s, b = 8 * URAD, 4 * URAD
    xs, xb = s * TO_X, b * TO_X
    a_m, _ = best_alpha_mean(GAMMA, xs, xb)
    print(f"\nD. Design point: sigma {s/URAD:.0f} urad/axis, bias {b/URAD:.0f} urad "
          f"(mean-power optimum alpha {a_m:.3f})")
    print("    p     a_opt  hw urad G_p dBi | alpha  psi  hw urad G_p dBi | "
          "KD pen  mean pen")
    for pp in (1e-2, 1e-3, 1e-4, 1e-5):
        a_o, g_o = best_alpha_outage(GAMMA, xs, xb, pp)
        a_d, s_d, g_d = best_defocus_outage(GAMMA, xs, xb, pp)
        g_best = max(g_o, g_d)
        print(f"  {pp:6.0e}  {a_o:5.3f}  {half_width_e2(a_o):6.1f} {dbi(g_o):6.2f} | "
              f"{a_d:5.3f} {s_d:5.2f} {half_width_e2(a_d, s_d):6.1f} {dbi(g_d):6.2f} | "
              f"{db(g_best/outage_gain(a_kd, GAMMA, xs, xb, pp)):6.2f}  "
              f"{db(g_best/outage_gain(a_m, GAMMA, xs, xb, pp)):6.2f}")

    pp = 1e-3
    a_d, s_d, g_d = best_defocus_outage(GAMMA, xs, xb, pp)
    rng = np.random.default_rng(111)
    n = 4_000_000
    th = np.hypot(xb + xs * rng.standard_normal(n), xs * rng.standard_normal(n))
    Xg = np.linspace(0, th.max() * 1.01, 6001)
    g_mc = CubicSpline(Xg, gain(a_d, GAMMA, Xg, s_d))(th)
    g_kd_mc = CubicSpline(Xg, gain(a_kd, GAMMA, Xg))(th)
    frac = np.mean(g_mc < g_d)
    se = np.sqrt(pp * (1 - pp) / n)
    print(f"\nE. Monte Carlo, {n} pointing draws, design point p = 1e-3 "
          f"(alpha {a_d:.4f}, psi {s_d:.3f}):")
    print(f"  P(g < g_p) = {frac:.6f} (target {pp:g}, z = {(frac-pp)/se:+.2f})")
    print(f"  empirical 1e-3 quantile {dbi(np.quantile(g_mc, pp)):.3f} dBi "
          f"vs {dbi(g_d):.3f} predicted; KD beam {dbi(np.quantile(g_kd_mc, pp)):.3f} "
          f"vs {dbi(outage_gain(a_kd, GAMMA, xs, xb, pp)):.3f}")
    print(f"  mean gain: designed {dbi(g_mc.mean()):.3f} dBi, KD {dbi(g_kd_mc.mean()):.3f} dBi")


if __name__ == "__main__":
    main()
