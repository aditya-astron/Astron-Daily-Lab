# Astron Built this AP
# Project 079 | Orbital mechanics | Frozen-orbit eccentricity under J2 and J3
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
"""
Frozen orbit for a 700 km sun-synchronous mission, checked against a
Cartesian J2+J3 propagation, plus the injection tolerance and the burn that
moves a circular injection onto the frozen point.
"""
import numpy as np

from frozen import (DAY, MU, RE, apsidal_rate, fit_circle, frozen_e_exact,
                    frozen_e_first_order, osculating_start,
                    propagate_mean, propagate_osc, rev_averages,
                    sso_inclination)

ALT = 700.0


def phase_period(t, x, y, xc, yc):
    """Circulation period from a straight-line fit to the unwrapped angle."""
    ang = np.unwrap(np.arctan2(y - yc, x - xc))
    rate = np.polyfit(t, ang, 1)[0]
    return 2 * np.pi / abs(rate)


def survey():
    print("SSO frozen orbits (mean elements, J2 + J3)")
    print("  alt km   i deg     e_f first   e_f exact   2a e_f km  w-period d")
    for alt in (400, 500, 600, 700, 800, 1000, 1200):
        a = RE + alt
        i = sso_inclination(a)
        e1, ex = frozen_e_first_order(a, i), frozen_e_exact(a, i)
        P = 2 * np.pi / abs(apsidal_rate(a, i, ex)) / DAY
        print(f"  {alt:6.0f}  {np.degrees(i):7.3f}  {e1:.7e}  {ex:.7e}  {2*a*ex:8.3f}  {P:8.2f}")
    print()
    a = RE + ALT
    print(f"Inclination sweep at {ALT:.0f} km")
    print("  i deg    e_f first    e_f exact    exact/first-1   w-period d")
    for ideg in (30, 50, 63.0, 63.3, 63.4, 63.5, 70, 90, 98.188, 110):
        i = np.radians(ideg)
        e1, ex = frozen_e_first_order(a, i), frozen_e_exact(a, i)
        P = 2 * np.pi / abs(apsidal_rate(a, i, e1)) / DAY
        print(f"  {ideg:7.3f}  {e1:.6e}  {ex:.6e}  {ex/e1 - 1:+.2e}  {P:10.1f}")
    print("  (the exact root tracks first order until the J2 term that sets it"
          " vanishes at 63.43 deg)\n")


def run_case(label, a, xi_m, zeta_m, i, t_end, r0=None, v0=None):
    if r0 is None:
        r0, v0, iters = osculating_start(a, xi_m, zeta_m, i)
    else:
        iters = 0
    sol = propagate_osc(r0, v0, t_end)
    A = rev_averages(sol)
    r_apex = np.linalg.norm(sol.y_events[1][:, :3], axis=1)
    return sol, A, r_apex, iters


def truth_checks():
    a = RE + ALT
    i = sso_inclination(a)
    ef = frozen_e_exact(a, i)
    wdot = apsidal_rate(a, i, ef)
    P = 2 * np.pi / abs(wdot)
    print(f"Design point: h = {ALT:.0f} km, a = {a:.3f} km, i = {np.degrees(i):.4f} deg")
    print(f"  frozen e first order  {frozen_e_first_order(a, i):.9e}")
    print(f"  frozen e exact        {ef:.9e}   (w = 90 deg)")
    print(f"  apsidal period        {P/DAY:.3f} d\n")

    print("Cartesian J2+J3 truth, one apsidal period, rev-averaged elements")
    _, Af, rf, it_f = run_case("frozen", a, 0.0, ef, i, P)
    dev = np.hypot(Af[:, 2], Af[:, 3] - ef)
    print(f"  frozen start ({it_f} start iterations, {len(Af)} revs)")
    print(f"    max |e_vec - e_f|        {dev.max():.3e}  ({dev.max()/ef*100:.4f} % of e_f)")
    print(f"    apex radius swing        {np.ptp(rf)*1e3:.2f} m")
    print(f"    mean a swing             {np.ptp(Af[:, 1])*1e3:.3f} m")

    _, Ac, rc, it_c = run_case("circular", a, 0.0, 0.0, i, P)
    t = Ac[:, 0]
    xc, yc, R = fit_circle(Ac[:, 2], Ac[:, 3])
    Pn = phase_period(t, Ac[:, 2], Ac[:, 3], xc, yc)
    print(f"  circular start (mean e = 0, {it_c} start iterations)")
    print(f"    fitted centre            ({xc:.2e}, {yc:.9e})")
    print(f"    centre vs mean theory    {(yc - ef)/ef*100:+.4f} %")
    print(f"    fitted radius            {R:.9e}  ({(R - ef)/ef*100:+.4f} % of e_f)")
    print(f"    circulation period       {Pn/DAY:.3f} d vs {P/DAY:.3f} d mean theory"
          f" ({(Pn - P)/P*100:+.3f} %)")
    print(f"    apex radius swing        {np.ptp(rc):.3f} km  (2 a e_f = {2*a*ef:.3f} km)")

    tm, Ym = propagate_mean(a, 0.0, 0.0, i, P, n_out=4000)
    xi_m = np.interp(t, tm, Ym[0])
    ze_m = np.interp(t, tm, Ym[1])
    gap = np.hypot(Ac[:, 2] - xi_m, Ac[:, 3] - ze_m)
    print(f"    mean model vs truth      max {gap.max():.2e} in e "
          f"({gap.max()/ef*100:.2f} % of e_f)")
    print(f"    inclination swing        truth {np.ptp(np.degrees(Ac[:, 4]))*3600:.3f}"
          f" arcsec, mean model {np.ptp(np.degrees(Ym[2]))*3600:.3f} arcsec\n")
    return a, i, ef, P, Ac, rc


def tolerance(a, i, ef):
    print("Injection tolerance (linear: the vector circles the frozen point)")
    print("  allowed apex-altitude swing   max e-vector error   ")
    for swing_m in (100, 500, 1000, 5000):
        print(f"  {swing_m:8.0f} m                   {swing_m*1e-3/(2*a):.2e}")
    print()


def correction_burn(a, i, ef, P):
    """Two tangential burns half a rev apart: +dv at the northern apex
    (u ~ 90 deg) and -dv at the southern apex. Each moves the e-vector by
    2 dv / v along u = 90 deg, with no net change in a."""
    v = np.sqrt(MU / a)
    dv = v * ef / 4
    print("Circular injection to frozen: paired tangential burns")
    print(f"  dv per burn {dv*1e3:.3f} m/s, total {2*dv*1e3:.3f} m/s (v de / 2)")

    r0, v0, _ = osculating_start(a, 0.0, 0.0, i)
    T = 2 * np.pi * np.sqrt(a**3 / MU)
    sol = propagate_osc(r0, v0, 1.5 * T)
    y = sol.y_events[1][0].copy()                    # northern apex
    t1 = sol.t_events[1][0]
    y[3:] += dv * y[3:] / np.linalg.norm(y[3:])

    def south(t, s):
        return s[5]
    south.terminal, south.direction = True, 1
    from scipy.integrate import solve_ivp
    from frozen import _rhs
    leg = solve_ivp(_rhs, (0, T), y, method="DOP853", rtol=1e-11,
                    atol=1e-12 * np.ones(6), events=south)
    y2 = leg.y_events[0][0].copy()
    y2[3:] -= dv * y2[3:] / np.linalg.norm(y2[3:])
    _, A, rapex, _ = run_case("burned", a, 0, 0, i, P, r0=y2[:3], v0=y2[3:])
    dev = np.hypot(A[:, 2], A[:, 3] - ef)
    print(f"  burns at t = {t1:.1f} s and {t1 + leg.t_events[0][0]:.1f} s")
    print(f"  after burns: mean e-vector ({A[0, 2]:+.2e}, {A[0, 3]:.6e}),"
          f" max |e - e_f| over {P/DAY:.0f} d = {dev.max():.2e}")
    print(f"  apex radius swing {np.ptp(rapex)*1e3:.0f} m (was {2*a*ef:.2f} km uncorrected)")


if __name__ == "__main__":
    survey()
    a, i, ef, P, _, _ = truth_checks()
    tolerance(a, i, ef)
    correction_burn(a, i, ef, P)
