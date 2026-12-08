# Astron Built this AP
# Project 088 | Numerical methods / Optimal control | Low-thrust maximum-radius orbit raising: direct collocation vs indirect shooting
# Author: Aditya (aditya-astron)
# Date: 2026-12-08 IST
"""Solve Bryson-Ho's 193-day maximum-radius transfer two independent ways,
check them against each other and against the optimality conditions, then
ask the mission question: how long does this thruster need to reach a
circular orbit at Mars' radius?"""
import time
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import simpson

from transfer import (Problem, HermiteSimpson, solve_direct, solve_indirect,
                      costate_guess_from_direct, propagate, optimal_phi,
                      hamiltonian, T_BH, MDOT_BH, TF_BH)

AU = 1.495978707e11          # m
MU_SUN = 1.32712440018e20    # m^3/s^2
TU = np.sqrt(AU**3 / MU_SUN)  # s
DAY = 86400.0
G0 = 9.80665
M0_KG = 10000 * 0.45359237
R_MARS = 1.523679            # AU, semi-major axis


def section(title):
    print("\n" + title)
    print("-" * len(title))


def main():
    t_start = time.time()
    prob = Problem()

    section("1. Problem in physical units (heliocentric, mu = 1, r0 = 1 AU)")
    acc_unit = MU_SUN / AU**2
    thrust_N = T_BH * acc_unit * M0_KG
    mdot_kg_day = MDOT_BH * M0_KG / TU * DAY
    c = T_BH / MDOT_BH * AU / TU
    print(f"time unit            {TU / DAY:9.3f} days   tf = {TF_BH} TU = {TF_BH * TU / DAY:.1f} days")
    print(f"m0                   {M0_KG:9.1f} kg")
    print(f"thrust               {thrust_N:9.3f} N      (0.1405 m0 mu/AU^2)")
    print(f"propellant flow      {mdot_kg_day:9.3f} kg/day")
    print(f"exhaust velocity     {c / 1e3:9.2f} km/s  Isp = {c / G0:.0f} s")
    print(f"propellant used      {MDOT_BH * TF_BH * M0_KG:9.1f} kg   ({100 * MDOT_BH * TF_BH:.1f} % of m0)")
    print(f"ideal delta-v        {c * np.log(1 / (1 - MDOT_BH * TF_BH)) / 1e3:9.3f} km/s")

    section("2. Indirect solution (Pontryagin, single shooting on lambda(0))")
    # Costate guess comes from a cheap direct solve, see section 4.
    sols = solve_direct(prob, (8, 16, 32, 64))
    hs, z = sols[-1]
    lam_guess, nu_fit = costate_guess_from_direct(hs, z)
    lam0 = solve_indirect(prob, lam_guess)
    sol = propagate(prob, lam0, dense=True)
    yf = sol.y[:, -1]
    rf_ind = yf[0]
    print(f"lambda(0)            [{lam0[0]:.10f}, {lam0[1]:.10f}, {lam0[2]:.10f}]")
    print(f"final state          r = {yf[0]:.12f}  u = {yf[1]:.2e}  v - r^-1/2 = {yf[2] - yf[0]**-0.5:.2e}")
    print(f"transversality       lr - 1 - lv/(2 r^1.5) = {yf[3] - 1 - yf[5] / (2 * yf[0]**1.5):.2e}")
    print(f"r_f = {rf_ind:.8f} AU   (Bryson & Ho quote 1.525)")

    section("3. Direct solution (Hermite-Simpson collocation, SLSQP)")
    print("   N   vars   r_f            r_f - r_f(indirect)   ratio")
    prev = None
    errs = []
    for hsN, zN in sols:
        rN = hsN.unpack(zN)[0][0, -1]
        e = rN - rf_ind
        errs.append(e)
        ratio = f"{prev / e:6.1f}" if prev is not None else "     -"
        print(f"{hsN.N:4d}  {hsN.nz:5d}   {rN:.10f}   {e:+.3e}           {ratio}")
        prev = e
    p_obs = np.log2(abs(errs[-2] / errs[-1]))
    print(f"error changes sign between N = 16 and 32; observed order 32 -> 64: {p_obs:.2f}"
          " (Hermite-Simpson is 4th order)")

    X, ph = hs.unpack(z)
    Y = sol.sol(hs.t)
    phi_ind = optimal_phi(Y[4], Y[5])
    dphi = np.degrees(np.angle(np.exp(1j * (ph - phi_ind))))
    dx = np.abs(X - Y[:3]).max()
    print(f"N = 64 vs indirect:  max |state diff| = {dx:.2e}   max |phi diff| = {np.abs(dphi).max():.3f} deg")
    k = np.argmax(np.abs(dphi))
    print(f"  largest control error at t = {hs.t[k]:.3f} TU, on the run-up to the fast swing through 180 deg")

    section("4. Costates recovered from the direct solution (no NLP multipliers)")
    print(f"backward-swept lambda(0)  [{lam_guess[0]:.6f}, {lam_guess[1]:.6f}, {lam_guess[2]:.6f}]")
    print(f"converged lambda(0)       [{lam0[0]:.6f}, {lam0[1]:.6f}, {lam0[2]:.6f}]")
    print(f"max relative difference   {np.max(np.abs(lam_guess - lam0) / np.abs(lam0)):.2e}")
    print(f"fitted (nu1, nu2)         ({nu_fit[0]:.6f}, {nu_fit[1]:.6f})")
    print(f"indirect (lu_f, lv_f)     ({yf[4]:.6f}, {yf[5]:.6f})")

    section("5. Hamiltonian along the optimum (non-autonomous: m(t) varies)")
    # dH/dt = dH/dt|explicit = (lu sin phi + lv cos phi) da/dt = |(lu, lv)| T mdot / m^2
    tt = np.linspace(0.0, prob.tf, 4001)
    YY = sol.sol(tt)
    H = np.array([hamiltonian(prob, t, YY[:3, i], YY[3:, i]) for i, t in enumerate(tt)])
    dHdt = np.hypot(YY[4], YY[5]) * prob.T * prob.mdot / (1 - prob.mdot * tt)**2
    dH_quad = simpson(dHdt, x=tt)
    print(f"H(0) = {H[0]:.10f}   H(tf) = {H[-1]:.10f}")
    print(f"H(tf) - H(0) = {H[-1] - H[0]:.10f}   integral of explicit dH/dt = {dH_quad:.10f}")
    print(f"difference {abs(H[-1] - H[0] - dH_quad):.1e}")
    # phi rotates monotonically through 180 deg: radial thrust flips from
    # outward to inward while the tangential part goes forward -> back -> forward.
    phid = np.degrees(np.unwrap(optimal_phi(YY[4], YY[5])))
    rate = np.gradient(phid, tt)
    i180 = np.searchsorted(phid, 180.0)
    print(f"phi(0) = {phid[0]:.2f} deg, phi(tf) = {phid[-1]:.2f} deg (unwrapped, monotonic: "
          f"{bool(np.all(rate > 0))})")
    print(f"radial thrust flips inward (phi = 180) at t = {tt[i180]:.3f} TU; "
          f"peak turn rate {rate.max():.0f} deg/TU at t = {tt[np.argmax(rate)]:.3f} TU")

    section("6. Final radius vs transfer time (indirect continuation)")
    print("  tf [TU]  tf [days]   r_f [AU]    propellant [kg]")
    lam = lam0.copy()
    for tf in [2.0, 2.5, 3.0, 3.32, 3.5, 4.0]:
        lam = solve_indirect(Problem(tf=tf), lam)
        rf = propagate(Problem(tf=tf), lam).y[0, -1]
        print(f"  {tf:6.3f}  {tf * TU / DAY:8.1f}   {rf:.6f}   {MDOT_BH * tf * M0_KG:9.1f}")

    section("7. Minimum time to a circular orbit at Mars' radius")
    cache = {"lam": lam0.copy()}

    def gap(tf):
        p = Problem(tf=tf)
        cache["lam"] = solve_indirect(p, cache["lam"])
        return propagate(p, cache["lam"]).y[0, -1] - R_MARS

    tf_mars = brentq(gap, 3.2, 3.32, xtol=1e-12)
    print(f"r_target = {R_MARS} AU")
    print(f"tf* = {tf_mars:.6f} TU = {tf_mars * TU / DAY:.2f} days, "
          f"propellant {MDOT_BH * tf_mars * M0_KG:.1f} kg")
    # Duality: the max-radius solution at tf* is the min-time solution to r_target.
    hs2, z2 = solve_direct(Problem(tf=tf_mars), (16, 32, 64))[-1]
    print(f"direct N = 64 check at tf*: r_f = {hs2.unpack(z2)[0][0, -1]:.8f} AU")

    print(f"\nruntime {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
