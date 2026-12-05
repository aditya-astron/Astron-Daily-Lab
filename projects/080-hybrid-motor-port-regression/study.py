# Astron Built this AP
# Project 080 | Rocket propulsion | Hybrid motor port regression and O/F shift
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
"""
Sizing a single-port hybrid grain for a 12 s burn at constant oxidizer flow,
then asking what the lumped (oxidizer-flux) design misses once fuel added
upstream is allowed to drive regression downstream.

Regression coefficients are representative of a polymeric fuel with a
liquid oxidizer (r = 5.6e-5 G^0.62, SI units), not a fit to a specific test
campaign. Target mean O/F 7.
"""
import numpy as np
from scipy.optimize import brentq

from hybrid import Grain, length_for_of, r0_for_burnout, r_closed

A, N, RHO = 5.6e-5, 0.62, 920.0      # m/s per (kg/m^2/s)^n, -, kg/m^3
MOX, TB, ROUT = 1.2, 12.0, 0.050      # kg/s, s, m
OF_T = 7.0
DT, NX = 4e-3, 101
mox = lambda t: MOX


def of_at(res, t):
    return np.interp(t, res["t"], res["of"])


def main():
    print("Hybrid grain: mdot_ox = %.2f kg/s, tb = %.0f s, Rout = %.0f mm, "
          "rho = %.0f kg/m^3, r = %.1e G^%.2f" % (MOX, TB, ROUT * 1e3, RHO, A, N))

    # Lumped design from (1): head end reaches the case exactly at tb.
    R0 = r0_for_burnout(ROUT, TB, MOX, A, N)
    L = length_for_of(R0, ROUT, TB, MOX, RHO, OF_T)
    G0 = MOX / (np.pi * R0 ** 2)
    print("\n1. Lumped design (oxidizer-flux law)")
    print("   R0 = %.3f mm, L = %.1f mm, web = %.2f mm, fuel = %.3f kg"
          % (R0 * 1e3, L * 1e3, (ROUT - R0) * 1e3, MOX * TB / OF_T))
    print("   G_ox at ignition = %.0f kg/m^2/s, r = %.3f mm/s" % (G0, A * G0 ** N * 1e3))
    of_shift = (ROUT / R0) ** (2 * N - 1)
    print("   O/F rises as R^(2n-1): final/initial = %.4f (closed form)" % of_shift)
    lump = Grain(R0, L, ROUT, RHO, A, N, "ox", NX).burn(mox, TB, DT)
    print("   simulated: O/F %.3f -> %.3f (ratio %.4f), mean %.4f"
          % (lump["of"][0], of_at(lump, TB - DT), of_at(lump, TB - DT) / lump["of"][0],
             lump["of_mean"]))

    # Same grain, total-flux law.
    g = Grain(R0, L, ROUT, RHO, A, N, "total", NX)
    full = g.burn(mox, TB, DT)
    tbt = full["t_burnthrough"]
    print("\n2. Same straight port, total-flux law")
    print("   head end radius at tb - Rout = %.1e m (head sees pure oxidizer)"
          % (full["R"][0] - ROUT))
    print("   aft end burns through to the liner at t = %.3f s (%.2f s early)" % (tbt, TB - tbt))
    print("   mean O/F = %.4f (whole web consumed, so it equals the lumped value)"
          % full["of_mean"])
    for tt in (0.0, 6.0, 10.0, 11.5, 11.9):
        k = np.searchsorted(full["t"], tt)
        print("   t = %5.2f s  O/F = %8.3f  liner exposed over %5.1f %% of L"
              % (full["t"][k], full["of"][k], 100 * full["exposed"][k]))
    lean = full["of"] > 1.25 * OF_T
    print("   oxidizer delivered at O/F > %.2f: %.1f %% of total"
          % (1.25 * OF_T, 100 * lean.mean()))
    cut = g.burn(mox, TB, DT, stop_at_burnthrough=True)
    print("   alternative: close the valve at first burn-through -> t = %.3f s, "
          "sliver %.1f %% of fuel, mean O/F %.3f"
          % (cut["t_end"], 100 * (1 - cut["fuel_geometric"] / cut["fuel_loaded"]), cut["of_mean"]))

    # Tapered port that burns out everywhere at tb, re-sized for O/F 7.
    def taper_for(Lg):
        gg = Grain(R0, Lg, ROUT, RHO, A, N, "total", NX)
        return gg, gg.uniform_burnout_profile(mox, TB, DT)

    def of_err(Lg):
        gg, P = taper_for(Lg)
        fuel = RHO * np.pi * np.sum(gg.w * (ROUT ** 2 - P ** 2))
        return MOX * TB / fuel - OF_T

    Lt = brentq(of_err, 0.8 * L, 1.2 * L, xtol=1e-9)
    gt, P = taper_for(Lt)
    tap = gt.burn(mox, TB, DT, R_init=P)
    # unclipped forward run (case moved out) so the check is not trivially Rout
    free = Grain(R0, Lt, 1.0, RHO, A, N, "total", NX).burn(mox, TB, DT, R_init=P)
    print("\n3. Tapered port for simultaneous burnout (backward integration from R = Rout)")
    print("   L = %.1f mm (%+.1f %%), R0 head/mid/aft = %.3f / %.3f / %.3f mm"
          % (Lt * 1e3, 100 * (Lt / L - 1), P[0] * 1e3, P[NX // 2] * 1e3, P[-1] * 1e3))
    print("   head R0 vs closed form: %.1e m" % (P[0] - R0))
    print("   forward check without the case: max |R(x, tb) - Rout| = %.1e m; "
          "with it, first burn-through at %.6f s" % (np.max(np.abs(free["R"] - ROUT)),
                                                    tap["t_burnthrough"] or np.nan))
    print("   O/F %.3f -> %.3f (ratio %.4f), mean %.4f, max exposed before tb %.1f %%"
          % (tap["of"][0], tap["of"][-1], tap["of"][-1] / tap["of"][0], tap["of_mean"],
             100 * tap["exposed"].max()))

    # Resolution check on the straight-port burn-through time.
    print("\n4. Convergence of the straight-port burn-through time")
    for nx, dt in ((26, 4e-3), (51, 4e-3), (101, 4e-3), (201, 4e-3), (101, 1e-3)):
        r = Grain(R0, L, ROUT, RHO, A, N, "total", nx).burn(mox, TB, dt)
        print("   nx = %3d, dt = %.0e s: t_bt = %.7f s" % (nx, dt, r["t_burnthrough"]))

    # Throttling with n = 1/2: O/F ~ sqrt(mdot_ox) under the lumped law.
    print("\n5. Throttling an n = 0.5 grain at ignition (same r at G = 200 kg/m^2/s)")
    a5 = A * 200.0 ** N / 200.0 ** 0.5
    R = np.full(NX, R0)
    of_full = None
    for f in (1.0, 0.7, 0.5):
        m = MOX * f
        of_l = m / Grain(R0, L, ROUT, RHO, a5, 0.5, "ox", NX)._rate(R, m, True)[1]
        of_t = m / Grain(R0, L, ROUT, RHO, a5, 0.5, "total", NX)._rate(R, m, True)[1]
        of_full = of_full or of_l
        print("   %3.0f %% flow: O/F lumped %.4f (sqrt rule %.4f), total-flux %.4f"
              % (100 * f, of_l, of_full * np.sqrt(f), of_t))


if __name__ == "__main__":
    main()
