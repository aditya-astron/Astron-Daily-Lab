# Astron Built this AP
# Project 114 | Rocket propulsion and staging | Two-stage ascent to a 200 km circular orbit
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
Pitch-over trade for the reference launcher. For every pitch-over angle the
upper-stage linear-tangent law is shot to a 200 km circular orbit. Then:

  - tabulate staging altitude, max-q and the loss budget;
  - refine the angle that maximises leftover stage-2 propellant (Brent);
  - report the payload that the leftover propellant could buy, from the
    Tsiolkovsky sensitivity at constant ideal delta-v (re-shot to confirm).
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ascent import G0, Launch, reference_vehicle, summarize

PAYLOAD = 18000.0


def run(launch, kick, guess):
    # Overburn keeps the margin continuous: a negative leftover means the
    # tank is short by that many kilograms.
    x, f, it = launch.solve_upper_stage(kick, guess, allow_overburn=True)
    return x, summarize(launch, launch.fly(kick, *x, allow_overburn=True)), it


def main():
    launch = Launch(reference_vehicle(PAYLOAD))
    veh = launch.veh
    print(f"Vehicle: GLOM {veh.m0/1e3:.1f} t, payload {PAYLOAD/1e3:.1f} t, "
          f"T/W at liftoff {veh.s1.thrust(101325)/(veh.m0*G0):.3f}")
    print(f"Stage 1 burn {veh.s1.t_burn:.1f} s, stage 2 full burn {veh.s2.t_burn:.1f} s, "
          f"ideal dv (both full) {veh.tsiolkovsky(veh.s2.t_burn):.1f} m/s")
    print(f"Target: {launch.r_target/1e3 - 6378.137:.0f} km circular, "
          f"v = {launch.v_target:.2f} m/s; launch site rotation {launch.w*6378137:.1f} m/s\n")

    print(" kick  h_sep    max-q  t_qmax  tb2     ideal  grav  steer  drag  press  left_prop")
    print("  deg     km      kPa      s     s       m/s   m/s    m/s   m/s   m/s        kg")
    guess = (0.0, 0.002, 310.0)
    best = {}
    for kick in np.arange(3.0, 5.26, 0.25):
        try:
            x, s, _ = run(launch, kick, guess)
        except RuntimeError as e:
            print(f"{kick:5.2f}  {e}")
            continue
        guess = x
        best[kick] = x
        print(f"{kick:5.2f} {s['h_sep']/1e3:6.1f} {s['qmax']/1e3:8.1f} {s['t_qmax']:6.1f} "
              f"{x[2]:6.1f} {s['ideal']:8.1f} {s['grav']:5.0f} {s['steer']:6.0f} "
              f"{s['drag']:5.1f} {s['press']:6.1f} {s['residual_prop']:9.0f}")

    def neg_left(kick):
        near = min(best, key=lambda k: abs(k - kick))
        return -run(launch, kick, best[near])[1]["residual_prop"]

    k0 = max(best, key=lambda k: -neg_left(k))
    opt = minimize_scalar(neg_left, bracket=(k0 - 0.25, k0, k0 + 0.25), tol=1e-3)
    k_opt = opt.x
    x, s, it = run(launch, k_opt, best[min(best, key=lambda k: abs(k - k_opt))])
    print(f"\nBest pitch-over {k_opt:.3f} deg  (shooting {it} trajectory evaluations)")
    print(f"  stage-2 law: tan(theta) = {x[0]:.5f} - {x[1]:.6f} t,  burn {x[2]:.2f} s")
    print(f"  cutoff t = {s['t_final']:.1f} s, perigee {s['perigee']/1e3:.4f} km, "
          f"apogee {s['apogee']/1e3:.4f} km, e = {s['ecc']:.2e}")
    print(f"  staging at {s['h_sep']/1e3:.1f} km, max-q {s['qmax']/1e3:.1f} kPa at {s['t_qmax']:.0f} s")
    print(f"  loss budget: ideal {s['ideal']:.1f} = (v_f - v_0) {s['vf']-s['v0']:.1f}"
          f" + grav {s['grav']:.1f} + steer {s['steer']:.1f} + drag {s['drag']:.1f}"
          f" + press {s['press']:.1f}   (closure {s['budget_residual']:.1e} m/s)")
    print(f"  steering loss split: stage 1 {s['steer1']:.1f} m/s (thrust vertical while the"
          f" inertial velocity starts horizontal), stage 2 {s['steer']-s['steer1']:.1f} m/s")
    print(f"  Tsiolkovsky check: {veh.tsiolkovsky(x[2]):.6f} vs integrated {s['ideal']:.6f} m/s")
    print(f"  leftover stage-2 propellant {s['residual_prop']:.0f} kg")

    # Payload that uses the margin. First estimate: keep the stage-2 mass
    # ratio (hence its ideal dv) while burning the whole tank. This ignores the
    # stage-1 dv lost to the heavier stack, so it is an upper bound; the root of
    # the re-shot margin gives the actual figure.
    m_ign2 = s["m_ign2"]
    m_bo = m_ign2 - veh.s2.mdot * x[2]
    ratio = m_ign2 / m_bo
    m_tank_end = m_ign2 - veh.s2.m_prop
    # (m_ign2 + dP) / (m_tank_end + dP) = ratio   (stage-1 dv change ignored here)
    dP = (ratio * m_tank_end - m_ign2) / (1 - ratio)
    print(f"  stage-2-only estimate of extra payload (upper bound): {dP:.0f} kg")

    def margin(payload):
        l2 = Launch(reference_vehicle(payload))
        return run(l2, k_opt, x)[1]["residual_prop"]

    p_max = brentq(margin, PAYLOAD, PAYLOAD + dP, xtol=1.0)
    print(f"  re-shot maximum payload at this pitch-over: {p_max:.0f} kg "
          f"(+{p_max - PAYLOAD:.0f} kg)")


if __name__ == "__main__":
    main()
