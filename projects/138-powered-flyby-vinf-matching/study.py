# Astron Built this AP
# Project 138 | Orbital mechanics | Powered gravity assist: v-infinity matching and burn placement
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Two flyby design cases:
#   1. Venus, 3-D geometry, required turn is reachable: periapsis radius and
#      burn from the closed form, B-plane aim point, and a DOP853 check that
#      the integrated trajectory comes in and leaves on the targeted vectors.
#   2. Mars, required 60 deg turn exceeds what a 200 km periapsis can give:
#      compare the ways of buying the shortfall over a sweep of |v_inf_out|.

import numpy as np
import flyby as F


def deg(x):
    return np.degrees(x)


def incoming_from_state(r, v, mu):
    """Incoming excess vector: outgoing asymptote of the time-reversed state."""
    return -F.outgoing_asymptote(r, -v, mu)


def venus_case():
    mu, R, soi = F.PLANETS["venus"]
    rp_min = R + 300.0
    vinf_in = np.array([-3.10, 4.60, 1.20])
    # 42 deg turn, out of the ecliptic-ish plane, speed up from 5.67 to 6.20 km/s.
    s = F.unit(vinf_in)
    n = F.unit(np.cross(vinf_in, np.array([0.3, 0.2, 1.0])))
    turn = np.radians(42.0)
    vinf_out = 6.20 * (np.cos(turn) * s + np.sin(turn) * np.cross(n, s))

    sol = F.periapsis_burn_solution(vinf_in, vinf_out, mu)
    vin, vout = np.linalg.norm(vinf_in), np.linalg.norm(vinf_out)
    S, h = F.incoming_frame(vinf_in, vinf_out)
    rp = sol["rp"]
    r0, v0, P, Q = F.incoming_periapsis_state(vinf_in, h, rp, mu)
    Bmag, BT, BR = F.bplane(vinf_in, h, rp, mu)

    # Integrate back to the SOI and far beyond, then forward after the burn.
    rb, vb, tb = F.propagate_to_radius(r0, v0, mu, soi, direction=-1)
    in_soi = incoming_from_state(rb, vb, mu)
    rb2, vb2, _ = F.propagate_to_radius(r0, v0, mu, 1e3 * soi, direction=-1)
    v_after = v0 * (sol["vp_out"] / sol["vp_in"])
    ra, va, ta = F.propagate_to_radius(r0, v_after, mu, soi)
    out_soi = F.outgoing_asymptote(ra, va, mu)

    print("Case 1: Venus powered flyby (closed form + integration)")
    print(f"  v_inf in  = {vin:.4f} km/s, v_inf out = {vout:.4f} km/s, "
          f"turn = {deg(sol['delta']):.4f} deg")
    print(f"  unpowered max turn at {rp_min - R:.0f} km: "
          f"{deg(F.max_unpowered_turn(rp_min, vin, mu)):.3f} deg")
    print(f"  periapsis radius   = {rp:.3f} km (altitude {rp - R:.3f} km)")
    print(f"  e_in / e_out       = {F.ecc(rp, vin, mu):.6f} / {F.ecc(rp, vout, mu):.6f}")
    print(f"  v_p in / out       = {sol['vp_in']:.6f} / {sol['vp_out']:.6f} km/s")
    print(f"  periapsis burn     = {sol['dv'] * 1e3:.3f} m/s "
          f"(same speed change in deep space: {(vout - vin) * 1e3:.3f} m/s)")
    print(f"  B-plane |B| = {Bmag:.3f} km, B.T = {BT:.3f} km, B.R = {BR:.3f} km")
    print(f"  time periapsis->SOI: in {abs(tb) / 3600:.2f} h, out {ta / 3600:.2f} h")
    print(f"  integrated in-asymptote error at SOI   = "
          f"{np.linalg.norm(in_soi - vinf_in) * 1e3:.2e} m/s")
    print(f"  integrated out-asymptote error at SOI  = "
          f"{np.linalg.norm(out_soi - vinf_out) * 1e3:.2e} m/s")
    print(f"  raw velocity vs v_inf at SOI (patched-conic gap): "
          f"{np.linalg.norm(va - vinf_out) * 1e3:.2f} m/s")
    print()
    return sol


def mars_case():
    mu, R, soi = F.PLANETS["mars"]
    rp_min = R + 200.0
    vin = 5.0
    turn = np.radians(60.0)
    vinf_in = np.array([vin, 0.0, 0.0])
    need = F.periapsis_burn_solution(vinf_in, 5.0 * np.array([np.cos(turn), np.sin(turn), 0]), mu)

    print("Case 2: Mars, 60 deg turn with periapsis floor at 200 km")
    print(f"  unpowered max turn at 200 km, v_inf 5 km/s: "
          f"{deg(F.max_unpowered_turn(rp_min, vin, mu)):.3f} deg")
    print(f"  periapsis needed for 60 deg: {need['rp']:.1f} km "
          f"(altitude {need['rp'] - R:.1f} km, below the surface)")
    print()
    print("  |v_out|  A:far-field  B:best 1-burn  (where)                C:peri+far (dv1)   "
          "peri burn alone -> rp")
    rows = []
    for vout in [3.5, 4.0, 4.5, 5.0, 5.2, 6.0, 7.0]:
        vinf_out = vout * np.array([np.cos(turn), np.sin(turn), 0.0])
        c = F.constrained_flyby(vinf_in, vinf_out, mu, rp_min, soi, n_scan=241)
        two = c["two_impulse"]
        where = f"r={c['r_opt']:9.0f} km nu={deg(c['nu_opt']):6.1f}"
        print(f"  {vout:5.2f}   {c['dv_far']:8.4f}     {c['dv_opt']:8.4f}   ({where})  "
              f"{two['dv']:8.4f} ({0.0 if abs(two['dv1']) < 5e-4 else two['dv1']:+.3f})   "
              f"{c['dv_peri']:.4f} -> {c['rp_after_peri_burn']:.0f} km")
        rows.append((vout, c))
    print()

    # Verify the best single-burn solution for the slowest case by integration.
    vout, c = rows[1]
    r1, v1 = c["pos_opt"], c["vel_opt"] + c["dv_opt_vec"]
    # Incoming leg: integrate back from the burn point to the SOI.
    rb, vb, _ = F.propagate_to_radius(c["pos_opt"], c["vel_opt"], mu, soi, direction=-1)
    ra, va, _ = F.propagate_to_radius(r1, v1, mu, 1e3 * soi)
    target = vout * np.array([np.cos(turn), np.sin(turn), 0.0])
    print(f"  integration check, |v_out| = {vout} km/s, best single burn "
          f"{c['dv_opt'] * 1e3:.1f} m/s at r = {c['r_opt']:.1f} km:")
    print(f"    incoming asymptote error {np.linalg.norm(incoming_from_state(rb, vb, mu) - vinf_in) * 1e3:.2e} m/s, "
          f"outgoing {np.linalg.norm(F.outgoing_asymptote(ra, va, mu) - target) * 1e3:.2e} m/s,")
    print("    "
          + ("post-burn periapsis already passed" if np.dot(r1, v1) > 0 else
             f"post-burn periapsis {F.periapsis_radius(r1, v1, mu):.3f} km "
             f"(floor {rp_min:.3f} km)"))
    return rows


if __name__ == "__main__":
    venus_case()
    mars_case()
