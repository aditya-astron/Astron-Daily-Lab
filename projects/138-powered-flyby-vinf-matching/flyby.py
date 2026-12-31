# Astron Built this AP
# Project 138 | Orbital mechanics | Powered gravity assist: v-infinity matching and burn placement
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Patched-conic flyby design. A trajectory designer hands over the incoming and
# outgoing hyperbolic excess vectors at a planet (from the heliocentric legs on
# either side). The flyby has to rotate v_inf_in into v_inf_out and change its
# magnitude. This module answers three questions:
#
#   1. With a single tangential burn at periapsis, which periapsis radius gives
#      exactly the required turn, and what does the burn cost?
#   2. When that radius is below the safe minimum (atmosphere, surface), the
#      periapsis is pinned at r_min and the missing turn has to be bought with
#      delta-v. Is a burn near the planet worth anything, or is the shortfall
#      cheapest to fix at the edge of the sphere of influence?
#   3. Does a numerically integrated two-body trajectory actually leave along
#      the targeted asymptote?
#
# Conventions: km, s, km/s. All vectors are planet-centred inertial.

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

# Gravitational parameters [km^3/s^2], equatorial radii [km] and Laplace
# sphere-of-influence radii a (m/M)^(2/5) [km].
PLANETS = {
    "venus": (3.24858592e5, 6051.8, 6.16e5),
    "earth": (3.986004418e5, 6378.137, 9.25e5),
    "mars": (4.282837e4, 3396.19, 5.77e5),
    "jupiter": (1.26686534e8, 71492.0, 4.82e7),
}


def unit(v):
    return v / np.linalg.norm(v)


def ecc(rp, vinf, mu):
    """Hyperbolic eccentricity from periapsis radius: e = 1 + rp v_inf^2 / mu."""
    return 1.0 + rp * vinf**2 / mu


def half_turn(rp, vinf, mu):
    """Half of the unpowered turn angle of one hyperbolic leg, asin(1/e)."""
    return np.arcsin(1.0 / ecc(rp, vinf, mu))


def turn_angle(rp, vin, vout, mu):
    """Total turn of a periapsis-burn flyby: asin(1/e_in) + asin(1/e_out).

    Both legs share the periapsis point and direction, so each contributes the
    angle between its asymptote and the periapsis line, pi/2 - acos(1/e).
    """
    return half_turn(rp, vin, mu) + half_turn(rp, vout, mu)


def angle_between(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return np.arccos(np.clip(c, -1.0, 1.0))


def periapsis_burn_solution(vinf_in, vinf_out, mu):
    """Periapsis radius and tangential burn that map v_inf_in onto v_inf_out.

    turn_angle(rp) falls monotonically from pi (rp -> 0) to 0 (rp -> inf), so
    the required turn delta has exactly one root. The burn is the speed
    difference of the two hyperbolas at that shared periapsis:
        v_p = sqrt(v_inf^2 + 2 mu / rp)
    """
    vin, vout = np.linalg.norm(vinf_in), np.linalg.norm(vinf_out)
    delta = angle_between(vinf_in, vinf_out)
    if not 0.0 < delta < np.pi:
        raise ValueError("turn angle must lie strictly between 0 and 180 deg")
    f = lambda lrp: turn_angle(np.exp(lrp), vin, vout, mu) - delta
    rp = np.exp(brentq(f, np.log(1e-6 * mu / vin**2), np.log(1e8 * mu / vin**2),
                       xtol=1e-14, rtol=1e-15))
    vp_in = np.sqrt(vin**2 + 2.0 * mu / rp)
    vp_out = np.sqrt(vout**2 + 2.0 * mu / rp)
    return {"rp": rp, "delta": delta, "vp_in": vp_in, "vp_out": vp_out,
            "dv": abs(vp_out - vp_in)}


def max_unpowered_turn(rp_min, vinf, mu):
    return 2.0 * half_turn(rp_min, vinf, mu)


# --- Incoming hyperbola geometry -------------------------------------------

def incoming_frame(vinf_in, vinf_out):
    """Unit vectors S (incoming asymptote) and h (orbit normal).

    The orbit plane is the one containing both excess vectors, oriented so the
    flyby turns v_inf_in towards v_inf_out.
    """
    S = unit(vinf_in)
    h = unit(np.cross(vinf_in, vinf_out))
    return S, h


def incoming_periapsis_state(vinf_in, h_hat, rp, mu):
    """Periapsis state (r, v) of the incoming hyperbola.

    The incoming asymptote makes angle beta = acos(1/e) with the eccentricity
    vector, S = cos(beta) P + sin(beta) Q with Q = h x P, so
        P = cos(beta) S - sin(beta) (h x S).
    """
    vin = np.linalg.norm(vinf_in)
    S = unit(vinf_in)
    e = ecc(rp, vin, mu)
    cb, sb = 1.0 / e, np.sqrt(1.0 - 1.0 / e**2)
    P = cb * S - sb * np.cross(h_hat, S)
    Q = np.cross(h_hat, P)
    vp = np.sqrt(vin**2 + 2.0 * mu / rp)
    return rp * P, vp * Q, P, Q


def state_on_hyperbola(P, Q, rp, vinf, mu, nu):
    """Position and velocity at true anomaly nu on the hyperbola (P, Q, rp)."""
    e = ecc(rp, vinf, mu)
    p = rp * (1.0 + e)
    h = np.sqrt(mu * p)
    r = p / (1.0 + e * np.cos(nu))
    pos = r * (np.cos(nu) * P + np.sin(nu) * Q)
    vel = (mu / h) * (-np.sin(nu) * P + (e + np.cos(nu)) * Q)
    return pos, vel


def outgoing_asymptote(r, v, mu):
    """Outgoing excess velocity vector from any state on a hyperbola.

    On the outgoing branch nu -> nu_inf with cos(nu_inf) = -1/e, so
        v_inf_vec = (mu/h) [-sqrt(1 - 1/e^2) P + (e - 1/e) Q]
    whose magnitude reduces to (mu/h) sqrt(e^2 - 1) = sqrt(v^2 - 2 mu / r).
    """
    rn = np.linalg.norm(r)
    hv = np.cross(r, v)
    hn = np.linalg.norm(hv)
    ev = ((np.dot(v, v) - mu / rn) * r - np.dot(r, v) * v) / mu
    e = np.linalg.norm(ev)
    if e <= 1.0:
        raise ValueError("state is not hyperbolic")
    P = ev / e
    Q = np.cross(hv / hn, P)
    return (mu / hn) * (-np.sqrt(1.0 - 1.0 / e**2) * P + (e - 1.0 / e) * Q)


def periapsis_radius(r, v, mu):
    """Periapsis radius of the conic through (r, v): p / (1 + e)."""
    hv = np.cross(r, v)
    rn = np.linalg.norm(r)
    ev = ((np.dot(v, v) - mu / rn) * r - np.dot(r, v) * v) / mu
    return np.dot(hv, hv) / mu / (1.0 + np.linalg.norm(ev))


def impulse_at(P, Q, rp, vinf_in, mu, nu, vinf_out_target, h_hat, n_phi=360,
               rp_min=None):
    """Smallest in-plane impulse at true anomaly nu that yields v_inf_out.

    Energy fixes the post-burn speed, |v+| = sqrt(v_inf_out^2 + 2 mu / r), so
    only the flight direction phi is free and the asymptote direction is one
    scalar condition. Scanning phi for sign changes of the signed angle error
    finds every root (generally two hyperbolas pass through a point with a
    given outgoing asymptote, like the two Lambert branches); keep the one
    closest to the pre-burn velocity.

    With rp_min given, a root is rejected if the craft is still inbound after
    the burn and the new periapsis dips below rp_min: a burn before periapsis
    could otherwise buy the turn by quietly aiming lower, which is exactly
    what the minimum altitude forbids.

    Returns (dv_vec, ok, pos, vel, roots) with dv_vec in the inertial frame.
    """
    pos, vel = state_on_hyperbola(P, Q, rp, np.linalg.norm(vinf_in), mu, nu)
    r = np.linalg.norm(pos)
    rhat = pos / r
    that = np.cross(h_hat, rhat)
    vmag = np.sqrt(np.dot(vinf_out_target, vinf_out_target) + 2.0 * mu / r)
    tgt = unit(vinf_out_target)

    def v_of(phi):
        return vmag * (np.cos(phi) * rhat + np.sin(phi) * that)

    def err(phi):
        vo = unit(outgoing_asymptote(pos, v_of(phi), mu))
        return np.arctan2(np.dot(np.cross(tgt, vo), h_hat), np.dot(tgt, vo))

    # Offset the grid by half a step so no sample is purely radial (h = 0).
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi + 1) + np.pi / n_phi
    errs = np.array([err(p) for p in phis])
    roots = []
    for a, b, fa, fb in zip(phis[:-1], phis[1:], errs[:-1], errs[1:]):
        # A sign change across a wrap at +-pi is not a root.
        if fa * fb < 0.0 and abs(fa - fb) < np.pi:
            phi = brentq(err, a, b, xtol=1e-14)
            if abs(err(phi)) < 1e-10:
                vp = v_of(phi)
                if (rp_min is not None and np.dot(pos, vp) < 0.0
                        and periapsis_radius(pos, vp, mu) < rp_min * (1.0 - 1e-12)):
                    continue
                roots.append(vp - vel)
    if not roots:
        return None, False, pos, vel, []
    dv = min(roots, key=np.linalg.norm)
    return dv, True, pos, vel, roots


def far_field_fix(vinf_achieved, vinf_out):
    """Deep-space correction: the vector difference of the excess velocities."""
    return np.linalg.norm(vinf_out - vinf_achieved)


def periapsis_plus_far_field(vin, vout, delta, mu, rp_min):
    """Two-impulse strategy with the periapsis pinned at rp_min.

    A tangential burn dv1 at periapsis changes the outgoing excess speed to
    v1 = sqrt((v_p,in + dv1)^2 - 2 mu / rp_min) with turn
    asin(1/e_in) + asin(1/e_1). Whatever direction error remains is fixed far
    downstream, where the burn is the law-of-cosines gap
        dv2 = sqrt(v1^2 + vout^2 - 2 v1 vout cos(delta - turn)).
    Minimise |dv1| + dv2 over dv1. The periapsis burn buys magnitude change
    cheaply (Oberth); it cannot buy rotation, which is why dv1 collapses to
    zero when |v_inf| barely changes.
    """
    vp_in = np.sqrt(vin**2 + 2.0 * mu / rp_min)

    def parts(dv1):
        v1 = np.sqrt((vp_in + dv1)**2 - 2.0 * mu / rp_min)
        turn = half_turn(rp_min, vin, mu) + half_turn(rp_min, v1, mu)
        dv2 = np.sqrt(max(v1**2 + vout**2 - 2.0 * v1 * vout * np.cos(delta - turn), 0.0))
        return v1, turn, dv2

    # Keep the post-burn orbit hyperbolic with some excess speed left.
    lo = np.sqrt(2.0 * mu / rp_min + (0.05 * vin)**2) - vp_in
    hi = 3.0 * max(vin, vout)
    grid = np.linspace(lo, hi, 4001)
    costs = [abs(x) + parts(x)[2] for x in grid]
    k = int(np.argmin(costs))
    res = minimize_scalar(lambda x: abs(x) + parts(x)[2],
                          bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
                          method="bounded", options={"xatol": 1e-12})
    dv1 = res.x if res.fun <= costs[k] else grid[k]
    v1, turn, dv2 = parts(dv1)
    return {"dv1": dv1, "dv2": dv2, "dv": abs(dv1) + dv2, "v1": v1, "turn": turn}


def constrained_flyby(vinf_in, vinf_out, mu, rp_min, r_soi, n_scan=401):
    """Flyby options when the required periapsis is below rp_min.

    The incoming hyperbola is fixed by v_inf_in and rp_min. Three strategies:

    A. fly the unpowered turn and fix the excess vector at the sphere of
       influence (in the patched-conic limit, a vector difference);
    B. one impulse anywhere on the incoming hyperbola inside the SOI, found by
       scanning true anomaly and polishing the best point;
    C. a tangential periapsis burn plus a far-field correction.

    Also reports the single burn exactly at periapsis without the altitude
    constraint, to show the periapsis it actually produces.
    """
    vin, vout = np.linalg.norm(vinf_in), np.linalg.norm(vinf_out)
    delta = angle_between(vinf_in, vinf_out)
    S, h_hat = incoming_frame(vinf_in, vinf_out)
    rp_pos, rp_vel, P, Q = incoming_periapsis_state(vinf_in, h_hat, rp_min, mu)
    e = ecc(rp_min, vin, mu)
    p = rp_min * (1.0 + e)
    nu_inf = np.arccos(-1.0 / e)
    nu_soi = np.arccos((p / r_soi - 1.0) / e)

    # A
    vout_free = outgoing_asymptote(rp_pos, rp_vel, mu)
    dv_far = far_field_fix(vout_free, vinf_out)

    # B: scan both legs inside the SOI.
    nus = np.linspace(-nu_soi, nu_soi, n_scan)
    scan = []
    for nu in nus:
        x, ok, _, _, _ = impulse_at(P, Q, rp_min, vinf_in, mu, nu, vinf_out,
                                    h_hat, rp_min=rp_min)
        scan.append((nu, np.linalg.norm(x) if ok else np.nan))
    scan = np.array(scan)
    k = int(np.nanargmin(scan[:, 1]))
    step = nus[1] - nus[0]

    def cost(nu):
        x, ok, _, _, _ = impulse_at(P, Q, rp_min, vinf_in, mu, nu, vinf_out,
                                    h_hat, rp_min=rp_min)
        return np.linalg.norm(x) if ok else 1e3

    res = minimize_scalar(cost, bounds=(max(nus[k] - step, -nu_soi),
                                        min(nus[k] + step, nu_soi)),
                          method="bounded", options={"xatol": 1e-10})
    nu_opt = res.x if res.fun <= scan[k, 1] else nus[k]
    x_opt, _, pos_opt, vel_opt, _ = impulse_at(P, Q, rp_min, vinf_in, mu, nu_opt,
                                               vinf_out, h_hat, rp_min=rp_min)

    # Periapsis burn without the constraint: the only prograde root needs an
    # inward kick when the turn exceeds the unpowered limit.
    x_peri, _, pos_p, vel_p, _ = impulse_at(P, Q, rp_min, vinf_in, mu, 0.0,
                                            vinf_out, h_hat)
    rp_peri = periapsis_radius(pos_p, vel_p + x_peri, mu)

    # C
    two = periapsis_plus_far_field(vin, vout, delta, mu, rp_min)

    return {
        "rp_min": rp_min, "e_in": e, "nu_inf": nu_inf, "nu_soi": nu_soi,
        "delta": delta, "max_turn": max_unpowered_turn(rp_min, vin, mu),
        "vout_free": vout_free, "dv_far": dv_far,
        "nu_opt": nu_opt, "dv_opt": np.linalg.norm(x_opt), "dv_opt_vec": x_opt,
        "pos_opt": pos_opt, "vel_opt": vel_opt, "r_opt": np.linalg.norm(pos_opt),
        "dv_peri": np.linalg.norm(x_peri), "dv_peri_vec": x_peri,
        "rp_after_peri_burn": rp_peri,
        "two_impulse": two, "scan": scan, "P": P, "Q": Q, "h": h_hat,
    }


# --- Numerical check --------------------------------------------------------

def _two_body(t, y, mu):
    r = y[:3]
    return np.concatenate([y[3:], -mu * r / np.linalg.norm(r)**3])


def propagate_to_radius(r0, v0, mu, r_stop, direction=+1):
    """Integrate two-body motion (DOP853, tight tolerances) until |r| = r_stop."""
    def hit(t, y, mu):
        return np.linalg.norm(y[:3]) - r_stop
    hit.terminal = True
    hit.direction = 1
    t_span = (0.0, direction * 1e9)
    sol = solve_ivp(_two_body, t_span, np.concatenate([r0, v0]), args=(mu,),
                    method="DOP853", rtol=1e-12, atol=1e-9, events=hit)
    y = sol.y_events[0][0]
    return y[:3], y[3:], sol.t_events[0][0]


def integrated_excess(r0, v0, mu, r_stop):
    """Excess vector after integrating out to r_stop, recovered from the
    integrated state with outgoing_asymptote."""
    r, v, _ = propagate_to_radius(r0, v0, mu, r_stop)
    return outgoing_asymptote(r, v, mu), r, v


def bplane(vinf_in, h_hat, rp, mu, pole=np.array([0.0, 0.0, 1.0])):
    """B-plane aim point for the incoming leg: |B| = (mu/v^2) sqrt(e^2 - 1),
    B_hat = S x h_hat, T = S x pole / |S x pole|, R = S x T."""
    vin = np.linalg.norm(vinf_in)
    S = unit(vinf_in)
    e = ecc(rp, vin, mu)
    B = (mu / vin**2) * np.sqrt(e**2 - 1.0) * np.cross(S, h_hat)
    T = unit(np.cross(S, pole))
    R = np.cross(S, T)
    return np.linalg.norm(B), np.dot(B, T), np.dot(B, R)
