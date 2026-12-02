# Astron Built this AP
# Project 076 | Navigation / Orbital mechanics | Mars approach B-plane targeting for an entry corridor
# Author: Aditya (aditya-astron)
# Date: 2026-12-02 IST
"""
Propagation to entry interface and Newton targeting in the B-plane.

The control is the approach aim point (B.T, B.R) at a fixed v_inf vector,
turned into a start state at r_start by the conic map. With J2 and the
solar tide the trajectory is no longer that conic, so the aim that delivers
the wanted entry angle and inclination differs from the conic aim. Newton
with a central-difference Jacobian closes the gap.
"""
import numpy as np
from scipy.integrate import solve_ivp

import bplane as bp


def _rhs(j2, sun_lon0):
    def f(t, y):
        return np.concatenate([y[3:], bp.accel(t, y[:3], j2, sun_lon0)])
    return f


def propagate(r0, v0, t_end, j2=False, sun_lon0=None, rtol=1e-12):
    sol = solve_ivp(_rhs(j2, sun_lon0), (0.0, t_end), np.concatenate([r0, v0]),
                    method="DOP853", rtol=rtol, atol=1e-10)
    return sol.y[:3, -1], sol.y[3:, -1]


def propagate_to_radius(r0, v0, r_stop, j2=False, sun_lon0=None, t_max=1e7,
                        rtol=1e-12):
    """Integrate until |r| first falls through r_stop. Returns (t, r, v)."""
    def hit(t, y):
        return np.linalg.norm(y[:3]) - r_stop
    hit.terminal, hit.direction = True, -1
    sol = solve_ivp(_rhs(j2, sun_lon0), (0.0, t_max), np.concatenate([r0, v0]),
                    method="DOP853", rtol=rtol, atol=1e-10, events=hit)
    if sol.status != 1:
        raise RuntimeError("trajectory does not reach entry interface")
    y = sol.y_events[0][0]
    return sol.t_events[0][0], y[:3], y[3:]


def entry_conditions(r, v):
    rn, vn = np.linalg.norm(r), np.linalg.norm(v)
    h = np.cross(r, v)
    return {"gamma": np.arcsin(r @ v / (rn * vn)),
            "v": vn,
            "inc": np.arccos(h[2] / np.linalg.norm(h)),
            "lat": np.arcsin(r[2] / rn),
            "lon": np.arctan2(r[1], r[0])}


class Approach:
    """A fixed arrival (v_inf vector, start radius, force model)."""

    def __init__(self, vinf_vec, r_start, r_ei, j2=True, sun_lon0=None):
        self.vinf_vec = np.asarray(vinf_vec, float)
        self.r_start, self.r_ei = r_start, r_ei
        self.j2, self.sun_lon0 = j2, sun_lon0

    def fly(self, bt, br):
        r0, v0 = bp.bplane_to_state(self.vinf_vec, bt, br, self.r_start)
        t, r, v = propagate_to_radius(r0, v0, self.r_ei, self.j2, self.sun_lon0)
        out = entry_conditions(r, v)
        out["tof"] = t
        return out

    def targets(self, aim):
        e = self.fly(*aim)
        return np.array([e["gamma"], e["inc"]])

    def jacobian(self, aim, step=0.05):
        J = np.empty((2, 2))
        for j in range(2):
            d = np.zeros(2)
            d[j] = step
            J[:, j] = (self.targets(aim + d) - self.targets(aim - d)) / (2 * step)
        return J

    def solve(self, aim0, gamma_t, inc_t, tol=1e-11, max_iter=20):
        """Newton on (B.T, B.R) -> (gamma_EI, inc_EI). Returns aim and history."""
        aim = np.asarray(aim0, float).copy()
        goal = np.array([gamma_t, inc_t])
        hist = []
        for _ in range(max_iter):
            err = self.targets(aim) - goal
            hist.append(np.abs(err).max())
            if hist[-1] < tol:
                return aim, hist
            aim = aim - np.linalg.solve(self.jacobian(aim), err)
        raise RuntimeError("B-plane targeting did not converge")


def conic_aim(vinf_vec, r_ei, gamma, inc, branch=+1):
    """Two-body aim point for the wanted entry angle and inclination."""
    v_inf = np.linalg.norm(vinf_vec)
    b = bp.b_for_entry_angle(v_inf, r_ei, gamma)
    th = bp.theta_for_inclination(vinf_vec, inc, branch)
    return np.array([b * np.cos(th), b * np.sin(th)])
