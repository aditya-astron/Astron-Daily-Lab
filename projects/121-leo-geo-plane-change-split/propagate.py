# Astron Built this AP
# Project 121 | Orbital mechanics | Optimal plane-change split for LEO to GEO transfers
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""
Independent check of the analytic burn costs: fly the transfer in 3D.

The start orbit is circular at r1 with inclination di, sitting on its
ascending node on +x. Each burn replaces the velocity with the analytic
post-burn speed in a plane tilted by the remaining inclination (rotation
about the node line x), the dv vector is the difference, and two-body
motion is integrated (DOP853) for half a period to the next node. The
arrival radius, final elements and |dv| sums are compared with transfer.py.
"""
import math
import numpy as np
from scipy.integrate import solve_ivp

from transfer import MU


def _rhs(t, y):
    r = y[:3]
    return np.concatenate([y[3:], -MU * r / np.linalg.norm(r) ** 3])


def _coast(state, dt):
    sol = solve_ivp(_rhs, (0.0, dt), state, method="DOP853",
                    rtol=1e-12, atol=1e-12)
    return sol.y[:, -1]


def _vel(speed, incl, side):
    """Prograde velocity at the node: side +1 on +x, -1 on -x."""
    return side * speed * np.array([0.0, math.cos(incl), math.sin(incl)])


def elements(state):
    r, v = state[:3], state[3:]
    h = np.cross(r, v)
    e_vec = np.cross(v, h) / MU - r / np.linalg.norm(r)
    energy = v @ v / 2 - MU / np.linalg.norm(r)
    a = -MU / (2 * energy)
    inc = math.acos(h[2] / np.linalg.norm(h))
    return a, np.linalg.norm(e_vec), inc


def fly(radii, speeds_after, angles, di):
    """radii: burn radii [r1, r_mid..., r_final]; speeds_after: speed just
    after each burn; angles: plane change at each burn (sum = di).

    Burns alternate between +x and -x. Returns (dv magnitudes, final state,
    list of arrival radii before each burn after the first)."""
    r0 = radii[0]
    state = np.concatenate([[r0, 0, 0], _vel(math.sqrt(MU / r0), di, +1)])
    remaining = di
    dvs, arrivals = [], []
    for k, (rk, vk, ang) in enumerate(zip(radii, speeds_after, angles)):
        side = +1 if k % 2 == 0 else -1
        if k > 0:
            arrivals.append(np.linalg.norm(state[:3]))
        remaining -= ang
        v_new = _vel(vk, remaining, side)
        dvs.append(np.linalg.norm(v_new - state[3:]))
        state = np.concatenate([state[:3], v_new])
        if k < len(radii) - 1:
            a = 1.0 / (2.0 / rk - vk * vk / MU)
            state = _coast(state, math.pi * math.sqrt(a ** 3 / MU))
    return np.array(dvs), state, np.array(arrivals)
