# Astron Built this AP
# Project 128 | Attitude control | PWPF thruster modulation and attitude limit cycles
# Author: Aditya (aditya-astron)
# Date: 2026-12-26 IST
#
# Pulse-width pulse-frequency (PWPF) modulator driving on/off reaction control
# thrusters on one spacecraft axis, and a plain Schmitt trigger for comparison.
#
# Between thruster switchings the closed loop is linear time-invariant, so the
# simulator propagates it exactly with a matrix exponential and finds each
# switching instant by root-finding on the exact solution. No integration
# error accumulates, which lets the limit-cycle theory be checked tightly.

import numpy as np
from dataclasses import dataclass
from scipy.linalg import expm
from scipy.optimize import brentq

G0 = 9.80665


@dataclass(frozen=True)
class Modulator:
    """PWPF modulator: first-order filter tau f' = Km (e - u) - f into a
    Schmitt trigger that turns on at f >= Uon and off at f <= Uoff.

    e is the normalized torque command and u in {-1, 0, +1} the thruster
    output (also normalized, Um = 1).
    """
    Km: float = 4.5
    tau: float = 0.15
    Uon: float = 0.45
    Uoff: float = 0.15

    @property
    def h(self):
        return self.Uon - self.Uoff

    @property
    def dead_zone(self):
        # Off-phase filter settles to Km E; it must exceed Uon to fire.
        return self.Uon / self.Km

    @property
    def saturation(self):
        # On-phase filter settles to Km (E - 1); it must fall below Uoff to stop.
        return 1.0 + self.Uoff / self.Km

    def t_on(self, E):
        """On time of one pulse for constant input dead_zone < E < saturation.

        On phase: f decays from Uon toward Km (E - 1) and stops at Uoff,
          T_on = tau ln[(Uon - Km(E-1)) / (Uoff - Km(E-1))]
        """
        E = np.asarray(E, float)
        finf = self.Km * (E - 1.0)
        return self.tau * np.log((self.Uon - finf) / (self.Uoff - finf))

    def t_off(self, E):
        """Off time: f rises from Uoff toward Km E and fires at Uon,
          T_off = tau ln[(Km E - Uoff) / (Km E - Uon)]
        """
        E = np.asarray(E, float)
        finf = self.Km * E
        return self.tau * np.log((finf - self.Uoff) / (finf - self.Uon))

    def duty(self, E):
        on, off = self.t_on(E), self.t_off(E)
        return on / (on + off)

    def frequency(self, E):
        return 1.0 / (self.t_on(E) + self.t_off(E))

    def min_pulse(self):
        """Pulse width at the dead-zone edge, the smallest the modulator makes."""
        return float(self.t_on(self.dead_zone))

    def min_pulse_approx(self):
        # Small-h expansion of t_on at E = Uon/Km: tau h / (Km Um).
        return self.tau * self.h / self.Km


def open_loop_pulses(mod, E, t_end):
    """Exact event-driven response of the modulator to a constant input E,
    starting from f = 0 with the thruster off. Returns switch times
    [(t, u_after), ...]. Piecewise exponentials, no integration.
    """
    t, f, u = 0.0, 0.0, 0
    events = []
    while True:
        finf = mod.Km * (E - u)
        if u == 0:
            target = mod.Uon
            if finf <= target:
                return events
        else:
            target = mod.Uoff
            if finf >= target:
                return events
        dt = mod.tau * np.log((f - finf) / (target - finf))
        t += dt
        if t > t_end:
            return events
        f = target
        u = 1 - u
        events.append((t, u))


@dataclass(frozen=True)
class Axis:
    """Rigid single axis with a thruster pair giving torque +-F L."""
    inertia: float = 500.0      # kg m^2
    force: float = 1.0          # N per thruster
    arm: float = 1.0            # m
    isp: float = 220.0          # s, monopropellant hydrazine
    kp: float = 20.0            # N m / rad   (wn = 0.2 rad/s)
    kd: float = 140.0           # N m s / rad (zeta = 0.7)
    torque_dist: float = 0.0    # N m, constant disturbance

    @property
    def torque(self):
        return self.force * self.arm

    @property
    def mdot(self):
        return self.force / (G0 * self.isp)


class ClosedLoop:
    """State x = [theta, omega, f]. Command e = -(kp (theta - ref) + kd omega)/(F L).

    kind = "pwpf": guards act on the filter state f with feedback of u.
    kind = "schmitt": no filter; guards act on Km e directly, so the trigger
    thresholds in command units are Uon/Km and Uoff/Km, the same dead zone.
    """

    def __init__(self, axis, mod, ref=0.0, kind="pwpf"):
        if kind not in ("pwpf", "schmitt"):
            raise ValueError(kind)
        self.ax, self.mod, self.ref, self.kind = axis, mod, ref, kind
        a, m = axis, mod
        ke = -np.array([a.kp, a.kd, 0.0]) / a.torque     # e = ke . x + e0
        e0 = a.kp * ref / a.torque
        if kind == "pwpf":
            self.gw, self.g0 = np.array([0.0, 0.0, 1.0]), 0.0
        else:
            self.gw, self.g0 = m.Km * ke, m.Km * e0
        A = np.zeros((3, 3))
        A[0, 1] = 1.0
        A[2, :] = m.Km * ke / m.tau
        A[2, 2] -= 1.0 / m.tau
        self.A = A
        self._aug = {}
        for u in (-1, 0, 1):
            c = np.array([0.0,
                          (a.torque * u + a.torque_dist) / a.inertia,
                          m.Km * (e0 - u) / m.tau])
            M = np.zeros((4, 4))
            M[:3, :3] = A
            M[:3, 3] = c
            self._aug[u] = M
        self._phi_cache = {}

    def propagate(self, x, u, dt):
        key = (u, dt)
        P = self._phi_cache.get(key)
        if P is None:
            P = expm(self._aug[u] * dt)
            if len(self._phi_cache) < 64:
                self._phi_cache[key] = P
        return P[:3, :3] @ x + P[:3, 3]

    def guard(self, x):
        return float(self.gw @ x + self.g0)

    def guards(self, u):
        """Return [(level, sign, next_u)]: switch when sign*(s - level) >= 0."""
        m = self.mod
        if u == 0:
            return [(m.Uon, +1, +1), (-m.Uon, -1, -1)]
        if u == 1:
            return [(m.Uoff, -1, 0)]
        return [(-m.Uoff, +1, 0)]

    def simulate(self, x0, t_end, h=0.02):
        """Exact hybrid simulation. Returns dict with switch log and samples."""
        x = np.array(x0, float)
        if self.kind == "schmitt":
            x[2] = 0.0
        t, u = 0.0, 0
        log = []                         # (t, u_after, x)
        ts, xs, us = [0.0], [x.copy()], [0]
        on_time = np.zeros(2)            # [+ thruster, - thruster]
        while t < t_end - 1e-12:
            dt = min(h, t_end - t)
            xn = self.propagate(x, u, dt)
            hit = None
            for level, sgn, nu in self.guards(u):
                g1 = sgn * (self.guard(xn) - level)
                if g1 >= 0.0:
                    g0 = sgn * (self.guard(x) - level)
                    if g0 >= 0.0:
                        s = 0.0
                    else:
                        fn = lambda s_: sgn * (self.guard(
                            self.propagate_uncached(x, u, s_)) - level)
                        s = brentq(fn, 0.0, dt, xtol=1e-13, rtol=1e-15)
                    if hit is None or s < hit[0]:
                        hit = (s, nu)
            if hit is not None:
                s, nu = hit
                xn = self.propagate_uncached(x, u, s) if s > 0 else x.copy()
                dt = s
            if u != 0:
                on_time[0 if u > 0 else 1] += dt
            t += dt
            x = xn
            if hit is not None:
                u = hit[1]
                log.append((t, u, x.copy()))
            ts.append(t)
            xs.append(x.copy())
            us.append(u)
        return {"t": np.array(ts), "x": np.array(xs), "u": np.array(us),
                "log": log, "on_time": on_time,
                "fuel": on_time.sum() * self.ax.mdot}

    def propagate_uncached(self, x, u, dt):
        P = expm(self._aug[u] * dt)
        return P[:3, :3] @ x + P[:3, 3]


def pulses(log):
    """Pair on/off switch events into (t_start, width, sign) pulses."""
    out, start = [], None
    for t, u, _ in log:
        if u != 0:
            start = (t, u)
        elif start is not None:
            out.append((start[0], t - start[0], start[1]))
            start = None
    return out


def steady_fuel_rate(axis, plist, t_min):
    """Fuel rate over a whole number of cycles: from the first pulse after
    t_min to the last pulse of the same sign, counting pulses in between."""
    p = [q for q in plist if q[0] >= t_min]
    if len(p) < 2:
        return np.nan
    sign = p[0][2]
    last = max(i for i, q in enumerate(p) if q[2] == sign)
    if last == 0:
        return np.nan
    span = p[last][0] - p[0][0]
    width = sum(q[1] for q in p[:last])
    return axis.mdot * width / span


def firing_angle(axis, mod, rate, kind="pwpf"):
    """Attitude at which a slow outward drift at |omega| = rate fires a pulse.

    Schmitt: fires when e itself reaches the dead zone,
      (kp theta + kd rate) / (F L) = E_d.
    PWPF: the filter tracks Km e with a lag of about tau, so the pulse starts
    when e(t - tau) reaches E_d, after a further drift of rate * tau.
    """
    theta = (axis.torque * mod.dead_zone - axis.kd * rate) / axis.kp
    return theta + (rate * mod.tau if kind == "pwpf" else 0.0)


def pwpf_width(axis, mod, rate_in):
    """Closed-loop PWPF pulse width at the edge of the dead zone.

    The pulse starts with f = Uon while e is still about E_d + kp rate tau /
    (F L) (the filter lag). While firing, e ramps down at
    beta = (kd alpha - kp rate_in) / (F L), so the on-phase filter is
      f(t) = Km (e0 - 1 - beta (t - tau)) + [Uon - Km (e0 - 1 + beta tau)] exp(-t/tau)
    and the pulse ends at f = Uoff. With beta = 0 this is Modulator.t_on.
    The kp alpha t^2 / 2 term is dropped: it is 1e-6 of e over 10 ms.
    """
    m = mod
    alpha = axis.torque / axis.inertia
    e0 = m.dead_zone + axis.kp * rate_in * m.tau / axis.torque
    beta = (axis.kd * alpha - axis.kp * rate_in) / axis.torque
    c = m.Uon - m.Km * (e0 - 1.0 + beta * m.tau)

    def f(t):
        return m.Km * (e0 - 1.0 - beta * (t - m.tau)) + c * np.exp(-t / m.tau) - m.Uoff

    return brentq(f, 0.0, 10.0 * m.tau, xtol=1e-15)


def symmetric_rate(axis, mod, kind="pwpf"):
    """Drift rate of the symmetric two-sided cycle: a pulse fired at rate a
    must reverse it exactly, alpha W(a) = 2 a."""
    alpha = axis.torque / axis.inertia
    W = pwpf_width if kind == "pwpf" else schmitt_width
    return brentq(lambda a: alpha * W(axis, mod, a) - 2 * a, 1e-12, 1e-2,
                  xtol=1e-18)


def schmitt_width(axis, mod, rate_in):
    """Schmitt-trigger pulse width for a pulse fired while drifting outward
    at rate_in. In the outward-positive frame the thruster decelerates the
    drift at alpha = F L / I. During the pulse the rate term of the command
    falls by kd alpha t while the angle term grows by kp (rate_in t -
    alpha t^2 / 2). The trigger releases when e has dropped by h / Km:
      (kp alpha / 2) t^2 + (kd alpha - kp rate_in) t - F L h / Km = 0
    """
    a = axis.torque / axis.inertia
    A = 0.5 * axis.kp * a
    B = axis.kd * a - axis.kp * rate_in
    C = -axis.torque * mod.h / mod.Km
    return (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A)


def steady_fuel_rate(axis, plist, t_min):
    """Fuel rate over a whole number of cycles: from the first pulse after
    t_min to the last pulse of the same sign, counting pulses in between."""
    p = [q for q in plist if q[0] >= t_min]
    if len(p) < 2:
        return np.nan
    sign = p[0][2]
    last = max(i for i, q in enumerate(p) if q[2] == sign)
    if last == 0:
        return np.nan
    span = p[last][0] - p[0][0]
    width = sum(q[1] for q in p[:last])
    return axis.mdot * width / span


def firing_angle(axis, mod, rate, kind="pwpf"):
    """Attitude at which a slow outward drift at |omega| = rate fires a pulse.

    Schmitt: fires when e itself reaches the dead zone,
      (kp theta + kd rate) / (F L) = E_d.
    PWPF: the filter tracks Km e with a lag of about tau, so the pulse starts
    when e(t - tau) reaches E_d, after a further drift of rate * tau.
    """
    theta = (axis.torque * mod.dead_zone - axis.kd * rate) / axis.kp
    return theta + (rate * mod.tau if kind == "pwpf" else 0.0)


def pwpf_width(axis, mod, rate_in):
    """Closed-loop PWPF pulse width at the edge of the dead zone.

    The pulse starts with f = Uon while e is still about E_d + kp rate tau /
    (F L) (the filter lag). While firing, e ramps down at
    beta = (kd alpha - kp rate_in) / (F L), so the on-phase filter is
      f(t) = Km (e0 - 1 - beta (t - tau)) + [Uon - Km (e0 - 1 + beta tau)] exp(-t/tau)
    and the pulse ends at f = Uoff. With beta = 0 this is Modulator.t_on.
    The kp alpha t^2 / 2 term is dropped: it is 1e-6 of e over 10 ms.
    """
    m = mod
    alpha = axis.torque / axis.inertia
    e0 = m.dead_zone + axis.kp * rate_in * m.tau / axis.torque
    beta = (axis.kd * alpha - axis.kp * rate_in) / axis.torque
    c = m.Uon - m.Km * (e0 - 1.0 + beta * m.tau)

    def f(t):
        return m.Km * (e0 - 1.0 - beta * (t - m.tau)) + c * np.exp(-t / m.tau) - m.Uoff

    return brentq(f, 0.0, 10.0 * m.tau, xtol=1e-15)


def symmetric_rate(axis, mod, kind="pwpf"):
    """Drift rate of the symmetric two-sided cycle: a pulse fired at rate a
    must reverse it exactly, alpha W(a) = 2 a."""
    alpha = axis.torque / axis.inertia
    W = pwpf_width if kind == "pwpf" else schmitt_width
    return brentq(lambda a: alpha * W(axis, mod, a) - 2 * a, 1e-12, 1e-2,
                  xtol=1e-18)


def schmitt_width(axis, mod, rate_in):
    """Schmitt-trigger pulse width for a pulse fired while drifting outward
    at rate_in. In the outward-positive frame the thruster decelerates the
    drift at alpha = F L / I. During the pulse the rate term of the command
    falls by kd alpha t while the angle term grows by kp (rate_in t -
    alpha t^2 / 2). The trigger releases when e has dropped by h / Km:
      (kp alpha / 2) t^2 + (kd alpha - kp rate_in) t - F L h / Km = 0
    """
    a = axis.torque / axis.inertia
    A = 0.5 * axis.kp * a
    B = axis.kd * a - axis.kp * rate_in
    C = -axis.torque * mod.h / mod.Km
    return (-B + np.sqrt(B * B - 4 * A * C)) / (2 * A)


def schmitt_symmetric_rate(axis, mod):
    """Drift rate of the symmetric Schmitt cycle: a pulse fired at rate a must
    reverse it exactly, alpha W(a) = 2 a."""
    alpha = axis.torque / axis.inertia
    return brentq(lambda a: alpha * schmitt_width(axis, mod, a) - 2 * a,
                  1e-9, 1.0)


def one_sided_threshold(axis, width, theta_f):
    """Smallest constant disturbance that turns the two-sided cycle one-sided:
    after a pulse the drift dw/2 must reverse inside the 2 theta_f band,
    (dw/2)^2 / (2 Td / I) < 2 theta_f  ->  Td > I dw^2 / (16 theta_f)."""
    dw = axis.torque * width / axis.inertia
    return axis.inertia * dw * dw / (16.0 * theta_f)


def two_sided_cycle(axis, theta_f, width):
    """Symmetric two-sided limit cycle with no disturbance. Each pulse of the
    given width reverses the drift from -a to +a with a = dw/2,
    dw = F L width / I. Under constant thrust the pulse traces a parabola that
    leaves at the angle it entered, so per half cycle the vehicle spends
    `width` firing and 2 theta_f / a coasting across the band:

      period    = 2 (width + 2 theta_f / a)   (~ 8 theta_f / dw)
      fuel rate = 2 mdot width / period
    """
    dw = axis.torque * width / axis.inertia
    a = 0.5 * dw
    period = 2.0 * (width + 2.0 * theta_f / a)
    return {"dw": dw, "rate": a, "period": period,
            "fuel_rate": 2.0 * axis.mdot * width / period}


def one_sided_fuel_rate(axis):
    """With a constant disturbance the thrusters must cancel its angular
    impulse on average, so mean torque = Td and the fuel rate is fixed
    by momentum alone: Td / (L g0 Isp), whatever the controller does."""
    return abs(axis.torque_dist) / (axis.arm * G0 * axis.isp)
