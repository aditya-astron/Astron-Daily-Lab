# Astron Built this AP
# Project 139 | PID and control systems | Relay autotuning: exact limit cycle vs describing function
# Author: Aditya (aditya-astron)
# Date: 2026-12-31 IST
#
# Astrom-Hagglund relay feedback on a lag-plus-delay plant
#
#     G(s) = K exp(-L s) / ((T1 s + 1)(T2 s + 1)),   T2 = 0 allowed
#
# A relay of amplitude d with hysteresis eps closes the loop around G and the
# loop settles into a limit cycle of half-period h and output amplitude a. The
# textbook autotuner reads the ultimate point off that cycle with the first
# harmonic only (describing function):
#
#     Ku_df = 4 d / (pi a),   wu_df = pi / h
#
# This module computes the cycle exactly and checks the describing-function
# reading against the true ultimate point.
#
# Exact cycle. Between switches the plant input is constant, so the rational
# part propagates exactly with Phi(t) = exp(A t), Gam(t) = int_0^t exp(A s) B ds
# (one augmented expm). With the plant input u = +d on [0, h) and -d on
# [h, 2h), a symmetric periodic state needs x(h) = -x(0):
#
#     x0 = -(I + Phi(h))^-1 Gam(h) d
#
# The relay command leads u by L, so it flips to -d at t = h - L (mod 2h), and
# that is where y must first reach +eps. One scalar root in h.
#
# Independent checks: an event-driven simulation from rest (exact propagation,
# switching instants by root finding, a queue for the delayed input changes)
# and Tsypkin's frequency-domain condition for the same cycle,
#
#     (4 d / pi) sum_{k odd} Im G(j k w) / k = -eps,   w = pi / h,
#
# which is the exact value of y at the instant the command switches up.

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar


class Plant:
    """K exp(-L s) / ((T1 s + 1)(T2 s + 1)) with a state-space rational part."""

    def __init__(self, K, T1, T2, L):
        if T1 <= 0 or T2 < 0 or L < 0:
            raise ValueError("need T1 > 0, T2 >= 0, L >= 0")
        self.K, self.T1, self.T2, self.L = float(K), float(T1), float(T2), float(L)
        if T2 == 0:
            self.A = np.array([[-1.0 / T1]])
            self.B = np.array([K / T1])
            self.C = np.array([1.0])
        else:
            # x1: first lag driven by u, x2: second lag driven by x1, y = x2
            self.A = np.array([[-1.0 / T1, 0.0], [1.0 / T2, -1.0 / T2]])
            self.B = np.array([K / T1, 0.0])
            self.C = np.array([0.0, 1.0])
        self.n = self.A.shape[0]

    def G(self, w):
        s = 1j * np.asarray(w, dtype=float)
        return self.K * np.exp(-s * self.L) / ((self.T1 * s + 1) * (self.T2 * s + 1))

    def phase(self, w):
        """Unwrapped phase of G(jw) in rad, monotone decreasing."""
        w = np.asarray(w, dtype=float)
        return -w * self.L - np.arctan(w * self.T1) - np.arctan(w * self.T2)

    def propagators(self, t):
        """Phi = exp(A t), Gam = int_0^t exp(A s) B ds."""
        n = self.n
        M = np.zeros((n + 1, n + 1))
        M[:n, :n] = self.A
        M[:n, n] = self.B
        E = expm(M * t)
        return E[:n, :n], E[:n, n]

    def ultimate(self):
        """True ultimate frequency and gain: arg G(j wu) = -pi, Ku = 1/|G|."""
        hi = 1.0
        while self.phase(hi) > -np.pi:
            hi *= 2.0
        wu = brentq(lambda w: self.phase(w) + np.pi, 1e-12, hi, xtol=1e-15, rtol=1e-15)
        return wu, 1.0 / abs(self.G(wu))


# ---------------------------------------------------------------------------
# Exact symmetric relay limit cycle
# ---------------------------------------------------------------------------

class Cycle:
    """Symmetric relay cycle with plant input +d on [0, h), -d on [h, 2h)."""

    def __init__(self, plant, d, h):
        self.p, self.d, self.h = plant, float(d), float(h)
        Phi, Gam = plant.propagators(h)
        self.x0 = -np.linalg.solve(np.eye(plant.n) + Phi, Gam * d)

    def y_half(self, t):
        Phi, Gam = self.p.propagators(t)
        return float(self.p.C @ (Phi @ self.x0 + Gam * self.d))

    def y(self, t):
        t = t % (2 * self.h)
        return self.y_half(t) if t < self.h else -self.y_half(t - self.h)

    def amplitude(self, n=400):
        """max |y| over the cycle (symmetry: max |y| over the first half)."""
        ts = np.linspace(0.0, self.h, n + 1)
        ys = np.array([self.y_half(t) for t in ts])
        i = int(np.argmax(np.abs(ys)))
        sgn = np.sign(ys[i])
        lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, n)]
        r = minimize_scalar(lambda t: -sgn * self.y_half(t), bounds=(lo, hi),
                            method="bounded", options={"xatol": 1e-12 * self.h})
        return max(abs(ys[i]), abs(self.y_half(r.x)))


def _residual(plant, d, eps, h):
    c = Cycle(plant, d, h)
    return c.y(h - plant.L) - eps, c


def _valid(cyc, eps, n=300):
    """y must stay below +eps between the up-switch (-L) and the down-switch (h-L)."""
    L, h = cyc.p.L, cyc.h
    ts = np.linspace(-L, h - L, n + 1)[1:-1]
    return all(cyc.y(t) < eps + 1e-12 * max(1.0, abs(eps)) for t in ts)


def relay_cycle(plant, d, eps=0.0, h_max=None, n_scan=400):
    """Exact half-period h and amplitude a of the relay limit cycle.

    Scans h on a log grid for sign changes of the switching residual, refines
    with brentq and keeps the first root whose cycle switches nowhere else.
    """
    if plant.L <= 0 and eps <= 0:
        raise ValueError("an ideal relay around a delay-free lag has no finite cycle")
    scale = plant.L + plant.T1 + plant.T2
    h_max = h_max or 20.0 * scale
    # the fundamental cycle has h > L: after u flips, y still has to travel
    # from its extreme to the switching level before the next command change.
    # Shorter roots are the unstable fast cycles of a relay with delay.
    h_min = plant.L * (1 + 1e-9) if plant.L > 0 else 1e-4 * scale
    hs = np.geomspace(h_min, h_max, n_scan)
    rs = [_residual(plant, d, eps, h)[0] for h in hs]
    for i in range(len(hs) - 1):
        if rs[i] == 0 or rs[i] * rs[i + 1] < 0:
            h = brentq(lambda x: _residual(plant, d, eps, x)[0], hs[i], hs[i + 1],
                       xtol=1e-14 * hs[i + 1], rtol=1e-14)
            cyc = Cycle(plant, d, h)
            # rising crossing at the down-switch, and no earlier crossing
            dt = 1e-7 * h
            rising = cyc.y(h - plant.L) > cyc.y(h - plant.L - dt)
            if rising and _valid(cyc, eps):
                return h, cyc.amplitude(), cyc
    raise RuntimeError("no relay limit cycle found")


def tsypkin_residual(plant, d, eps, w, n_terms=200001):
    """(4d/pi) sum_{k odd} Im G(j k w)/k + eps; zero at the exact cycle frequency."""
    k = np.arange(1, n_terms + 1, 2, dtype=float)
    return 4 * d / np.pi * np.sum(plant.G(k * w).imag / k) + eps


def tsypkin_frequency(plant, d, eps, w_lo, w_hi, n_terms=200001):
    return brentq(lambda w: tsypkin_residual(plant, d, eps, w, n_terms), w_lo, w_hi,
                  xtol=1e-14, rtol=1e-13)


def fopdt_cycle(K, T, L, d, eps=0.0):
    """Closed form for T2 = 0.

    After u steps to +d at the trough y = -a, y = Kd - (Kd + a) exp(-t/T). The
    command flips where y = eps, u flips L later where y = +a. This gives
        a = Kd - (Kd - eps) exp(-L/T),
        h = L + T ln((Kd + a) / (Kd - eps)).
    """
    a = K * d - (K * d - eps) * np.exp(-L / T)
    h = L + T * np.log((K * d + a) / (K * d - eps))
    return h, a


# ---------------------------------------------------------------------------
# Event-driven simulation from rest (independent of the periodic algebra)
# ---------------------------------------------------------------------------

def simulate_relay(plant, d, eps=0.0, n_switch=60, n_sample=200):
    """Run the relay loop from x = 0 with the command initially +d and u = 0
    until the first command reaches the plant.

    Returns the command switch times, their direction, and the max |y| over
    the last full cycle.
    """
    L = plant.L
    x = np.zeros(plant.n)
    t, u, cmd = 0.0, 0.0, d
    pending = [(L, d)]           # (time the plant input changes, new value)
    switches = []                # (time, new command)
    seg_max = []                 # (t_end, max |y| in segment)

    # look ahead at most one short time constant at a time so the sampled
    # segment stays fine enough to bracket crossings and peaks
    chunk = 0.5 * min(v for v in (L, plant.T1, plant.T2) if v > 0)
    while len(switches) < n_switch:
        is_event = bool(pending) and pending[0][0] <= t + chunk
        t_next = pending[0][0] if is_event else t + chunk
        span = t_next - t
        level = eps if cmd > 0 else -eps
        sgn = 1.0 if cmd > 0 else -1.0     # +: wait for y to rise to eps

        def yrel(s):
            Phi, Gam = plant.propagators(s)
            return sgn * (plant.C @ (Phi @ x + Gam * u) - level)

        ss = np.linspace(0.0, span, n_sample + 1)
        vals = np.array([yrel(s) for s in ss])
        # first sign change after the start; at the start of a segment that
        # follows a switch y is moving away from the new threshold
        hit = np.nonzero((vals[1:] > 0) & (vals[:-1] <= 0))[0]
        if len(hit):
            j = hit[0]
            ymax = np.max(np.abs(sgn * vals[:j + 2] + level))
            s_hit = brentq(yrel, ss[j], ss[j + 1], xtol=1e-13 * max(span, 1.0), rtol=1e-14)
            Phi, Gam = plant.propagators(s_hit)
            x = Phi @ x + Gam * u
            t += s_hit
            cmd = -cmd
            switches.append((t, cmd))
            pending.append((t + L, cmd))
            pending.sort()
            seg_max.append((t, ymax))
            continue
        ymax = np.max(np.abs(sgn * vals + level))
        Phi, Gam = plant.propagators(span)
        x = Phi @ x + Gam * u
        t = t_next
        seg_max.append((t, ymax))
        if is_event:
            u = pending.pop(0)[1]

    ts = np.array([s[0] for s in switches])
    # period from the last two up-switches
    ups = ts[[i for i, s in enumerate(switches) if s[1] > 0]]
    period = ups[-1] - ups[-2]
    amp = max(m for (te, m) in seg_max if te > ups[-2] + 1e-9 * period)
    return period / 2.0, amp, switches


# ---------------------------------------------------------------------------
# PID design from one Nyquist point, and evaluation on the true plant
# ---------------------------------------------------------------------------

def zn_pid(Ku, wu):
    Tu = 2 * np.pi / wu
    return 0.6 * Ku, 0.5 * Tu, 0.125 * Tu


def tyreus_luyben_pi(Ku, wu):
    Tu = 2 * np.pi / wu
    return Ku / 3.2, 2.2 * Tu, 0.0


def pm_pid(Ku, wu, pm_deg, alpha=4.0, N=None):
    """Move the ultimate point onto the unit circle at phase -180 + pm.

    Since G(j wu) = -1/Ku, the loop C G lands at -exp(j pm) exactly when
    C(j wu) = Ku exp(j pm). With Ti = alpha Td and x = wu Td the controller
    shape is c(x) = 1 + 1/(j alpha x) + j x / (1 + j x / N), so solve
    arg c(x) = pm for x and set Kp = Ku / |c(x)|. For the ideal PID (N None)
    this is closed form: Kp = Ku cos(pm), x - 1/(alpha x) = tan(pm).
    Exact if (Ku, wu) is the true ultimate point.
    """
    pm = np.radians(pm_deg)
    if N is None:
        tp = np.tan(pm)
        x = (tp + np.sqrt(tp * tp + 4.0 / alpha)) / 2.0
        return Ku * np.cos(pm), alpha * x / wu, x / wu

    def shape(x):
        return 1 + 1 / (1j * alpha * x) + 1j * x / (1 + 1j * x / N)

    # arg c rises from -90 deg, peaks, then falls back towards 0: take the
    # low-x branch (smallest derivative action that reaches the phase)
    xs = np.geomspace(1e-3, 1e3, 4000)
    ph = np.angle(shape(xs))
    k = int(np.argmax(ph))
    if ph[k] <= pm:
        raise ValueError(f"filter N = {N} cannot lead {pm_deg} deg at alpha = {alpha}")
    x = brentq(lambda v: np.angle(shape(v)) - pm, xs[0], xs[k], xtol=1e-15, rtol=1e-15)
    return Ku / abs(shape(x)), alpha * x / wu, x / wu


def pid_frf(w, Kp, Ti, Td, N=None):
    s = 1j * np.asarray(w, dtype=float)
    I = 1.0 / (Ti * s) if Ti and np.isfinite(Ti) else 0.0
    D = 0.0 if Td == 0 else (Td * s if N is None else Td * s / (1 + Td * s / N))
    return Kp * (1 + I + D)


def margins(plant, Kp, Ti, Td, N=None, w_lo=None, w_hi=None, n=20000):
    """Phase margin (deg), gain margin (dB), Ms and crossover of C G.

    PM is the worst over all gain crossings; GM is read at the first -180 deg
    crossing above that crossover.
    """
    wu, _ = plant.ultimate()
    w_lo = w_lo or wu * 1e-3
    w_hi = w_hi or wu * 1e2
    w = np.geomspace(w_lo, w_hi, n)
    Lw = pid_frf(w, Kp, Ti, Td, N) * plant.G(w)
    mag = np.abs(Lw)
    ms = np.max(1.0 / np.abs(1 + Lw))
    # unwrapped loop phase: plant analytic + controller angle
    ph = plant.phase(w) + np.angle(pid_frf(w, Kp, Ti, Td, N))

    def Lph(x):
        return plant.phase(x) + np.angle(pid_frf(x, Kp, Ti, Td, N))

    # every gain crossing counts; report the worst phase margin
    pms = []
    for i in np.nonzero((mag[:-1] - 1) * (mag[1:] - 1) <= 0)[0]:
        x = brentq(lambda v: abs(pid_frf(v, Kp, Ti, Td, N) * plant.G(v)) - 1, w[i], w[i + 1],
                   xtol=1e-15, rtol=1e-14)
        m = np.degrees(Lph(x) + np.pi) % 360.0
        pms.append((m if m <= 180.0 else m - 360.0, x))
    pm, wc = min(pms)
    return pm, _gm(plant, Kp, Ti, Td, N, w, ph, wc, Lph), ms, wc


def _gm(plant, Kp, Ti, Td, N, w, ph, wc, Lph):
    """Gain margin at the first phase crossing above wc."""
    j = np.nonzero((ph[:-1] + np.pi) * (ph[1:] + np.pi) <= 0)[0]
    j = [k for k in j if w[k] > wc * 0.999] or list(j)
    w180 = brentq(lambda x: Lph(x) + np.pi, w[j[0]], w[j[0] + 1], xtol=1e-15, rtol=1e-14)
    return -20 * np.log10(abs(pid_frf(w180, Kp, Ti, Td, N) * plant.G(w180)))


def simulate_pid(plant, Kp, Ti, Td, N=10.0, t_end=None, dt=None, t_load=None, load=1.0):
    """Unit set-point step at t = 0 and an input load step at t_load.

    Exact ZOH plant discretisation, input delay as an integer sample buffer,
    PID with backward-Euler integral and filtered derivative on measurement.
    Returns t, y, u, IAE of the set-point and load phases, set-point overshoot.
    """
    L = plant.L
    dt = dt or L / 100.0
    nd = int(round(L / dt))
    assert abs(nd * dt - L) < 1e-9 * max(L, 1.0), "dt must divide L"
    wu, _ = plant.ultimate()
    Tu = 2 * np.pi / wu
    t_load = t_load if t_load is not None else 15 * Tu
    t_end = t_end or 30 * Tu
    n = int(np.ceil(t_end / dt))
    Phi, Gam = plant.propagators(dt)
    x = np.zeros(plant.n)
    buf = np.zeros(nd)            # control samples in transit
    integ, dfilt, y_prev = 0.0, 0.0, 0.0
    Tf = Td / N if Td > 0 else 0.0
    ts = np.arange(n) * dt
    ys, us = np.zeros(n), np.zeros(n)
    for k in range(n):
        y = plant.C @ x
        r = 1.0
        e = r - y
        if Td > 0:
            dfilt = (Tf * dfilt - Td * (y - y_prev)) / (Tf + dt)
        u = Kp * (e + integ + dfilt)
        if Ti and np.isfinite(Ti):
            integ += dt / Ti * e
        y_prev = y
        ys[k], us[k] = y, u
        if nd:
            u_in = buf[0]
            buf[:-1] = buf[1:]
            buf[-1] = u
        else:
            u_in = u
        dist = load if ts[k] >= t_load else 0.0
        x = Phi @ x + Gam * (u_in + dist)
    sp = ts < t_load
    iae_sp = np.sum(np.abs(1.0 - ys[sp])) * dt
    iae_ld = np.sum(np.abs(1.0 - ys[~sp])) * dt
    overshoot = max(0.0, np.max(ys[sp]) - 1.0)
    return ts, ys, us, iae_sp, iae_ld, overshoot
