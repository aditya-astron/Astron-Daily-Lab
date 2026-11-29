# Astron Built this AP
# Project 069 | PID and control systems | Launch vehicle TVC pitch autopilot: drift-minimum vs load relief
# Author: Aditya (aditya-astron)
# Date: 2026-11-29 IST
"""
Rigid-body pitch plane of an aerodynamically unstable launch vehicle at max-q,
frozen coefficients, gimballed main engine, PD attitude loop plus angle-of-attack
feedback.

States and equations (small angles, inertial frame aligned with the nominal
velocity at the frozen point):

    alpha  = theta - zdot/V + vw/V                 vw: lateral wind, +z
    zddot  = a_x theta + L_a alpha + a_c delta     thrust tilt, normal force, gimbal side force
    thddot = mu_a alpha - mu_c delta               CP ahead of CG (mu_a > 0 is unstable)
    delta  : 2nd-order servo  wa^2 / (s^2 + 2 za wa s + wa^2), optional delay (Pade)
    delta_c = Kp theta + Kd thetadot + Ka alpha

Static balance under steady wind forces delta = (mu_a/mu_c) alpha = c alpha. The
lateral acceleration is then zero for every alpha only if

    Ka = c + r Kp,       r = (L_a + a_c c) / a_x               (drift-minimum)

which puts the drift pole exactly at the origin. With the short-term stiffness
held at S = Kp + Ka = (wn^2 + mu_a)/mu_c, the family Kp in [0, S] runs from
pure attitude hold (Ka = 0) through drift-minimum to load-minimum (Kp = 0,
the vehicle weathercocks and alpha -> 0).
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm

D2R = np.pi / 180.0


@dataclass(frozen=True)
class Vehicle:
    mass: float = 250e3        # kg at max-q
    inertia: float = 5.0e7     # kg m^2, pitch
    thrust: float = 4.5e6      # N, all gimballed
    drag: float = 0.4e6        # N
    speed: float = 450.0       # m/s
    qbar: float = 35e3         # Pa
    area: float = 10.2         # m^2 (3.6 m diameter)
    cn_alpha: float = 3.0      # 1/rad, whole vehicle
    l_alpha: float = 8.0       # m, CP ahead of CG
    l_c: float = 20.0          # m, gimbal behind CG

    @property
    def n_alpha(self):
        return self.qbar * self.area * self.cn_alpha

    @property
    def mu_a(self):
        return self.n_alpha * self.l_alpha / self.inertia

    @property
    def mu_c(self):
        return self.thrust * self.l_c / self.inertia

    @property
    def a_x(self):
        return (self.thrust - self.drag) / self.mass

    @property
    def L_a(self):
        return self.n_alpha / self.mass

    @property
    def a_c(self):
        return self.thrust / self.mass


@dataclass(frozen=True)
class Servo:
    wa: float = 30.0           # rad/s
    za: float = 0.7
    delay: float = 0.04        # s, transport delay (compute + bus)
    pade: int = 0              # Pade order in state space; 0 = no delay states
    limit: float = 6.0 * D2R   # gimbal angle limit
    rate: float = 20.0 * D2R   # gimbal rate limit


@dataclass(frozen=True)
class Gains:
    kp: float
    kd: float
    ka: float


def stiffness_design(v: Vehicle, wn=1.6, zeta=0.7):
    """S = Kp + Ka and Kd from the short-term model s^2 + mu_c Kd s + mu_c S - mu_a."""
    return (wn ** 2 + v.mu_a) / v.mu_c, 2 * zeta * wn / v.mu_c


def drift_ratio(v: Vehicle):
    c = v.mu_a / v.mu_c
    return c, (v.L_a + v.a_c * c) / v.a_x


def drift_min_gains(v: Vehicle, wn=1.6, zeta=0.7):
    S, kd = stiffness_design(v, wn, zeta)
    c, r = drift_ratio(v)
    kp = (S - c) / (1 + r)
    return Gains(kp, kd, S - kp)


def family(v: Vehicle, kp, wn=1.6, zeta=0.7):
    S, kd = stiffness_design(v, wn, zeta)
    return Gains(kp, kd, S - kp)


def drift_pole_quasistatic(v: Vehicle, g: Gains):
    """Drift pole with the attitude loop in static balance (singular perturbation).

    delta = c alpha, theta = (c - Ka) alpha / Kp, alpha from the kinematics, so
    zddot = lam (zdot - vw) with
        lam = -mu_c [a_x (c - Ka) + (L_a + a_c c) Kp] / (V mu_c (Kp + Ka - c)).
    """
    c, _ = drift_ratio(v)
    num = v.a_x * (c - g.ka) + (v.L_a + v.a_c * c) * g.kp
    return -num / (v.speed * (g.kp + g.ka - c))


def pade(T, n):
    """State-space (A, B, C, D) of the [n/n] Pade approximant of exp(-sT)."""
    from math import factorial
    k = np.arange(n + 1)
    a = np.array([factorial(2 * n - i) * factorial(n) / (factorial(2 * n) * factorial(i) * factorial(n - i))
                  for i in k]) * T ** k
    num = a * (-1.0) ** k
    # transfer num(s)/den(s), coefficients in ascending powers; normalise to monic
    den = a[::-1] / a[-1]
    num = num[::-1] / a[-1]
    A = np.zeros((n, n))
    A[0, :] = -den[1:]
    A[1:, :-1] = np.eye(n - 1)
    B = np.zeros((n, 1)); B[0, 0] = 1.0
    D = num[0]
    C = (num[1:] - D * den[1:]).reshape(1, n)
    return A, B, C, np.array([[D]])


def open_loop(v: Vehicle, s: Servo, g: Gains, drift=True):
    """Plant broken at the servo command.

    Returns (A, B, Bw, C, Dw): xdot = A x + B u + Bw vw, y = C x + Dw vw with
    y = Kp theta + Kd thetadot + Ka alpha and the loop closed by u = y.
    State: [zdot, theta, thetadot, delta, deltadot, pade...]; zdot is dropped
    when drift=False (short-term model, alpha = theta + vw/V).
    """
    V = v.speed
    n = 5 + s.pade
    A = np.zeros((n, n)); B = np.zeros(n); Bw = np.zeros(n)
    # alpha = th - zd/V + vw/V
    al = np.zeros(n); al[1] = 1.0
    if drift:
        al[0] = -1.0 / V
    alw = 1.0 / V
    if drift:
        A[0] = v.a_x * np.eye(n)[1] + v.L_a * al
        A[0, 3] += v.a_c
        Bw[0] = v.L_a * alw
    A[1, 2] = 1.0
    A[2] = v.mu_a * al
    A[2, 3] -= v.mu_c
    Bw[2] = v.mu_a * alw
    A[3, 4] = 1.0
    A[4, 3] = -s.wa ** 2
    A[4, 4] = -2 * s.za * s.wa
    if s.pade:
        Ap, Bp, Cp, Dp = pade(s.delay, s.pade)
        A[5:, 5:] = Ap
        B[5:] = Bp[:, 0]
        A[4, 5:] = s.wa ** 2 * Cp[0]
        B[4] = s.wa ** 2 * Dp[0, 0]
    else:
        B[4] = s.wa ** 2
    C = g.kp * np.eye(n)[1] + g.kd * np.eye(n)[2] + g.ka * al
    Dw = g.ka * alw
    if not drift:
        keep = [i for i in range(n) if i != 0]
        A = A[np.ix_(keep, keep)]; B = B[keep]; Bw = Bw[keep]; C = C[keep]
    return A, B, Bw, C, Dw


def closed_loop(v, s, g, drift=True, k=1.0):
    A, B, Bw, C, Dw = open_loop(v, s, g, drift)
    return A + k * np.outer(B, C), Bw + k * B * Dw


def loop_tf(v, s, g, w, drift=True, exact_delay=True):
    """Loop transfer L(jw) = -C (jwI - A)^-1 B for negative-feedback convention
    (the -1 point). With exact_delay the delay is exp(-jwT), not Pade."""
    s0 = replace(s, pade=0) if exact_delay else s
    A, B, _, C, _ = open_loop(v, s0, g, drift)
    I = np.eye(len(A))
    w = np.atleast_1d(w)
    G = np.array([C @ np.linalg.solve(1j * wi * I - A, B) for wi in w])
    if exact_delay and s.delay:
        G = G * np.exp(-1j * w * s.delay)
    return -G


def stable(Acl, tol=0.0):
    return np.max(np.linalg.eigvals(Acl).real) < tol


def gain_margins_eig(v, s, g, drift=False, kmax=50.0):
    """Stable interval [k_lo, k_hi] of a loop gain scale k by eigenvalue bisection."""
    def ok(k):
        return stable(closed_loop(v, s, g, drift, k)[0])
    assert ok(1.0)

    def bisect(a, b):          # ok(a) != ok(b)
        fa = ok(a)
        for _ in range(80):
            m = 0.5 * (a + b)
            if ok(m) == fa:
                a = m
            else:
                b = m
        return 0.5 * (a + b)
    k_lo = bisect(1.0, 1e-6)
    k_hi = bisect(1.0, kmax) if not ok(kmax) else np.inf
    return k_lo, k_hi


def margins_freq(v, s, g, drift=False, wmin=1e-3, wmax=400.0, npts=20000):
    """Gain margins from -180 deg crossings of L(jw) (plus w = 0), phase margin
    and delay margin at the gain crossover. Exact delay."""
    w = np.logspace(np.log10(wmin), np.log10(wmax), npts)
    L = loop_tf(v, s, g, w, drift)

    def refine(f, a, b):
        fa = f(a)
        for _ in range(100):
            m = 0.5 * (a + b)
            if np.sign(f(m)) == np.sign(fa):
                a, fa = m, f(m)
            else:
                b = m
        return 0.5 * (a + b)

    Lw = lambda x: loop_tf(v, s, g, x, drift)[0]
    # -180 crossings: Im L = 0 with Re L < 0
    gms = []
    L0 = loop_tf(v, s, g, 1e-9, drift)[0].real
    if L0 < 0:
        gms.append(1.0 / abs(L0))
    im = L.imag
    for i in np.nonzero(np.sign(im[:-1]) != np.sign(im[1:]))[0]:
        wc = refine(lambda x: Lw(x).imag, w[i], w[i + 1])
        Lc = Lw(wc)
        if Lc.real < 0:
            gms.append(1.0 / abs(Lc))
    lo = max([x for x in gms if x < 1], default=0.0)
    hi = min([x for x in gms if x > 1], default=np.inf)
    # highest gain crossover |L| = 1
    mag = np.abs(L) - 1
    idx = np.nonzero(np.sign(mag[:-1]) != np.sign(mag[1:]))[0]
    i = idx[-1]
    wc = refine(lambda x: abs(Lw(x)) - 1, w[i], w[i + 1])
    pm = np.angle(Lw(wc)) + np.pi           # distance from -180, rad
    pm = (pm + np.pi) % (2 * np.pi) - np.pi
    return dict(k_lo=lo, k_hi=hi, wc=wc, pm=pm, delay_margin=pm / wc)


def routh_short_term(v: Vehicle, s: Servo, g: Gains):
    """Closed-form gain interval of the short-term quartic (no delay):
    (s^2 + 2 za wa s + wa^2)(s^2 - mu_a) + k mu_c wa^2 (Kd s + Kp + Ka) = 0.
    Hurwitz: a0 > 0 gives k_lo; a3 a2 a1 - a1^2 - a3^2 a0 > 0 is a quadratic in k."""
    wa, za, ma, mc = s.wa, s.za, v.mu_a, v.mu_c
    K = g.kp + g.ka
    a3, a2 = 2 * za * wa, wa ** 2 - ma
    a1 = (-2 * za * wa * ma, mc * wa ** 2 * g.kd)      # a1 = p + q k
    a0 = (-wa ** 2 * ma, mc * wa ** 2 * K)
    p, q = a1
    u, t = a0
    # a3 a2 (p + q k) - (p + q k)^2 - a3^2 (u + t k) > 0
    c2 = -q * q
    c1 = a3 * a2 * q - 2 * p * q - a3 ** 2 * t
    c0 = a3 * a2 * p - p * p - a3 ** 2 * u
    roots = np.sort(np.roots([c2, c1, c0]).real)
    k_lo = max(-u / t, -p / q, roots[0])
    return k_lo, roots[1]


def wind_profile(t, shear=20.0, t0=1.0, t1=5.0, gust=9.0, tg=8.0, Tg=3.0):
    """Linear shear 0 -> shear m/s over [t0, t1], then a 1-cosine gust of
    amplitude `gust` and length Tg starting at tg."""
    t = np.asarray(t, float)
    w = shear * np.clip((t - t0) / (t1 - t0), 0, 1)
    inside = (t >= tg) & (t <= tg + Tg)
    w = w + np.where(inside, 0.5 * gust * (1 - np.cos(2 * np.pi * (t - tg) / Tg)), 0.0)
    return w


def simulate(v, s, g, wind, t_end=25.0, dt=1e-3, limits=True):
    """RK4 of the pitch plane with the servo command limited in angle and the
    servo rate clipped. With a delay the command is sampled every dt and held
    in a ring buffer (exact for dt | delay); without one the controller is
    evaluated inside each RK4 stage. Returns dict of time histories."""
    n = int(round(t_end / dt))
    t = np.arange(n + 1) * dt
    nd = int(round(s.delay / dt))
    buf = np.zeros(nd + 1)
    V = v.speed
    x = np.zeros(6)      # z, zdot, theta, thetadot, delta, deltadot
    out = np.zeros((n + 1, 9))

    def alpha(x, vw):
        return x[2] - x[1] / V + vw / V

    def command(x, vw):
        uc = g.kp * x[2] + g.kd * x[3] + g.ka * alpha(x, vw)
        return np.clip(uc, -s.limit, s.limit) if limits else uc

    def f(x, u, vw):
        a = alpha(x, vw)
        if u is None:        # no delay: continuous-time controller
            u = command(x, vw)
        dd = x[5]
        if limits:
            dd = np.clip(dd, -s.rate, s.rate)
        return np.array([
            x[1],
            v.a_x * x[2] + v.L_a * a + v.a_c * x[4],
            x[3],
            v.mu_a * a - v.mu_c * x[4],
            dd,
            s.wa ** 2 * (u - x[4]) - 2 * s.za * s.wa * x[5],
        ])

    vw_all = wind(t)
    vw_half = wind(t[:-1] + 0.5 * dt)
    for i in range(n + 1):
        vw = vw_all[i]
        a = alpha(x, vw)
        uc = command(x, vw)
        buf = np.roll(buf, 1); buf[0] = uc
        u = buf[nd] if nd else None
        out[i] = [t[i], x[0], x[1], x[2], x[3], x[4], a, vw, uc]
        if i == n:
            break
        vm = vw_half[i]; v1 = vw_all[i + 1]
        k1 = f(x, u, vw)
        k2 = f(x + 0.5 * dt * k1, u, vm)
        k3 = f(x + 0.5 * dt * k2, u, vm)
        k4 = f(x + dt * k3, u, v1)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if limits:
            x[4] = np.clip(x[4], -s.limit, s.limit)
    keys = ["t", "z", "zdot", "theta", "thetadot", "delta", "alpha", "vw", "delta_c"]
    return {k: out[:, j] for j, k in enumerate(keys)}


def step_wind_exact(v, s, g, vw0, t):
    """Exact closed-loop response to a step wind (no delay, no limits) by the
    matrix exponential of the augmented system."""
    Acl, Bw = closed_loop(v, replace(s, pade=0), g, drift=True)
    n = len(Acl)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = Acl
    M[:n, n] = Bw * vw0
    xs = []
    for ti in np.atleast_1d(t):
        E = expm(M * ti)
        xs.append(E[:n, n])
    return np.array(xs)
