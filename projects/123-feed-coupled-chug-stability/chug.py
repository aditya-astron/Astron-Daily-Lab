# Astron Built this AP
# Project 123 | Rocket propulsion and staging | Feed-coupled chug stability of a pressure-fed engine
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""
Low-frequency combustion instability (chugging) of a pressure-fed engine.

All variables are normalised by the operating point: pressures by p_c,
flows by mdot. Perturbations: phi = chamber, psi = manifold, mu = flow.

  chamber      theta_g dphi/dt = mu_i(t - tau) - phi       (Summerfield lag)
  injector     mu_i = (psi - phi) / (2 delta)               delta = dp_inj / p_c
  manifold     theta_m dpsi/dt = mu_l - mu_i                theta_m = C p_c / mdot
  line         psi = -Z_l(s) mu_l     (impedance looking back to the tank)

Eliminating the feed gives mu_i = -phi / (2 delta + Z_f) with
Z_f = 1 / (theta_m s + 1/Z_l), so the characteristic equation is

  D(s) = (theta_g s + 1)(2 delta + Z_f(s)) + exp(-s tau) = 0

and the open loop L = exp(-s tau) / ((theta_g s + 1)(2 delta + Z_f)) has no
right-half-plane poles because 2 delta + Z_f is positive real.

Line models (r = 2 delta_l is the linearised tank-orifice resistance):
  rigid        Z_l = 0 with theta_m = 0                (Z_f = 0)
  lumped       Z_l = theta_l s + r                     theta_l = (l/A) mdot / p_c
  distributed  Z_l = z_c (r + z_c t) / (z_c + r t),    t = tanh(s T),
               z_c = (a/A) mdot / p_c, T = l / a; lossless line, z_c T = theta_l.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import lambertw


@dataclass(frozen=True)
class Engine:
    theta_g: float          # chamber gas residence time [s]
    tau: float              # combustion time lag [s]
    delta: float            # injector drop / chamber pressure
    line: str = "rigid"     # rigid | lumped | distributed
    theta_m: float = 0.0    # manifold compliance time [s]
    z_c: float = 0.0        # normalised line characteristic impedance
    T: float = 0.0          # one-way line wave time [s]
    delta_l: float = 0.0    # tank orifice drop / chamber pressure

    @property
    def theta_l(self):
        return self.z_c * self.T

    def with_(self, **kw):
        return replace(self, **kw)


# ---------------------------------------------------------------- impedances

def line_impedance(e, s):
    """Z_l(s) and dZ_l/ds."""
    s = np.asarray(s, dtype=complex)
    r = 2.0 * e.delta_l
    if e.line == "lumped":
        return e.theta_l * s + r, np.full_like(s, e.theta_l)
    if e.line == "distributed":
        t = np.tanh(s * e.T)
        dt = e.T * (1.0 - t * t)
        den = e.z_c + r * t
        Z = e.z_c * (r + e.z_c * t) / den
        dZ = e.z_c * dt * (e.z_c**2 - r * r) / den**2
        return Z, dZ
    raise ValueError(e.line)


def feed_impedance(e, s):
    """Z_f(s) = 1/(theta_m s + 1/Z_l) and its derivative; zero for a rigid feed."""
    s = np.asarray(s, dtype=complex)
    if e.line == "rigid":
        return np.zeros_like(s), np.zeros_like(s)
    Zl, dZl = line_impedance(e, s)
    den = 1.0 + e.theta_m * s * Zl        # written this way so Z_l = 0 is allowed
    return Zl / den, (dZl - e.theta_m * Zl * Zl) / den**2


def char_eq(e, s):
    """D(s) and D'(s)."""
    s = np.asarray(s, dtype=complex)
    Zf, dZf = feed_impedance(e, s)
    ex = np.exp(-s * e.tau)
    g = e.theta_g * s + 1.0
    D = g * (2 * e.delta + Zf) + ex
    dD = e.theta_g * (2 * e.delta + Zf) + g * dZf - e.tau * ex
    return D, dD


def open_loop(e, s):
    s = np.asarray(s, dtype=complex)
    Zf, _ = feed_impedance(e, s)
    return np.exp(-s * e.tau) / ((e.theta_g * s + 1.0) * (2 * e.delta + Zf))


# ---------------------------------------------------------------- rigid feed

def rigid_root_lambert(e):
    """Rightmost root of theta_g s + 1 + P exp(-s tau) = 0, P = 1/(2 delta).

    With z = s + 1/theta_g:  z tau exp(z tau) = -(P tau/theta_g) exp(tau/theta_g),
    and for a scalar first-order DDE the principal branch is the rightmost root.
    """
    P = 1.0 / (2 * e.delta)
    arg = -(P * e.tau / e.theta_g) * math.exp(e.tau / e.theta_g)
    return complex(lambertw(arg, 0)) / e.tau - 1.0 / e.theta_g


def rigid_boundary(tau_over_theta):
    """Critical delta and chug frequency (times theta_g) for a rigid feed.

    On s = i w: |P| = sqrt(1 + (theta_g w)^2) and w tau = pi - atan(theta_g w).
    Solved for x = theta_g w on (0, pi/k) by bisection; delta_crit = 1/(2P).
    """
    k = tau_over_theta
    f = lambda x: x * k - math.pi + math.atan(x)
    lo, hi = 0.0, math.pi / k
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    x = 0.5 * (lo + hi)
    return 1.0 / (2.0 * math.sqrt(1.0 + x * x)), x


# ---------------------------------------------------------------- stability

def nyquist_count(e, n=None):
    """Number of right-half-plane roots from the winding of 1 + L(i w).

    The RHP contour runs clockwise and L -> 0 on the large arc, so
    Z = -Delta arg(1+L) over w in (-inf, inf) / 2 pi = -Delta arg over [0, inf) / pi.
    The sweep stops where |L| <= 1/(theta_g w 2 delta) is below 0.05, after
    which 1 + L stays in the right half plane.
    """
    w_max = 20.0 / (e.theta_g * 2 * e.delta)
    if n is None:
        # resolve the delay phase and the line resonances (spacing pi/T)
        dw = 0.03 / max(e.tau, e.T, e.theta_g)
        n = int(min(max(w_max / dw, 20_000), 3_000_000))
    w = np.linspace(0.0, w_max, n)
    ph = np.unwrap(np.angle(1.0 + open_loop(e, 1j * w)))
    return int(round(-(ph[-1] - ph[0]) / math.pi))


def newton(e, s0, tol=1e-12, it=60):
    s = complex(s0)
    for _ in range(it):
        D, dD = char_eq(e, s)
        step = complex(D / dD)
        # damp steps that leave the region the seed came from
        lim = 0.2 * max(abs(s), 1.0 / e.theta_g)
        if abs(step) > lim:
            step *= lim / abs(step)
        s -= step
        if abs(step) < tol * max(1.0, abs(s)):
            D, _ = char_eq(e, s)
            return s, abs(complex(D))
    D, _ = char_eq(e, s)
    return s, abs(complex(D))


def roots_in_box(e, sig=(-1500.0, 1500.0), w_max=None, nx=160, ny=600):
    """Roots with Im >= 0 in a box: seeds at local minima of |1+L|, then Newton."""
    if w_max is None:
        w_max = 12.0 / e.theta_g
    x = np.linspace(sig[0], sig[1], nx)
    y = np.linspace(0.0, w_max, ny)
    S = x[None, :] + 1j * y[:, None]
    F = np.abs(1.0 + open_loop(e, S))
    roots = []
    for i in range(1, ny - 1):
        for j in range(1, nx - 1):
            c = F[i, j]
            if c <= F[i - 1:i + 2, j - 1:j + 2].min():
                s, res = newton(e, S[i, j])
                if res > 1e-9 or s.imag < -1e-6:
                    continue
                if not (sig[0] - 50 <= s.real <= sig[1] + 50 and s.imag <= w_max * 1.05):
                    continue
                if all(abs(s - q) > 1e-6 * max(1.0, abs(s)) for q in roots):
                    roots.append(complex(s.real, abs(s.imag)))
    return sorted(roots, key=lambda q: -q.real)


def rightmost(e, **kw):
    r = roots_in_box(e, **kw)
    return r[0] if r else None


def is_stable(e):
    return nyquist_count(e) == 0


def critical_delta(e, lo=0.01, hi=0.6, step=0.01):
    """Smallest delta above which every grid point is stable, then bisected.

    Stability is not assumed monotone in delta: the grid is scanned from the
    top down and the first unstable point found fixes the bracket.
    """
    grid = np.arange(hi, lo - 1e-12, -step)
    last_stable = None
    for d in grid:
        if not is_stable(e.with_(delta=float(d))):
            if last_stable is None:
                return None  # unstable even at the top of the range
            a, b = float(d), last_stable
            for _ in range(24):
                m = 0.5 * (a + b)
                if is_stable(e.with_(delta=m)):
                    b = m
                else:
                    a = m
            return 0.5 * (a + b)
        last_stable = float(d)
    return lo  # stable over the whole range


# ---------------------------------------------------------------- nonlinear sim

def simulate(e, t_end, dt, kick=1e-6, record_every=1):
    """Nonlinear time-domain model, independent of the linear algebra above.

    Normalised states P_c, P_m (operating point 1, 1 + delta). Injector
    M_i = sign(dp) sqrt(|dp| / delta); burned flow is M_i(t - tau). The line is
    solved by the method of characteristics: F = P + z_c M runs downstream,
    G = P - z_c M upstream, so at the manifold F(t) = f(G(t - 2T)) where f
    applies the tank boundary P_0 = P_t - delta_l M_0 |M_0|. Lumped lines use
    an inertance ODE instead. RK4 with linear interpolation of the delayed
    histories, which are sampled on the step grid.
    """
    d = e.delta
    Pt = 1.0 + d + e.delta_l
    n = int(round(t_end / dt))
    Mi_hist = np.ones(n + 2)
    lag_n = e.tau / dt
    distributed = e.line == "distributed"
    lumped = e.line == "lumped"
    if distributed:
        G_hist = np.full(n + 2, 1.0 + d - e.z_c)
        lag2 = 2 * e.T / dt

    def interp(h, k_float, k_now, steady):
        if k_float < 0:
            return steady
        i = int(math.floor(k_float))
        fr = k_float - i
        if i + 1 > k_now:  # never reaches into the future when lag > dt
            return h[k_now]
        return h[i] * (1 - fr) + h[i + 1] * fr

    def tank_F(G):
        # delta_l M0^2 + z_c M0 + (G - Pt) = 0 for M0 > 0; lossless tank if delta_l = 0
        if e.delta_l == 0.0:
            M0 = (Pt - G) / e.z_c
        else:
            M0 = (-e.z_c + math.sqrt(e.z_c**2 - 4 * e.delta_l * (G - Pt))) / (2 * e.delta_l)
        return G + 2 * e.z_c * M0

    def inj(Pm, Pc):
        dp = Pm - Pc
        return math.copysign(math.sqrt(abs(dp) / d), dp)

    def rhs(t_k, y, k_now):
        Pc, Pm, Ml = y
        Mb = interp(Mi_hist, t_k - lag_n, k_now, 1.0)
        if e.line == "rigid":
            Pm = 1.0 + d
        Mi = inj(Pm, Pc)
        dPc = (Mb - Pc) / e.theta_g
        if e.line == "rigid":
            return np.array([dPc, 0.0, 0.0]), Mi, None
        if distributed:
            F = tank_F(interp(G_hist, t_k - lag2, k_now, 1.0 + d - e.z_c))
            Ml = (F - Pm) / e.z_c
            G = 2 * Pm - F
            dMl = 0.0
        else:
            G = None
            dMl = (Pt - e.delta_l * Ml * abs(Ml) - Pm) / e.theta_l
        dPm = (Ml - Mi) / e.theta_m
        return np.array([dPc, dPm, dMl]), Mi, G

    y = np.array([1.0 + kick, 1.0 + d, 1.0])
    out_t, out_pc = [], []
    for k in range(n):
        f1, Mi, G = rhs(k, y, k)
        Mi_hist[k] = Mi
        if distributed:
            G_hist[k] = G
        if k % record_every == 0:
            out_t.append(k * dt)
            out_pc.append(y[0])
        f2, _, _ = rhs(k + 0.5, y + 0.5 * dt * f1, k)
        f3, _, _ = rhs(k + 0.5, y + 0.5 * dt * f2, k)
        f4, _, _ = rhs(k + 1.0, y + dt * f3, k)
        y = y + dt / 6.0 * (f1 + 2 * f2 + 2 * f3 + f4)
    return np.array(out_t), np.array(out_pc) - 1.0


def fit_mode(t, x, t0):
    """Growth rate and frequency of the dominant oscillation from its peaks.

    Peaks of |x| after t0 are located with parabolic interpolation; log
    amplitude vs time is fitted by least squares and the frequency comes from
    the mean spacing of same-sign peaks.
    """
    m = t >= t0
    t, x = t[m], x[m]
    pk_t, pk_a, pk_s = [], [], []
    a = np.abs(x)
    for i in range(1, len(x) - 1):
        if a[i] >= a[i - 1] and a[i] > a[i + 1]:
            y0, y1, y2 = a[i - 1], a[i], a[i + 1]
            den = y0 - 2 * y1 + y2
            off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            h = t[1] - t[0]
            pk_t.append(t[i] + off * h)
            pk_a.append(y1 - 0.25 * (y0 - y2) * off)
            pk_s.append(np.sign(x[i]))
    pk_t, pk_a, pk_s = map(np.array, (pk_t, pk_a, pk_s))
    sigma = np.polyfit(pk_t, np.log(pk_a), 1)[0]
    pos = pk_t[pk_s > 0]
    w = 2 * math.pi / np.mean(np.diff(pos))
    return sigma, w
