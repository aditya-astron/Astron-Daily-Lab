# Astron Built this AP
# Project 097 | Electronics and Circuit Analysis | Harness reflections and termination: Bergeron, FDTD and Laplace-domain line solvers
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Three independent solvers for a single uniform two-conductor line (a
differential harness pair treated in its odd mode) driven by a Thevenin
source Vs(t) behind Rs and closed by a receiver load.

1. Bergeron / method of characteristics, lossless line, time stepping.
   With forward and backward waves the line reduces to two delayed
   relations between the end voltages and currents (I1 into the line at
   the source end, I2 out of the line into the load):

       V2(t) + Z0 I2(t) = V1(t - Td) + Z0 I1(t - Td)
       V1(t) - Z0 I1(t) = V2(t - Td) - Z0 I2(t - Td)

   The load is a conductance plus any number of series R-C branches (a
   receiver input capacitance is the R = 0 case, an AC termination is
   R > 0), each discretised with the trapezoidal companion model. With
   dt = Td / M the delay is exact, so resistive cases are exact at the
   sample points and reactive ones are second order in dt.

2. FDTD (Yee leapfrog) on the RLGC telegrapher equations with constant
   R and G, Paul's half-cell end nodes. Second order in dz at fixed
   Courant number. Used to cross-check the Laplace solver on lossy lines.

3. Laplace-domain reference. The two-port solution with source and load
   reflection coefficients,

       V2/Vs = Z0/(Z0+Rs) * (1+GL) e^{-g l} / (1 - Gs GL e^{-2 g l})

   with Z0 = sqrt(Z/Y), g = sqrt(Z Y), Z = Zser(s) per metre (R, sL and any
   skin-effect term), Y = G(s) + sC, is evaluated on s = sigma + j w_k and
   inverted by FFT (the damped-Fourier / numerical Laplace method): the
   periodisation error e^{-sigma (T - t)} is pushed below 1e-7 by using
   only the first half of the window. The source edge is an erf step,

       Vs(t) = V/2 (1 + erf((t - t0) / (tau sqrt 2))),  Vs(s) = V e^{s^2 tau^2/2 - s t0} / s

   whose Gaussian spectrum makes the frequency truncation negligible. Its
   10-90 % rise time is 2.5631 tau.
"""
import numpy as np
from scipy.special import erf

MU0 = 4e-7 * np.pi
C0 = 299_792_458.0
RISE_PER_TAU = 2.0 * 1.2815515655446004   # 10-90 % of a Gaussian edge


# ---------------------------------------------------------------- sources
class ErfEdge:
    """Sum of erf steps: amplitude list, start times, common rise tau."""

    def __init__(self, amps, t0s, tr):
        self.amps = np.atleast_1d(np.asarray(amps, float))
        self.t0s = np.atleast_1d(np.asarray(t0s, float))
        self.tau = tr / RISE_PER_TAU

    def __call__(self, t):
        t = np.asarray(t, float)[..., None]
        return 0.5 * np.sum(self.amps * (1 + erf((t - self.t0s) /
                                                 (self.tau * np.sqrt(2)))), -1)

    def laplace(self, s):
        g = np.exp(s * s * self.tau ** 2 / 2)
        return g * np.sum(self.amps * np.exp(-s[..., None] * self.t0s), -1) / s

    @staticmethod
    def step(tr, v=1.0, t0=None):
        tau = tr / RISE_PER_TAU
        return ErfEdge([v], [6.5 * tau if t0 is None else t0], tr)

    @staticmethod
    def bits(bits, tbit, tr, v=1.0, t_start=None):
        """NRZ waveform between -v and +v, starting from -v at rest."""
        b = np.asarray(bits, int) * 2 - 1
        prev = np.concatenate([[-1], b[:-1]])
        k = np.nonzero(b != prev)[0]
        t_start = 6.5 * tr / RISE_PER_TAU if t_start is None else t_start
        # level offset -v is added by the caller through the 'dc' attribute
        e = ErfEdge(v * (b[k] - prev[k]), t_start + k * tbit, tr)
        e.dc = -v
        return e


# ------------------------------------------------------------------ loads
class Load:
    """Receiver load: shunt conductance G (1/R, 0 for open) plus series R-C
    branches given as (R, C) pairs; R = 0 is a plain capacitor."""

    def __init__(self, r_shunt=np.inf, branches=()):
        self.g = 0.0 if np.isinf(r_shunt) else 1.0 / r_shunt
        self.branches = [tuple(map(float, b)) for b in branches]

    def admittance(self, s):
        y = self.g + 0 * s
        for r, c in self.branches:
            y = y + s * c / (1 + s * r * c)
        return y


# ------------------------------------------------------------- Bergeron
def bergeron(z0, td, rs, load, vs, t_end, m=200):
    """Lossless line, dt = td/m. Returns t, V1 (source end), V2 (load)."""
    dt = td / m
    n = int(np.ceil(t_end / dt)) + 1
    t = np.arange(n) * dt
    v_src = vs(t) + getattr(vs, "dc", 0.0)
    dc = getattr(vs, "dc", 0.0)

    # Start from the DC steady state of the initial level: with no current
    # in the series-C branches the line sits at v_init everywhere.
    g = load.g
    v_init = dc / (1 + rs * g) if dc else 0.0
    i_init = v_init * g

    a_hist = np.empty(n)        # V1 + Z0 I1, read back m steps later at load
    b_hist = np.empty(n)        # V2 - Z0 I2, read back at source
    v1 = np.empty(n)
    v2 = np.empty(n)
    a0 = v_init + z0 * i_init
    b0 = v_init - z0 * i_init

    br = [(r, c, 1.0 / (r + dt / (2 * c)), dt / (2 * c)) for r, c in load.branches]
    vc = np.full(len(br), v_init)          # capacitor voltages
    ib = np.zeros(len(br))                 # branch currents
    g_eq = g + sum(b[2] for b in br)
    for k in range(n):
        bk = b_hist[k - m] if k >= m else b0
        ak = a_hist[k - m] if k >= m else a0
        i1 = (v_src[k] - bk) / (rs + z0)
        v1[k] = v_src[k] - rs * i1
        # branch current: i = G (v - vc_prev - h/(2C) i_prev)
        ih = np.array([-b[2] * (vc[j] + b[3] * ib[j]) for j, b in enumerate(br)])
        v = (ak - z0 * ih.sum()) / (1 + z0 * g_eq)
        i_new = np.array([b[2] * v for b in br]) + ih
        for j, b in enumerate(br):
            vc[j] += b[3] * (i_new[j] + ib[j])
        ib = i_new
        i2 = g * v + i_new.sum()
        v2[k] = v
        a_hist[k] = v1[k] + z0 * i1
        b_hist[k] = v - z0 * i2
    return t, v1, v2


def lattice_resistive(z0, td, rs, rl, vs, t):
    """Closed-form bounce series for purely resistive ends."""
    gs = (rs - z0) / (rs + z0)
    gl = 1.0 if np.isinf(rl) else (rl - z0) / (rl + z0)
    out = np.zeros_like(t)
    k = 0
    while (2 * k + 1) * td <= t[-1]:
        out += (gs * gl) ** k * vs(t - (2 * k + 1) * td)
        k += 1
    return z0 / (z0 + rs) * (1 + gl) * out


# ---------------------------------------------------------------- Laplace
class Line:
    """Per-metre line: odd-mode Z0 and velocity, plus optional losses.
    r_dc [ohm/m], skin coefficient k_skin [ohm/(m sqrt(rad/s))] giving
    Zint = sqrt(r_dc^2 + k_skin^2 s) (DC value r_dc, (1+j) sqrt(f) growth at
    high frequency, analytic in the right half plane so it stays causal),
    and shunt conductance g [S/m]. Dielectric loss of PTFE-insulated pairs
    is far below conductor loss at these rates and is left out."""

    def __init__(self, z0, v, length, r_dc=0.0, k_skin=0.0, g=0.0):
        self.L = z0 / v
        self.C = 1.0 / (z0 * v)
        self.z0, self.v, self.length = z0, v, length
        self.r_dc, self.k_skin, self.g = r_dc, k_skin, g

    @property
    def td(self):
        return self.length / self.v

    def zy(self, s):
        if self.k_skin:
            zint = np.sqrt(self.r_dc ** 2 + self.k_skin ** 2 * s)
        else:
            zint = self.r_dc + 0 * s
        z = zint + s * self.L
        y = self.g + s * self.C
        return z, y


def twisted_pair_skin(r_wire, sigma=5.8e7):
    """Loop (two-conductor) DC resistance and skin coefficient for round
    wires, proximity effect ignored: Zint_hf = sqrt(s mu0 / sigma) / (2 pi r)
    per conductor."""
    r_dc = 2.0 / (sigma * np.pi * r_wire ** 2)
    k = 2.0 * np.sqrt(MU0 / sigma) / (2 * np.pi * r_wire)
    return r_dc, k


def laplace_response(line, rs, load, vs, t_end, dt):
    """V1(t), V2(t) by numerical inverse Laplace on a 2 t_end window."""
    n = int(2 ** np.ceil(np.log2(2 * t_end / dt)))
    T = n * dt
    sigma = 2 * np.log(1e7) / T
    w = 2 * np.pi * np.fft.rfftfreq(n, dt)
    s = sigma + 1j * w
    z, y = line.zy(s)
    z0 = np.sqrt(z / y)
    gam = np.sqrt(z * y)
    yl = load.admittance(s)
    gl = (1 - z0 * yl) / (1 + z0 * yl)
    gs = (rs - z0) / (rs + z0)
    e1 = np.exp(-gam * line.length)
    e2 = e1 * e1
    den = 1 - gs * gl * e2
    vsrc = vs.laplace(s)
    v2s = vsrc * z0 / (z0 + rs) * (1 + gl) * e1 / den
    v1s = vsrc * z0 / (z0 + rs) * (1 + gl * e2) / den
    t = np.arange(n) * dt
    scale = np.exp(sigma * t) / dt
    v1 = np.fft.irfft(v1s, n) * scale
    v2 = np.fft.irfft(v2s, n) * scale
    keep = t <= t_end + 1e-15
    dc = getattr(vs, "dc", 0.0)
    if dc:
        # initial DC level is a constant solution of the linear network
        g = load.g
        rtot = rs + line.r_dc * line.length + (1 / g if g else np.inf)
        v2_0 = dc * ((1 / g) / rtot if g else 1.0)
        v1_0 = dc - rs * (dc / rtot if g else 0.0)
        v1, v2 = v1 + v1_0, v2 + v2_0
    return t[keep], v1[keep], v2[keep]


def invert_laplace(F, t_end, dt):
    """Same damped-FFT inversion for a bare transform F(s)."""
    n = int(2 ** np.ceil(np.log2(2 * t_end / dt)))
    T = n * dt
    sigma = 2 * np.log(1e7) / T
    s = sigma + 2j * np.pi * np.fft.rfftfreq(n, dt)
    t = np.arange(n) * dt
    f = np.fft.irfft(F(s), n) * np.exp(sigma * t) / dt
    keep = t <= t_end + 1e-15
    return t[keep], f[keep]


# ------------------------------------------------------------------- FDTD
def fdtd(line, rs, rl, cl, vs, t_end, nz=200, courant=0.5):
    """RLGC FDTD with constant R and G, resistive source, load RL || CL.
    End nodes carry half a cell of line capacitance and conductance."""
    dz = line.length / nz
    dt = courant * dz / line.v
    L, C, R, G = line.L, line.C, line.r_dc, line.g
    nt = int(np.ceil(t_end / dt))
    v = np.zeros(nz + 1)
    i = np.zeros(nz)
    a_i = (L / dt - R / 2) / (L / dt + R / 2)
    b_i = 1.0 / (dz * (L / dt + R / 2))
    a_v = (C / dt - G / 2) / (C / dt + G / 2)
    b_v = 1.0 / (dz * (C / dt + G / 2))
    # end nodes: Cn dV/dt + Gn V = (source/load current) -/+ line current
    c1 = dz * C / 2
    g1 = dz * G / 2 + 1.0 / rs
    cn = dz * C / 2 + cl
    gn = dz * G / 2 + (0.0 if np.isinf(rl) else 1.0 / rl)
    t_out = np.empty(nt + 1)
    v1o = np.empty(nt + 1)
    v2o = np.empty(nt + 1)
    t_out[0], v1o[0], v2o[0] = 0.0, 0.0, 0.0
    vs_prev = vs(0.0)
    for k in range(nt):
        i = a_i * i - b_i * (v[1:] - v[:-1])
        vs_new = vs((k + 1) * dt)
        v1n = ((c1 / dt - g1 / 2) * v[0] - i[0]
               + (vs_new + vs_prev) / (2 * rs)) / (c1 / dt + g1 / 2)
        vnn = ((cn / dt - gn / 2) * v[-1] + i[-1]) / (cn / dt + gn / 2)
        v[1:-1] = a_v * v[1:-1] - b_v * (i[1:] - i[:-1])
        v[0], v[-1] = v1n, vnn
        vs_prev = vs_new
        t_out[k + 1] = (k + 1) * dt
        v1o[k + 1], v2o[k + 1] = v[0], v[-1]
    return t_out, v1o, v2o


# ---------------------------------------------------------------- metrics
def crossing(t, y, level, start=0):
    """First time y crosses level upward at or after index start (linear)."""
    idx = np.nonzero((y[start:-1] < level) & (y[start + 1:] >= level))[0]
    if len(idx) == 0:
        return np.nan
    k = idx[0] + start
    return t[k] + (level - y[k]) / (y[k + 1] - y[k]) * (t[k + 1] - t[k])


def edge_metrics(t, y, v_final, band=0.05):
    """Overshoot, ringback and settling of a rising edge toward v_final."""
    t10 = crossing(t, y, 0.1 * v_final)
    t50 = crossing(t, y, 0.5 * v_final)
    t90 = crossing(t, y, 0.9 * v_final)
    over = (y.max() - v_final) / v_final
    k90 = np.searchsorted(t, t90) if np.isfinite(t90) else len(t) - 1
    ringback = (y[k90:].min()) / v_final
    outside = np.nonzero(np.abs(y - v_final) > band * v_final)[0]
    t_settle = t[outside[-1] + 1] if len(outside) and outside[-1] + 1 < len(t) else np.nan
    return dict(t10=t10, t50=t50, t90=t90, rise=t90 - t10,
                overshoot=over, ringback=ringback, settle=t_settle)
