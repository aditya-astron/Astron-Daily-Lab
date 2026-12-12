# Astron Built this AP
# Project 098 | Signal Processing | Gardner symbol timing recovery for a QPSK telemetry demodulator
# Author: Aditya (aditya-astron)
# Date: 2026-12-12 IST
"""
Gardner timing error detector (TED), cubic Farrow interpolator and a
second-order timing loop for root-raised-cosine QPSK, plus the closed forms
used to check them.

Time is normalised to the symbol period, T = 1. After the matched filter the
overall pulse is the raised cosine p(t) with p(0) = 1, and each rail carries
iid +-1 symbols, so the per-rail noise variance is sigma^2 = N0/Es.

Gardner TED (one sample per symbol plus one midway):

    e_k = I_mid (I_{k-1} - I_k) + Q_mid (Q_{k-1} - Q_k)

S-curve. Write S(eps) = sum_m p(m - 1/2 + eps) [p(m - 1 + eps) - p(m + eps)]
per rail. Poisson summation leaves only the +-1/T aliases (P(f) is band
limited to (1+a)/2), the DC terms cancel between the two lags, and

    S(eps) = -4 I sin(2 pi eps),  I = int P(v) P(1-v) sin(pi v) dv

Only the roll-off band contributes. With v = 1/2 + x the product of the two
cosine tapers is cos^2(pi x / a)/4 and the integral closes to

    I = sin(pi a / 2) / (pi (4 - a^2))

so the detector gain per rail is K = 8 pi I, about 2 pi a / 4 for small a:
the Gardner detector goes blind as the excess bandwidth goes to zero.
"""
import math

import numpy as np
from scipy.integrate import quad


# ----------------------------------------------------------------- pulses
def rc_pulse(t, a):
    """Raised cosine, p(0) = 1, zero at nonzero integers."""
    t = np.asarray(t, dtype=float)
    den = 1.0 - (2.0 * a * t) ** 2
    sing = np.abs(den) < 1e-10
    safe = np.where(sing, 1.0, den)
    p = np.sinc(t) * np.cos(np.pi * a * t) / safe
    return np.where(sing, (np.pi / 4.0) * np.sinc(1.0 / (2.0 * a)), p)


def rrc_pulse(t, a):
    """Root raised cosine (unnormalised); rrc * rrc = rc."""
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    z = np.abs(t) < 1e-12
    s = np.abs(np.abs(t) - 1.0 / (4.0 * a)) < 1e-12
    g = ~(z | s)
    tg = t[g]
    out[g] = (np.sin(np.pi * tg * (1 - a)) + 4 * a * tg * np.cos(np.pi * tg * (1 + a))) / (
        np.pi * tg * (1 - (4 * a * tg) ** 2))
    out[z] = 1 - a + 4 * a / np.pi
    out[s] = (a / math.sqrt(2)) * ((1 + 2 / np.pi) * math.sin(np.pi / (4 * a))
                                   + (1 - 2 / np.pi) * math.cos(np.pi / (4 * a)))
    return out


def rc_spectrum(f, a):
    """Raised-cosine spectrum P(f), T = 1, so integral of P = p(0) = 1."""
    f = abs(f)
    f1, f2 = (1 - a) / 2, (1 + a) / 2
    if f <= f1:
        return 1.0
    if f >= f2:
        return 0.0
    return 0.5 * (1 + math.cos(math.pi / a * (f - f1)))


# ---------------------------------------------------------------- S-curve
def scurve_amp_closed(a):
    """Per-rail S-curve amplitude 4 I with I in closed form."""
    return 4.0 * math.sin(math.pi * a / 2) / (math.pi * (4.0 - a * a))


def scurve_amp_quad(a):
    """Same amplitude from the Poisson-summation integral by quadrature."""
    lo, hi = (1 - a) / 2, (1 + a) / 2
    val, _ = quad(lambda v: rc_spectrum(v, a) * rc_spectrum(1 - v, a) * math.sin(math.pi * v),
                  lo, hi, epsabs=1e-14, epsrel=1e-13)
    return 4.0 * val


def scurve_sum(eps, a, M=4000):
    """Per-rail S-curve by direct time-domain summation over symbols."""
    eps = np.atleast_1d(np.asarray(eps, dtype=float))
    m = np.arange(-M, M + 1)[:, None]
    return np.sum(rc_pulse(m - 0.5 + eps, a) * (rc_pulse(m - 1 + eps, a) - rc_pulse(m + eps, a)), axis=0)


# ------------------------------------------------------------------- MCRB
def mcrb_xi_closed(a):
    """xi = int f^2 |G|^2 / int |G|^2 for the RRC pulse."""
    return 1.0 / 12.0 + a * a * (0.25 - 2.0 / math.pi ** 2)


def mcrb_xi_quad(a):
    num, _ = quad(lambda f: f * f * rc_spectrum(f, a), 0, (1 + a) / 2, points=[(1 - a) / 2], epsabs=1e-15)
    den, _ = quad(lambda f: rc_spectrum(f, a), 0, (1 + a) / 2, points=[(1 - a) / 2], epsabs=1e-15)
    return num / den


def mcrb(blt, esn0_lin, a):
    """Modified CRB on timing variance, in symbol periods squared."""
    return blt / (8.0 * math.pi ** 2 * mcrb_xi_closed(a) * esn0_lin)


# ------------------------------------------------- exact TED statistics at lock
def _c(j, a):
    """Midpoint sample weights: y_mid,k = sum_j c(j) a_{k-j}, c(j) = p(j - 1/2)."""
    return rc_pulse(np.asarray(j, dtype=float) - 0.5, a)


def ted_var_lock_closed(a, sigma2, J=4000, rho1=0.0):
    """Per-rail E[e^2] at eps = 0 for iid +-1 symbols in Gaussian noise.

    Signal part (self-noise): 2 sum c^2 - 4 p(1/2)^2. Noise parts follow from
    Isserlis; E[n_mid (n_{k-1} - n_k)] = 0 by symmetry, rho1 is the noise
    correlation at one symbol spacing (zero for an ideal raised cosine).
    """
    c = _c(np.arange(-J, J + 2), a)
    sc2 = float(np.sum(c * c))
    ph = float(rc_pulse(0.5, a))
    return (2 * sc2 - 4 * ph * ph) + sigma2 * sc2 * 2 * (1 - rho1) + 2 * sigma2 + 2 * sigma2 ** 2 * (1 - rho1)


def self_noise_acf(a, maxlag, J=60):
    """Exact per-rail autocorrelation R(l) = E[e_0 e_l] of the noise-free TED
    output at perfect timing, from fourth moments of iid +-1 symbols:
    E[a_p a_q a_r a_s] = 1 if the indices pair up, else 0."""
    j = np.arange(-J, J + 2)
    cj = _c(j, a)
    P = -j[:, None]               # index of a in e_0 midpoint
    out = np.zeros(maxlag + 1)
    for l in range(maxlag + 1):
        Rr = (l - j)[None, :]     # index of a in e_l midpoint
        W = cj[:, None] * cj[None, :]
        acc = np.zeros_like(W)
        for q, sq in ((-1, 1.0), (0, -1.0)):
            for s, ss in ((l - 1, 1.0), (l, -1.0)):
                m = ((P == q) & (Rr == s)) | ((P == Rr) & (q == s)) | ((P == s) & (Rr == q))
                acc += sq * ss * m
        out[l] = np.sum(W * acc)
    return out


def rc_dpulse(t, a, h=1e-5):
    """dp/dt by central difference (truncation ~ h^2 p''' / 6 < 1e-10)."""
    t = np.asarray(t, dtype=float)
    return (rc_pulse(t + h, a) - rc_pulse(t - h, a)) / (2 * h)


def _e4(u, w, x, z):
    """E[(u.a)(w.a)(x.a)(z.a)] for iid +-1 symbols: the three Gaussian pairings
    plus the fourth cumulant kappa4 = E[a^4] - 3 = -2 on the diagonal."""
    return (u @ w) * (x @ z) + (u @ x) * (w @ z) + (u @ z) * (w @ x) - 2.0 * np.sum(u * w * x * z)


class TedForms:
    """Per-rail Gardner TED at perfect timing written as products of linear
    forms in the symbol vector, so any second-order statistic of the TED and
    of its timing sensitivities follows exactly from _e4.

        s_k  = y_mid,k * D_k                  (self-noise, noise free)
        gA_k = d e_k / d eps_{k-1} = 1/2 y'_mid D + y_mid y'_{k-1}
        gB_k = d e_k / d eps_k     = 1/2 y'_mid D - y_mid y'_k
    """

    def __init__(self, a, J=80):
        self.a = a
        self.n = np.arange(-J, J + 1)

    def vec(self, k):
        n, a = self.n, self.a
        mid = rc_pulse(k - 0.5 - n, a)
        dmid = rc_dpulse(k - 0.5 - n, a)
        D = (n == k - 1).astype(float) - (n == k).astype(float)
        dprev = rc_dpulse(k - 1 - n, a)
        dcur = rc_dpulse(k - n, a)
        return mid, dmid, D, dprev, dcur

    def s_acf(self, maxlag):
        m0, _, D0, _, _ = self.vec(0)
        return np.array([_e4(m0, D0, *self.vec(l)[0:3:2]) for l in range(maxlag + 1)])

    def gain(self):
        """E[gA + gB] = dS/deps at 0 (per rail)."""
        mid, dmid, D, dprev, dcur = self.vec(0)
        return float(dmid @ D + mid @ (dprev - dcur))

    def g_s_cross(self, maxlag):
        """C_A(m) = E[gA_k s_{k-m}], C_B(m) = E[gB_k s_{k-m}], m = 0..maxlag."""
        mid, dmid, D, dprev, dcur = self.vec(0)
        CA, CB = np.zeros(maxlag + 1), np.zeros(maxlag + 1)
        for m in range(maxlag + 1):
            sm, _, Dm, _, _ = self.vec(-m)
            common = 0.5 * _e4(dmid, D, sm, Dm)
            CA[m] = common + _e4(mid, dprev, sm, Dm)
            CB[m] = common - _e4(mid, dcur, sm, Dm)
        return CA, CB


def self_noise_bias(a, h, kd_total, rails=2, maxlag=60, J=100):
    """Steady-state timing offset from the correlation between the loop's own
    self-noise jitter and the pattern-dependent detector gain.

    With e_k = s_k + gA_k eps_{k-1} + gB_k eps_k and the integrator forcing
    E[e] = 0, eps = mean + sum_{l>=1} h_l s_{k-l} gives
        mean = (1/Kd) sum_l h_l (E[gA_k s_{k-1-l}] + E[gB_k s_{k-l}]).
    Rails are independent, so each cross-correlation scales by the rail count.
    """
    tf = TedForms(a, J)
    # windows for s_{k-m} must stay inside the symbol vector; the cross terms
    # decay below 1e-9 by m = 40, so 40 symbols of margin is ample
    L = min(maxlag, len(h) - 2, J - 40)
    CA, CB = tf.g_s_cross(L + 1)
    l = np.arange(1, L + 1)
    return rails * float(np.sum(h[l] * (CA[l + 1] + CB[l]))) / kd_total


# ------------------------------------------------------------ signal model
def make_signal(nsym, a, sps, esn0_db, rng, tau0=0.0, ppm=0.0, span=16, noise_span=12):
    """Matched-filter output samples for QPSK with rails +-1.

    The noise-free part is built from the closed-form raised cosine at the
    exact (drifting) symbol times t_n = n (1 + ppm 1e-6) + tau0, so the only
    approximation is the pulse truncation at +-span symbols. Noise is white
    Gaussian passed through unit-energy RRC taps, giving per-rail variance
    N0/Es and the raised-cosine correlation.
    Returns (y, symbols, t_true) with t_true in symbol periods.
    """
    d = 1.0 + ppm * 1e-6
    sym = (rng.choice([-1.0, 1.0], nsym) + 1j * rng.choice([-1.0, 1.0], nsym))
    tn = np.arange(nsym) * d + tau0
    nsamp = int(math.ceil((tn[-1] + span) * sps)) + 1
    y = np.zeros(nsamp, dtype=complex)
    k = np.arange(-span * sps, span * sps + 1)
    m0 = np.floor(tn * sps).astype(int)
    for kk in k:                                  # one pass per window offset
        m = m0 + kk
        ok = (m >= 0) & (m < nsamp)
        y[m[ok]] += sym[ok] * rc_pulse(m[ok] / sps - tn[ok], a)
    if esn0_db is not None:
        sigma = math.sqrt(10 ** (-esn0_db / 10))
        h = rrc_pulse(np.arange(-noise_span * sps, noise_span * sps + 1) / sps, a)
        h /= math.sqrt(np.sum(h * h))
        w = rng.standard_normal(nsamp + len(h)) + 1j * rng.standard_normal(nsamp + len(h))
        y += sigma * np.convolve(w, h, mode="valid")[:nsamp]
    return y, sym, tn


def noise_rho(a, sps, lag_sym, noise_span=12):
    """Correlation of the generated noise at a lag of lag_sym symbols."""
    h = rrc_pulse(np.arange(-noise_span * sps, noise_span * sps + 1) / sps, a)
    h /= math.sqrt(np.sum(h * h))
    L = int(round(lag_sym * sps))
    return float(np.sum(h[:len(h) - L] * h[L:]))


# ------------------------------------------------------------ interpolators
def interp_cubic(y, t):
    """Cubic Lagrange (Farrow) interpolation at fractional sample index t."""
    t = np.asarray(t, dtype=float)
    n = np.floor(t).astype(int)
    mu = t - n
    ym1, y0, y1, y2 = y[n - 1], y[n], y[n + 1], y[n + 2]
    c3 = (y2 - ym1) / 6 + (y0 - y1) / 2
    c2 = (y1 + ym1) / 2 - y0
    c1 = y1 - y0 - c2 - c3
    return ((c3 * mu + c2) * mu + c1) * mu + y0


def interp_linear(y, t):
    t = np.asarray(t, dtype=float)
    n = np.floor(t).astype(int)
    mu = t - n
    return y[n] + mu * (y[n + 1] - y[n])


def interp_parabolic(y, t, alpha=0.5):
    """Erup-Gardner-Harris piecewise parabolic interpolator."""
    t = np.asarray(t, dtype=float)
    n = np.floor(t).astype(int)
    mu = t - n
    ym1, y0, y1, y2 = y[n - 1], y[n], y[n + 1], y[n + 2]
    v2 = alpha * (y2 - y1 - y0 + ym1)
    v1 = -alpha * (y2 + ym1) + (1 + alpha) * y1 - (1 - alpha) * y0
    return (v2 * mu + v1) * mu + y0


# -------------------------------------------------------------------- TED
def ted_open_loop(y, sps, t_on, interp=interp_cubic):
    """Gardner TED with strobes at given on-time sample indices."""
    yon = interp(y, t_on)
    ymid = interp(y, 0.5 * (t_on[1:] + t_on[:-1]))
    d = yon[:-1] - yon[1:]
    return ymid.real * d.real + ymid.imag * d.imag


# --------------------------------------------------------------- the loop
def loop_gains(blt, zeta, kd):
    """PI gains for the discrete second-order loop eps_{k+1} = eps_k + v_k,
    v_k = K1 e_k + K2 sum e, e = -kd eps (standard bilinear design)."""
    th = blt / (zeta + 0.25 / zeta)
    den = 1 + 2 * zeta * th + th * th
    return 4 * zeta * th / den / kd, 4 * th * th / den / kd


def loop_impulse(k1, k2, kd, n):
    """Response of eps to a unit impulse injected into e (linear model)."""
    h = np.zeros(n)
    eps, integ = 0.0, 0.0
    for k in range(n):
        h[k] = eps
        e = -kd * eps + (1.0 if k == 0 else 0.0)
        integ += k2 * e
        eps = eps + k1 * e + integ
    return h


def loop_blt(k1, k2, kd, n=200000):
    """Noise bandwidth B_L T = (1/2) sum h^2 * (kd K1 normalisation) -- defined
    so that a unit-gain loop with white input of PSD S gives var = 2 B_L T S/kd^2."""
    h = loop_impulse(k1, k2, kd, n)
    return 0.5 * kd * kd * float(np.sum(h * h))


def predicted_var(R, h):
    """Linear-model timing variance sum_l R(l) r_h(l), R one-sided ACF of the
    TED noise and r_h the deterministic autocorrelation of the loop response."""
    L = len(R) - 1
    rh = np.array([np.sum(h[:len(h) - l] * h[l:]) for l in range(L + 1)])
    return float(R[0] * rh[0] + 2 * np.sum(R[1:] * rh[1:]))


def run_loop(y, sps, t0, k1, k2, nsym, interp=interp_cubic):
    """Closed-loop Gardner recovery. Returns on-time strobe indices t_k
    (fractional samples). Plain Python per symbol: the loop is causal."""
    yr = [complex(v) for v in y]
    t_prev = t0 - sps
    t = t0
    integ = 0.0
    out = np.empty(nsym)

    def cub(tt):
        n = int(tt)
        mu = tt - n
        ym1, y0, y1, y2 = yr[n - 1], yr[n], yr[n + 1], yr[n + 2]
        c3 = (y2 - ym1) / 6 + (y0 - y1) / 2
        c2 = (y1 + ym1) / 2 - y0
        c1 = y1 - y0 - c2 - c3
        return ((c3 * mu + c2) * mu + c1) * mu + y0

    f = cub if interp is interp_cubic else (lambda tt: complex(interp(y, np.array([tt]))[0]))
    yp = f(t_prev)
    tmax = len(yr) - 3
    for k in range(nsym):
        if t >= tmax or t < 1:    # ran off the record after repeated cycle slips
            return out[:k]
        out[k] = t
        yo = f(t)
        ym = f(0.5 * (t + t_prev))
        d = yp - yo
        e = ym.real * d.real + ym.imag * d.imag
        integ += k2 * e
        v = k1 * e + integ
        t_prev, yp = t, yo
        t = t + sps * (1.0 + v)
    return out
