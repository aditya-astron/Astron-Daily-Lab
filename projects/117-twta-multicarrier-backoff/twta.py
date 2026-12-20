# Astron Built this AP
# Project 117 | RF link budgets | TWTA backoff for a multicarrier transponder
# Author: Aditya (aditya-astron)
# Date: 2026-12-20 IST
"""
Choosing the input backoff of a TWTA that carries many FDMA carriers.

Amplifier: memoryless bandpass nonlinearity y = G(|x|) e^{j arg x}, with the
Saleh (1981) TWT model

    A(r)   = aa r / (1 + ba r^2)          aa = 2.1587, ba = 1.1517
    Phi(r) = ap r^2 / (1 + bp r^2)        ap = 4.0033, bp = 9.1040
    G(r)   = A(r) exp(j Phi(r))

Many independent carriers sum to a near-Gaussian composite, so x is taken as
circular complex Gaussian with power P. Two exact tools then apply:

Bussgang:  y = K x + d,  E[d x*] = 0,  K = E[G(r) r] / P.
           The useful output is |K|^2 P, the distortion |d|^2 = E|G|^2 - |K|^2 P.

Laguerre:  G(r) e^{j th} = sum_k a_k x L_k^(1)(|x|^2/P).  For jointly
           Gaussian x1, x2 with correlation rho these terms are orthogonal,

               E[psi_k(x1) psi_l(x2)*] = delta_kl (k+1) P rho |rho|^{2k},

           so with a flat input spectrum of width B the k-th term occupies
           the (2k+1)-fold self-convolution of the band (an Irwin-Hall
           density). a_0 = K, and sum |a_k|^2 (k+1) P = E|G|^2 (Parseval).

That gives the distortion density across the band, which decides the C/(N+I)
of individual carriers (centre carriers collect more intermodulation than
edge ones) instead of the single number the Bussgang split gives.

Frequencies are normalised to the occupied bandwidth B = 1, powers to the
Saleh input/output scale, so PSD values below are "power per B".
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from fractions import Fraction
from math import comb, factorial
from typing import Callable

import numpy as np
from scipy import integrate, optimize, special

SALEH = dict(aa=2.1587, ba=1.1517, ap=4.0033, bp=9.1040)
R_SAT = 1.0 / np.sqrt(SALEH["ba"])                  # input amplitude at saturation
A_SAT = SALEH["aa"] / (2.0 * np.sqrt(SALEH["ba"]))  # saturated output amplitude
P_IN_SAT = R_SAT**2                                 # single-carrier input saturation power
P_OUT_SAT = A_SAT**2


# --------------------------------------------------------------------------
# amplifier models (complex gain G(r), r = |x|)
# --------------------------------------------------------------------------
def saleh(r):
    r = np.asarray(r, dtype=float)
    a = SALEH["aa"] * r / (1.0 + SALEH["ba"] * r**2)
    ph = SALEH["ap"] * r**2 / (1.0 + SALEH["bp"] * r**2)
    return a * np.exp(1j * ph)


def saleh_amam(r):
    """Saleh AM/AM with the AM/PM removed (what a phase-only linearizer leaves)."""
    r = np.asarray(r, dtype=float)
    return (SALEH["aa"] * r / (1.0 + SALEH["ba"] * r**2)).astype(complex)


def limiter(r):
    """Ideal predistorter + TWTA: linear at the Saleh small-signal gain up to A_SAT."""
    r = np.asarray(r, dtype=float)
    return np.minimum(SALEH["aa"] * r, A_SAT).astype(complex)


R_LIM = A_SAT / SALEH["aa"]   # limiter knee
MODELS: dict[str, Callable] = {"saleh": saleh, "amam": saleh_amam, "limiter": limiter}
KNEES = {"saleh": None, "amam": None, "limiter": R_LIM}


def ibo_to_power(ibo_db):
    """Input backoff (dB below single-carrier saturation) -> mean input power."""
    return P_IN_SAT * 10.0 ** (-np.asarray(ibo_db) / 10.0)


# --------------------------------------------------------------------------
# Gaussian-input expectations. With s = |x|^2 / P ~ Exp(1).
# --------------------------------------------------------------------------
def _expect(f, P, knee=None, smax=120.0):
    """E[f(s)], s ~ Exp(1); f may be complex. Splits at a kink if one exists.
    The tail beyond smax is dropped: callers pass smax well past where
    e^-s times their polynomial growth is below 1e-30 (an infinite range
    lets quad probe s ~ 1e300, where L_k overflows)."""
    pts = [knee**2 / P] if knee is not None and knee**2 / P < smax else []
    out = 0.0 + 0.0j
    edges = [0.0] + pts + list(np.arange(20.0, smax, 20.0)) + [smax]
    edges = sorted(set(edges))
    for lo, hi in zip(edges[:-1], edges[1:]):
        for part in (np.real, np.imag):
            with warnings.catch_warnings():
                # high-k Laguerre integrands sit at the roundoff floor; the
                # Parseval residual in laguerre() is the accuracy check
                warnings.simplefilter("ignore", integrate.IntegrationWarning)
                val, _ = integrate.quad(lambda s: part(f(s)) * np.exp(-s), lo, hi,
                                        epsabs=1e-14, epsrel=1e-12, limit=400)
            out += val if part is np.real else 1j * val
    return out


def bussgang(model: str, P: float):
    """Bussgang gain K, total output power E|y|^2, distortion power."""
    G, knee = MODELS[model], KNEES[model]
    K = _expect(lambda s: G(np.sqrt(P * s)) * np.sqrt(P * s), P, knee) / P
    Py = _expect(lambda s: abs(G(np.sqrt(P * s))) ** 2, P, knee).real
    return K, Py, Py - abs(K) ** 2 * P


def limiter_closed_form(P):
    """Soft limiter with Gaussian input: rho = r_lim^2 / P.
    E|y|^2 = g^2 P (1 - e^-rho),  K = g [1 - e^-rho + sqrt(pi rho)/2 erfc(sqrt rho)]."""
    g, rho = SALEH["aa"], R_LIM**2 / P
    K = g * (1.0 - np.exp(-rho) + 0.5 * np.sqrt(np.pi * rho) * special.erfc(np.sqrt(rho)))
    return K, g**2 * P * (1.0 - np.exp(-rho))


def amam_power_closed_form(P):
    """E|A(r)|^2 for Saleh AM/AM, lam = 1/(ba P):
    (aa^2 / (ba^2 P)) [(1 + lam) e^lam E1(lam) - 1]."""
    aa, ba = SALEH["aa"], SALEH["ba"]
    lam = 1.0 / (ba * P)
    return aa**2 / (ba**2 * P) * ((1.0 + lam) * special.exp1(lam) * np.exp(lam) - 1.0)


# --------------------------------------------------------------------------
# Laguerre expansion and the distortion spectrum
# --------------------------------------------------------------------------
@dataclass
class Expansion:
    a: np.ndarray        # a_k
    P: float
    Py: float            # E|y|^2
    resid: float         # E|y|^2 - sum |a_k|^2 (k+1) P  (power in dropped terms)

    @property
    def term_power(self):
        k = np.arange(len(self.a))
        return np.abs(self.a) ** 2 * (k + 1) * self.P


_GL_N = 300                                  # scipy roots overflow past ~350
_LAG_X, _LAG_W = special.roots_laguerre(_GL_N)          # weight e^-s on [0, inf)
_LEG_X, _LEG_W = special.roots_legendre(_GL_N)


def _nodes(P: float, knee):
    """Quadrature for E[f(s)], s ~ Exp(1). Gauss-Laguerre alone is enough for
    the analytic Saleh curves; the limiter's kink at s = rho gets Gauss-Legendre
    on [0, rho] and shifted Gauss-Laguerre on [rho, inf)."""
    if knee is None:
        return _LAG_X, _LAG_W
    rho = knee**2 / P
    s1 = 0.5 * rho * (_LEG_X + 1.0)
    w1 = 0.5 * rho * _LEG_W * np.exp(-s1)
    return np.concatenate([s1, rho + _LAG_X]), np.concatenate([w1, np.exp(-rho) * _LAG_W])


def genlaguerre1_table(kmax: int, s: np.ndarray) -> np.ndarray:
    """L_k^(1)(s) for k = 0..kmax by the three-term recurrence."""
    L = np.empty((kmax + 1, s.size))
    L[0] = 1.0
    if kmax:
        L[1] = 2.0 - s
    for k in range(1, kmax):
        L[k + 1] = ((2 * k + 2 - s) * L[k] - (k + 1) * L[k - 1]) / (k + 1)
    return L


def laguerre(model: str, P: float, kmax: int = 160, tol: float = 1e-9) -> Expansion:
    """Coefficients a_k = E[G(r) r L_k^(1)(s)] / (P (k+1)), truncated once the
    retained terms carry all but tol of E|y|^2."""
    G, knee = MODELS[model], KNEES[model]
    _, Py, _ = bussgang(model, P)
    s, w = _nodes(P, knee)
    r = np.sqrt(P * s)
    f = G(r) * r * w
    with np.errstate(over="ignore", invalid="ignore"):
        L = genlaguerre1_table(kmax, s)
        L[:, w == 0.0] = 0.0                    # far-tail nodes carry no weight
    k = np.arange(kmax + 1)
    a = (L @ f) / (P * (k + 1))
    cum = np.cumsum(np.abs(a) ** 2 * (k + 1) * P)
    hit = np.nonzero(Py - cum < tol * Py)[0]
    n = int(hit[0]) + 1 if hit.size and hit[0] >= 3 else kmax + 1
    return Expansion(a[:n], P, Py, Py - cum[n - 1])


def laguerre_coeff_quad(model: str, P: float, k: int) -> complex:
    """Single coefficient by adaptive quadrature: independent check of laguerre()."""
    G, knee = MODELS[model], KNEES[model]
    f = lambda s: G(np.sqrt(P * s)) * np.sqrt(P * s) * special.eval_genlaguerre(k, 1, s)
    return _expect(f, P, knee, smax=4.0 * k + 120.0) / (P * (k + 1))


_IH_CACHE: dict = {}


def irwin_hall_centered(n: int, nu: float) -> float:
    """Density of the sum of n iid U(-1/2, 1/2) at nu. Exact rational arithmetic,
    because the alternating sum loses every digit in floating point for n > 30."""
    key = (n, nu)
    if key in _IH_CACHE:
        return _IH_CACHE[key]
    x = Fraction(nu).limit_denominator(10**6) + Fraction(n, 2)
    if x <= 0 or x >= n:
        return 0.0
    tot = Fraction(0)
    for j in range(int(x) + 1):
        tot += (-1) ** j * comb(n, j) * (x - j) ** (n - 1)
    val = float(tot / factorial(n - 1))
    _IH_CACHE[key] = val
    return val


def distortion_psd(ex: Expansion, nu: float) -> float:
    """Distortion PSD at normalised frequency nu (band is |nu| < 1/2).
    Power in dropped terms is spread as if it were the last retained order."""
    tp = ex.term_power
    s = sum(tp[k] * irwin_hall_centered(2 * k + 1, nu) for k in range(1, len(tp)))
    if ex.resid > 0:
        s += ex.resid * irwin_hall_centered(2 * len(tp) + 1, nu)
    return s


def distortion_psd_shaped(ex: Expansion, S, h: float):
    """Distortion PSD for an arbitrary input PSD shape S (density on a grid of
    spacing h centred on nu = 0, integrating to 1). Term k is the (k+1)-fold
    convolution of S with k copies of S mirrored; summed in the Fourier domain
    as tp_k |Phi|^{2k} Phi. Returns the grid nu and the density."""
    S = np.asarray(S, float)
    width = (2 * len(ex.a) + 5) + S.size * h
    M = 1 << int(np.ceil(np.log2(width / h)))
    m = np.zeros(M)
    c = S.size // 2
    m[np.arange(-c, S.size - c) % M] = S * h          # masses, nu = 0 at index 0
    Phi = np.fft.fft(m)
    A2 = np.abs(Phi) ** 2
    tp = ex.term_power
    acc = np.zeros(M, complex)
    pw = np.ones(M)
    for kk in range(1, len(tp)):
        pw = pw * A2
        acc += tp[kk] * pw
    acc += ex.resid * pw * A2
    d = np.real(np.fft.ifft(acc * Phi)) / h
    nu = np.fft.fftfreq(M, 1.0 / (M * h))
    return np.fft.fftshift(nu), np.fft.fftshift(d)


# --------------------------------------------------------------------------
# link: thermal downlink noise plus intermodulation, per carrier
# --------------------------------------------------------------------------
def cnir_db(model: str, ibo_db: float, cn_sat_db: float, nu: float = 0.0,
            ex: Expansion | None = None):
    """C/(N+I) of the carrier at nu. cn_sat_db: downlink C/N with the amplifier
    at single-carrier saturation, noise in the occupied band B."""
    P = float(ibo_to_power(ibo_db))
    ex = ex or laguerre(model, P)
    C = abs(ex.a[0]) ** 2 * P
    N = P_OUT_SAT / 10 ** (cn_sat_db / 10)
    I = distortion_psd(ex, nu)
    return 10 * np.log10(C / (N + I)), 10 * np.log10(C / I), 10 * np.log10(C / N)


def optimum_backoff(model: str, cn_sat_db: float, nu: float = 0.0, bracket=(-2.0, 20.0)):
    f = lambda ibo: -cnir_db(model, ibo, cn_sat_db, nu)[0]
    grid = np.linspace(*bracket, 45)
    vals = [f(g) for g in grid]
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-3})
    P = float(ibo_to_power(res.x))
    _, Py, _ = bussgang(model, P)
    obo = 10 * np.log10(P_OUT_SAT / Py)
    return res.x, obo, -res.fun


# --------------------------------------------------------------------------
# simulations
# --------------------------------------------------------------------------
def npr_simulation(model: str, ibo_db: float, nblocks=300, nfft=8192, os=16,
                   notch=0.02, seed=1):
    """Noise-power-ratio test: band-limited Gaussian noise with a centre notch.
    Blocks are periodic, so the nonlinearity's output is periodic too and the
    FFT has no leakage: no window needed."""
    rng = np.random.default_rng(seed)
    G = MODELS[model]
    P = float(ibo_to_power(ibo_db))
    f = np.fft.fftfreq(nfft) * os                      # in units of B
    band = np.abs(f) < 0.5
    hole = np.abs(f) < notch / 2
    load = band & ~hole
    Sy = np.zeros(nfft)
    for _ in range(nblocks):
        X = np.zeros(nfft, complex)
        X[load] = rng.normal(size=load.sum()) + 1j * rng.normal(size=load.sum())
        x = np.fft.ifft(X)
        x *= np.sqrt(P / np.mean(abs(x) ** 2))
        y = G(abs(x)) * np.exp(1j * np.angle(x))
        Sy += abs(np.fft.fft(y)) ** 2
    inner = np.abs(f) < 0.35 * notch                   # well inside the notch
    near = (np.abs(f) > notch) & (np.abs(f) < 4 * notch)
    return 10 * np.log10(Sy[near].mean() / Sy[inner].mean())


def npr_predicted(model: str, ibo_db: float, notch: float | None = 0.02, os=16, nfft=8192):
    """NPR the test set should read. notch=None gives the ideal (infinitely
    narrow notch) value, distortion at band centre over the linear density.
    Otherwise the loading spectrum is the simulation's own bin pattern with the
    notch cut out, renormalised to the same total power, and the two
    measurement regions are averaged exactly as in npr_simulation."""
    P = float(ibo_to_power(ibo_db))
    ex = laguerre(model, P)
    lin = abs(ex.a[0]) ** 2 * P
    if notch is None:
        Sd = distortion_psd(ex, 0.0)
        return 10 * np.log10((lin + Sd) / Sd)
    h = os / nfft
    half = int(np.ceil(0.5 / h))
    nu = np.arange(-half, half + 1) * h
    S = ((np.abs(nu) < 0.5) & ~(np.abs(nu) < notch / 2)).astype(float)
    S /= S.sum() * h
    g, d = distortion_psd_shaped(ex, S, h)
    Sg = np.interp(g, nu, S, left=0.0, right=0.0)
    inner = np.abs(g) < 0.35 * notch
    near = (np.abs(g) > notch) & (np.abs(g) < 4 * notch)
    return 10 * np.log10((lin * Sg[near] + d[near]).mean() / d[inner].mean())


def carrier_off_ci(model: str, ibo_db: float, ncar: int, nblocks=400, os=8,
                   seed=2):
    """C/I of the centre slot for ncar equal QPSK carriers (one symbol per
    carrier per block, OFDM-style), measured with the centre carrier switched
    off. ncar odd so the centre slot exists."""
    rng = np.random.default_rng(seed)
    G = MODELS[model]
    P = float(ibo_to_power(ibo_db))
    nfft = ncar * os
    idx = np.arange(ncar) - ncar // 2                  # carrier bins, centre at 0
    on = idx[idx != 0]
    Pon, Poff = 0.0, 0.0
    near = on[np.abs(on) <= max(2, ncar // 16)]
    for _ in range(nblocks):
        X = np.zeros(nfft, complex)
        X[on % nfft] = np.exp(1j * (np.pi / 4 + np.pi / 2 * rng.integers(0, 4, on.size)))
        x = np.fft.ifft(X)
        # input power is set for the full ncar-carrier load
        x *= np.sqrt(P * (ncar - 1) / ncar / np.mean(abs(x) ** 2))
        Y = np.fft.fft(G(abs(x)) * np.exp(1j * np.angle(x)))
        Poff += abs(Y[0]) ** 2
        Pon += np.mean(abs(Y[near % nfft]) ** 2)
    return 10 * np.log10((Pon - Poff) / Poff)


def gaussian_ci(model: str, ibo_db: float, nu=0.0):
    return cnir_db(model, ibo_db, 300.0, nu)[1]


# --------------------------------------------------------------------------
def report():
    print("Saleh TWT: input sat amplitude %.4f, output sat amplitude %.4f, "
          "AM/PM at saturation %.2f deg" % (R_SAT, A_SAT, np.degrees(np.angle(saleh(R_SAT)))))
    print()
    print("Gaussian-input transfer (IBO from single-carrier saturation)")
    print("  IBO dB   model     OBO dB   |K|^2 gain dB   arg K deg   C/I Bussgang   C/I centre   C/I edge   terms")
    for ibo in (0.0, 3.0, 6.0, 10.0):
        P = float(ibo_to_power(ibo))
        for m in ("saleh", "amam", "limiter"):
            K, Py, D = bussgang(m, P)
            ex = laguerre(m, P)
            C = abs(K) ** 2 * P
            ci_c = 10 * np.log10(C / distortion_psd(ex, 0.0))
            ci_e = 10 * np.log10(C / distortion_psd(ex, 0.5))
            print("  %5.1f   %-8s  %6.2f   %13.2f   %9.2f   %12.2f   %10.2f   %8.2f   %5d" % (
                ibo, m, 10 * np.log10(P_OUT_SAT / Py), 10 * np.log10(abs(K) ** 2),
                np.degrees(np.angle(K)), 10 * np.log10(C / D), ci_c, ci_e, len(ex.a)))
    print()
    print("Noise power ratio, Saleh: ideal (zero-width notch), predicted for the 2 % notch,")
    print("and measured on 2000 periodic blocks of 8192 samples")
    for ibo in (2.0, 6.0, 10.0):
        print("  IBO %4.1f dB   ideal %6.2f dB   2%% notch %6.2f dB   simulated %6.2f dB" % (
            ibo, npr_predicted("saleh", ibo, None), npr_predicted("saleh", ibo),
            npr_simulation("saleh", ibo, nblocks=2000)))
    print()
    print("Centre-carrier C/I, QPSK carriers vs Gaussian model (Saleh)")
    print("  IBO dB   Gaussian   N=5     N=9     N=33    N=129")
    for ibo in (3.0, 8.0):
        row = [carrier_off_ci("saleh", ibo, n) for n in (5, 9, 33, 129)]
        print("  %5.1f   %8.2f  " % (ibo, gaussian_ci("saleh", ibo)) +
              "  ".join("%6.2f" % v for v in row))
    print()
    print("Optimum input backoff for the centre carrier, C/(N+I) in dB")
    print("  C/N_sat   model     IBO opt   OBO opt   C/(N+I)   edge C/(N+I) at same IBO")
    for cn in (12.0, 18.0, 24.0):
        for m in ("saleh", "amam", "limiter"):
            ibo, obo, best = optimum_backoff(m, cn)
            edge = cnir_db(m, ibo, cn, 0.5)[0]
            print("  %6.1f   %-8s  %7.2f   %7.2f   %7.2f   %7.2f" % (cn, m, ibo, obo, best, edge))
    print()
    # what the single-number Bussgang C/I would have chosen
    print("Backoff picked with the band-average Bussgang C/I instead (Saleh)")
    for cn in (12.0, 18.0, 24.0):
        def f(ibo):
            P = float(ibo_to_power(ibo))
            K, Py, D = bussgang("saleh", P)
            C = abs(K) ** 2 * P
            return -10 * np.log10(C / (P_OUT_SAT / 10 ** (cn / 10) + D))
        r = optimize.minimize_scalar(f, bounds=(-2, 20), method="bounded", options={"xatol": 1e-3})
        true = cnir_db("saleh", r.x, cn, 0.0)[0]
        best = optimum_backoff("saleh", cn)[2]
        print("  C/N_sat %4.1f: IBO %5.2f dB, predicts %6.2f dB, actual centre %6.2f dB "
              "(optimum %6.2f)" % (cn, r.x, -r.fun, true, best))


if __name__ == "__main__":
    report()
