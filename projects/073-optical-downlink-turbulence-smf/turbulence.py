# Astron Built this AP
# Project 073 | Laser/optical communication | LEO optical downlink through turbulence: aperture averaging vs single-mode fiber coupling
# Author: Aditya (aditya-astron)
# Date: 2026-12-01 IST
"""
Path-integrated turbulence quantities for a space-to-ground optical link.

Cn2 profile: Hufnagel-Valley,

    Cn2(h) = 0.00594 (v/27)^2 (1e-5 h)^10 exp(-h/1000)
           + 2.7e-16 exp(-h/1500) + A exp(-h/100)        [m^-2/3]

with h above the receiver. HV5/7 is v = 21 m/s, A = 1.7e-14, named for the
r0 = 5 cm and theta0 = 7 urad it gives at 0.5 um, zenith.

Downlink geometry: the wave is effectively plane by the time it reaches the
atmosphere, and a layer at height h sits z = h sec(zeta) from the aperture.

    r0     = [0.423 k^2 sec(zeta) int Cn2 dh]^(-3/5)
    theta0 = [2.914 k^2 sec(zeta)^(8/3) int Cn2 h^(5/3) dh]^(-3/5)

Weak-fluctuation (Rytov) scintillation of a plane wave, Kolmogorov spectrum
Phi_n = 0.033 Cn2 kappa^(-11/3):

    sigma_I^2(D) = 8 pi^2 k^2 sec(zeta) int dh Cn2(h)
                   int kappa Phi_n/Cn2 [1 - cos(kappa^2 z/k)] [2 J1(kD/2)/(kD/2)]^2 dkappa

The inner integral depends on the layer only through q = k D^2 / (4 z), so it
is written as 0.8644 (z/k)^(5/6) * A(q), where A is the aperture-averaging
factor of one layer. D = 0 gives the textbook

    sigma_R^2 = 2.25 k^(7/6) sec(zeta)^(11/6) int Cn2 h^(5/6) dh

and the constants 2.25 and 0.8644 are both derived here from Gamma functions.
"""
import numpy as np
from scipy import special

# ---------------------------------------------------------------- profile

def hv_cn2(h, v=21.0, A=1.7e-14):
    h = np.asarray(h, dtype=float)
    return (0.00594 * (v / 27.0) ** 2 * (1e-5 * h) ** 10 * np.exp(-h / 1000.0)
            + 2.7e-16 * np.exp(-h / 1500.0) + A * np.exp(-h / 100.0))


def _height_grid(h_top=30e3, n=4000):
    # Log-spaced from 0.1 m so the A exp(-h/100) surface layer is resolved;
    # [0, 0.1 m] is added as its own trapezoid (Cn2 is flat there).
    h = np.concatenate(([0.0], np.geomspace(0.1, h_top, n)))
    return h


def moment(power, cn2=hv_cn2, h_top=30e3):
    """int_0^h_top Cn2(h) h^power dh."""
    h = _height_grid(h_top)
    return np.trapezoid(cn2(h) * h ** power, h)


def fried_r0(lam, zenith, cn2=hv_cn2):
    k = 2 * np.pi / lam
    return (0.423 * k ** 2 / np.cos(zenith) * moment(0.0, cn2)) ** (-0.6)


def isoplanatic_angle(lam, zenith, cn2=hv_cn2):
    k = 2 * np.pi / lam
    return (2.914 * k ** 2 * np.cos(zenith) ** (-8 / 3)
            * moment(5 / 3, cn2)) ** (-0.6)


# ------------------------------------------------- Rytov constants, exact

def one_minus_cos_mellin(nu):
    """int_0^inf u^(-1-nu) (1 - cos u) du = -Gamma(-nu) cos(pi nu / 2), 0<nu<2."""
    return -special.gamma(-nu) * np.cos(np.pi * nu / 2)


# Point-receiver layer integral: int k^-8/3 (1-cos(k^2 z/k0)) dk = C_PT (z/k0)^(5/6)
C_PT = 0.5 * one_minus_cos_mellin(5 / 6)
# 8 pi^2 * 0.033 * C_PT: the "2.25" in sigma_R^2
RYTOV_PLANE = 8 * np.pi ** 2 * 0.033 * C_PT


def rytov_plane(lam, zenith, cn2=hv_cn2):
    k = 2 * np.pi / lam
    return (RYTOV_PLANE * k ** (7 / 6) * np.cos(zenith) ** (-11 / 6)
            * moment(5 / 6, cn2))


# ------------------------------------------------- aperture averaging

def _airy2(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    m = x > 1e-8
    out[m] = (2 * special.j1(x[m]) / x[m]) ** 2
    return out


# Shared quadrature grid in x = kappa D/2: Gauss-Legendre on log-spaced
# panels from 1e-6 to 1e4. The integrand falls as x^(-17/3) past the filter
# cutoff and as x^(4/3)/q^2 at small x, so both ends are negligible.
# 120 panels per decade keep A(q) to ~1e-6 for q >= 0.01; below that the
# x^2/q phase outruns the panels and accuracy drifts to ~1e-5, on layers
# where A > 0.98 anyway.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
_EDGES = np.geomspace(1e-6, 1e4, 1201)
_a, _b = _EDGES[:-1, None], _EDGES[1:, None]
_X = (0.5 * (_b - _a) * _GL_X + 0.5 * (_b + _a)).ravel()
_W = (0.5 * (_b - _a) * _GL_W).ravel()
_AIRY = _airy2(_X)


def aperture_factor(q):
    """A(q) = sigma_I^2(D)/sigma_I^2(0) for a single thin layer, q = kD^2/(4z).

    A(q) = q^(5/6) F(q) / C_PT,  F(q) = int x^(-8/3) (1 - cos(x^2/q)) Airy(x) dx.
    """
    q = np.atleast_1d(np.asarray(q, dtype=float))
    out = np.empty_like(q)
    for i, qi in enumerate(q):
        if qi <= 0:
            out[i] = 1.0
            continue
        arg = _X ** 2 / qi
        # 1 - cos(a) = 2 sin^2(a/2): no cancellation for small a
        omc = 2 * np.sin(0.5 * arg) ** 2
        F = np.sum(_W * _X ** (-8 / 3) * omc * _AIRY)
        out[i] = qi ** (5 / 6) * F / C_PT
    return out if out.size > 1 else out[0]


def weber_schafheitlin_j1sq(lam_exp):
    """int_0^inf t^(-lam) J1(t)^2 dt, 0 < lam < 3."""
    lm = lam_exp
    return (special.gamma(lm) * special.gamma(1 + (1 - lm) / 2)
            / (2 ** lm * special.gamma((1 + lm) / 2) ** 2
               * special.gamma(1 + (1 + lm) / 2)))


# Large-aperture limit A -> C_INF q^(-7/6): with 1-cos ~ x^4/(2 q^2),
# F -> (2/q^2) int x^(-2/3) J1^2 dx, so C_INF = 2 WS(2/3) / C_PT.
C_INF = 2 * weber_schafheitlin_j1sq(2 / 3) / C_PT


def aperture_factor_andrews(q):
    """Common weak-fluctuation fit for a plane wave: [1 + 1.062 q]^(-7/6)."""
    return (1 + 1.062 * np.asarray(q)) ** (-7 / 6)


def scintillation_index(lam, zenith, D, cn2=hv_cn2, h_top=30e3, n=600):
    """Aperture-averaged weak-fluctuation sigma_I^2 for the downlink."""
    k = 2 * np.pi / lam
    sec = 1 / np.cos(zenith)
    h = _height_grid(h_top, n)
    z = np.maximum(h, 1e-9) * sec
    if D > 0:
        Aq = aperture_factor(k * D ** 2 / (4 * z))
    else:
        Aq = np.ones_like(z)
    integrand = cn2(h) * h ** (5 / 6) * Aq
    return RYTOV_PLANE * k ** (7 / 6) * sec ** (11 / 6) * np.trapezoid(integrand, h)


# ------------------------------------------------- fades

def lognormal_fade_db(sigma_I2, p):
    """Fade depth (dB below the mean) exceeded with probability p.

    Weak turbulence: I/<I> lognormal, mean 1, var(ln I) = ln(1 + sigma_I^2).
    P(I < I_th) = p  ->  ln I_th = -s^2/2 + s Phi^-1(p).
    """
    s2 = np.log1p(sigma_I2)
    s = np.sqrt(s2)
    ln_ith = -0.5 * s2 + s * special.ndtri(p)
    return -10 * np.log10(np.e) * ln_ith
