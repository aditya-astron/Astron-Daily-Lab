# Astron Built this AP
# Project 111 | Laser communication | Truncated Gaussian transmit beam under pointing jitter
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
Far field of a Gaussian beam truncated by a circular aperture of radius a
with a central obscuration of radius gamma*a (Klein & Degnan 1974), with an
optional defocus, and the outage statistics of that pattern under Rician
pointing error.

Normalised variables:
    alpha = a / w        aperture radius over 1/e^2 intensity radius
    psi                  defocus phase at the rim [rad], field phase -psi r^2
    X     = k a sin(th)  off-axis angle, = pi D th / lambda
    G     = (4 pi A / lambda^2) g(alpha, gamma, psi, X)

    g = 2 alpha^2 | int_{gamma^2}^1 exp(-(alpha^2 + i psi) u) J0(X sqrt u) du |^2

Total power is that of the untruncated Gaussian, so spillover past the rim
and power blocked by the secondary both count as loss.

Pointing error: a fixed bias b plus zero-mean isotropic jitter sigma per
axis. The off-axis angle th = |b + n| is Rician, so (th/sigma)^2 is
noncentral chi-square with 2 dof and noncentrality (b/sigma)^2.
"""
import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import erf, j0
from scipy.stats import ncx2

_GL_X, _GL_W = np.polynomial.legendre.leggauss(160)


def _gl(lo, hi):
    """Gauss-Legendre nodes and weights on [lo, hi]."""
    h = 0.5 * (hi - lo)
    return lo + h * (_GL_X + 1.0), h * _GL_W


def gain_onaxis(alpha, gamma=0.0, psi=0.0):
    """Closed-form on-axis efficiency."""
    b = np.asarray(alpha, float) ** 2 + 1j * psi
    I0 = (np.exp(-b * gamma**2) - np.exp(-b)) / b
    return 2.0 * np.asarray(alpha, float) ** 2 * np.abs(I0) ** 2


def gain(alpha, gamma, X, psi=0.0):
    """Pattern efficiency g at normalised angle(s) X (Hankel form).

    With u = r^2 the integrand is 2 r exp(-(alpha^2 + i psi) r^2) J0(X r)
    on [gamma, 1]; smooth, so 160-point Gauss-Legendre is exact to rounding
    for X up to ~60 and |psi| up to ~20.
    """
    X = np.atleast_1d(np.asarray(X, float))
    r, w = _gl(gamma, 1.0)
    f = 2.0 * r * np.exp(-(alpha**2 + 1j * psi) * r**2) * w
    I = j0(np.outer(X, r)) @ f
    return 2.0 * alpha**2 * np.abs(I) ** 2


def gain_projection(alpha, gamma, X, psi=0.0):
    """Independent route: projection-slice theorem.

    Integrate the aperture field over y in closed form (complex erf), then
    take the 1D Fourier transform in x. Substitutions x = 1 - (1-gamma) s^2
    and x = gamma (1 - s^2) remove the square-root edges at the rim and at
    the obscuration so Gauss-Legendre converges spectrally.
    """
    X = np.atleast_1d(np.asarray(X, float))
    c = np.sqrt(alpha**2 + 1j * psi)            # principal root, Re > 0
    sp = np.sqrt(np.pi) / c

    def proj(x):
        out = sp * erf(c * np.sqrt(np.clip(1.0 - x**2, 0, None)))
        inner = x < gamma
        out[inner] -= sp * erf(c * np.sqrt(np.clip(gamma**2 - x[inner]**2, 0, None)))
        return np.exp(-c**2 * x**2) * out

    s, ws = _gl(0.0, 1.0)
    xs, wx = [], []
    x = 1.0 - (1.0 - gamma) * s**2              # [gamma, 1]
    xs.append(x); wx.append(2.0 * (1.0 - gamma) * s * ws)
    if gamma > 0:
        x = gamma * (1.0 - s**2)                # [0, gamma]
        xs.append(x); wx.append(2.0 * gamma * s * ws)
    x = np.concatenate(xs)
    w = np.concatenate(wx) * proj(x)
    U = 2.0 * (np.cos(np.outer(X, x)) @ w)      # field even in x
    return 2.0 * alpha**2 * np.abs(U) ** 2 / np.pi**2


def klein_degnan_opt(gamma=0.0):
    """alpha maximising on-axis gain (no pointing error, no defocus)."""
    r = minimize_scalar(lambda a: -gain_onaxis(a, gamma), bounds=(0.3, 3.0),
                        method="bounded", options={"xatol": 1e-12})
    return r.x, -r.fun


def curvature(alpha, gamma=0.0, psi=0.0):
    """c in g(X) = g(0) (1 - c X^2 + O(X^4)).

    From J0(z) = 1 - z^2/4, I(X) = I0 - X^2 I2 / 4 with I0, I2 the moments
    of 2 r exp(-beta r^2) and 2 r^3 exp(-beta r^2) over [gamma, 1], so
    c = Re(I2 / I0) / 2. Small-jitter outage loss is c Xp^2 nepers.
    """
    b = alpha**2 + 1j * psi
    e0, e1 = np.exp(-b * gamma**2), np.exp(-b)
    I0 = (e0 - e1) / b
    I2 = (gamma**2 / b + 1 / b**2) * e0 - (1 / b + 1 / b**2) * e1
    return float(np.real(I2 / I0) / 2.0)


# ---------------------------------------------------------------- pointing

def theta_quantile(sigma, bias, p):
    """Angle exceeded with probability p by a Rician pointing error."""
    if sigma == 0:
        return bias
    return sigma * np.sqrt(ncx2.isf(p, 2, (bias / sigma) ** 2))


def rician_cdf(t, sigma, bias):
    return ncx2.cdf((np.asarray(t) / sigma) ** 2, 2, (bias / sigma) ** 2)


def _crossing(f, t, lo, hi):
    """Root of f - t in a grid cell. Next to a deep null the vector and
    scalar pattern evaluations can disagree in the last bits, so fall back
    to the cell midpoint if the sign change is not reproduced (the Rician
    mass of such a cell is far below any outage level of interest)."""
    flo, fhi = f(lo) - t, f(hi) - t
    if flo * fhi > 0:
        return 0.5 * (lo + hi)
    return brentq(lambda x: f(x) - t, lo, hi, xtol=1e-14)


def outage_gain(alpha, gamma, Xsig, Xbias, p, psi=0.0, n=2500):
    """Efficiency g_p with P(g(theta) < g_p) = p, exactly.

    Sidelobes and obscured patterns are not monotone in angle, so the
    region where g < t can be several disjoint intervals. They are found
    on a grid out to the 1e-15 pointing tail, the crossings refined by
    Brent on the pattern itself, and the Rician mass summed. The tail past
    the grid holds < 1e-15 and is counted as outage.
    """
    Xmax = theta_quantile(Xsig, Xbias, 1e-15)
    Xg = np.linspace(0.0, Xmax, n)
    gg = gain(alpha, gamma, Xg, psi)
    F = rician_cdf(Xg, Xsig, Xbias)
    f = lambda x: gain(alpha, gamma, x, psi)[0]

    def p_below(t):
        below = gg < t
        P = 1.0 - F[-1]
        edges = np.flatnonzero(below[1:] != below[:-1])
        xs = [_crossing(f, t, Xg[i], Xg[i + 1]) for i in edges]
        # walk the intervals: state flips at each crossing
        pts = np.concatenate(([0.0], xs, [Xmax]))
        state = below[0]
        for lo, hi in zip(pts[:-1], pts[1:]):
            if state:
                P += rician_cdf(hi, Xsig, Xbias) - rician_cdf(lo, Xsig, Xbias)
            state = not state
        return P

    g0 = gg.max()
    lt = brentq(lambda lt: p_below(np.exp(lt)) - p,
                np.log(g0) - 60.0, np.log(g0) - 1e-12, xtol=1e-13)
    return float(np.exp(lt))


def outage_gain_mainlobe(alpha, gamma, Xsig, Xbias, p, psi=0.0):
    """Shortcut valid when g falls monotonically to the p-quantile angle and
    never climbs back above it: g_p = g(th_p)."""
    return gain(alpha, gamma, theta_quantile(Xsig, Xbias, p), psi)[0]


def best_alpha_outage(gamma, Xsig, Xbias, p, lo=0.4, hi=12.0):
    """Waist-only design (psi = 0)."""
    Xa = np.linspace(lo, hi, 47)
    v = [outage_gain(a, gamma, Xsig, Xbias, p) for a in Xa]
    i = int(np.argmax(v))
    r = minimize_scalar(lambda a: -outage_gain(a, gamma, Xsig, Xbias, p),
                        bounds=(Xa[max(i - 1, 0)], Xa[min(i + 1, len(Xa) - 1)]),
                        method="bounded", options={"xatol": 1e-8})
    return r.x, -r.fun


def best_defocus_outage(gamma, Xsig, Xbias, p):
    """Joint (alpha, psi) design, multistart Nelder-Mead on -ln g_p."""
    obj = lambda v: -np.log(outage_gain(v[0], gamma, Xsig, Xbias, p, v[1])) \
        if 0.3 < v[0] < 12 and 0 <= v[1] < 20 else 1e3
    best = None
    for a0 in (1.0, 1.5, 2.5):
        for s0 in (0.0, 1.0, 3.0, 6.0):
            r = minimize(obj, [a0, s0], method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-11, "maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
    return best.x[0], best.x[1], float(np.exp(-best.fun))


def mean_gain(alpha, gamma, Xsig, Xbias, psi=0.0):
    """E[g(theta)] over the Rician pointing distribution."""
    tmax = theta_quantile(Xsig, Xbias, 1e-15)
    t, w = _gl(0.0, tmax)
    pdf = ncx2.pdf((t / Xsig) ** 2, 2, (Xbias / Xsig) ** 2) * 2 * t / Xsig**2
    return float(np.sum(w * pdf * gain(alpha, gamma, t, psi)))


def best_alpha_mean(gamma, Xsig, Xbias):
    r = minimize_scalar(lambda a: -mean_gain(a, gamma, Xsig, Xbias),
                        bounds=(0.4, 12.0), method="bounded",
                        options={"xatol": 1e-9})
    return r.x, -r.fun


# ------------------------------------------------- untruncated reference

def ideal_alpha(Xp):
    """Untruncated Gaussian, G = (2/alpha^2) exp(-X^2 / 2 alpha^2).

    The p-quantile angle Xp does not depend on the beam, so maximising
    G(Xp) over alpha gives alpha = Xp / sqrt(2): the 1/e^2 half-width
    (X = 2 alpha) sits at sqrt(2) Xp and the pointing loss is exactly 1/e
    for any pointing distribution. For zero bias, Xp = Xsig sqrt(2 ln 1/p)
    and this is th_d = 2 sigma sqrt(ln 1/p)."""
    return Xp / np.sqrt(2.0)


def ideal_gain(alpha, X):
    """Untruncated Gaussian pattern in the same normalisation."""
    return 2.0 / alpha**2 * np.exp(-0.5 * (np.asarray(X) / alpha) ** 2)


def db(x):
    return 10.0 * np.log10(x)
