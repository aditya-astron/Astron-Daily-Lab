# Astron Built this AP
# Project 106 | Spacecraft power systems | Li-ion cell impedance spectroscopy: CNLS fit, Kramers-Kronig check and pulse resistance
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
"""
Equivalent-circuit tools for electrochemical impedance spectra (EIS) of a
Li-ion cell, aimed at battery health monitoring on a spacecraft bus.

Cell model (modified Randles, all impedances in ohm, s = j*omega):

    Z(s) = s L + R0 + 1 / ( Q s^n + 1 / (Rct + Zw(s)) )

    Zw(s) = Rd coth(sqrt(s tau)) / sqrt(s tau)      reflective finite Warburg

L is lead/jelly-roll inductance, R0 the ohmic resistance, Q/n a constant
phase element (CPE) for the double layer, Rct charge transfer and Zw solid
state diffusion into particles of finite size. Reflective because lithium
cannot leave the particle: as s -> 0, Zw -> Rd/3 + Rd/(s tau), a resistance in
series with the intercalation capacitance C_int = tau/Rd.

Also here:
  - Talbot inversion of Z(s)/s for the voltage response to a current step,
    which is what a pulse-resistance test on the bus actually measures.
  - Lin-KK (Schoenleber 2014) linear Kramers-Kronig test with the mu
    criterion, to reject spectra corrupted by drift during long sweeps.
  - CNLS fitting with modulus weighting and the Jacobian covariance.
"""

import numpy as np
from scipy.optimize import least_squares

PARAM_NAMES = ("L", "R0", "Rct", "Q", "n", "Rd", "tau")


# --------------------------------------------------------------------------
# Impedance elements
# --------------------------------------------------------------------------

def coth_over(x):
    """coth(x)/x for complex x, stable near 0 and for large |x|."""
    x = np.asarray(x, dtype=complex)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-3
    xs = x[small]
    # coth x / x = 1/x^2 + 1/3 - x^2/45 + ...
    out[small] = 1 / xs**2 + 1 / 3 - xs**2 / 45
    xl = x[~small]
    # coth x = (1 + e^-2x)/(1 - e^-2x); Re(sqrt) >= 0 keeps e^-2x bounded
    e = np.exp(-2 * xl)
    out[~small] = (1 + e) / (1 - e) / xl
    return out


def z_warburg_reflective(s, Rd, tau):
    s = np.asarray(s, dtype=complex)
    return Rd * coth_over(np.sqrt(s * tau))


def z_cell(s, p):
    """Modified Randles impedance. p = (L, R0, Rct, Q, n, Rd, tau)."""
    L, R0, Rct, Q, n, Rd, tau = p
    s = np.asarray(s, dtype=complex)
    zf = Rct + z_warburg_reflective(s, Rd, tau)        # faradaic branch
    return s * L + R0 + 1 / (Q * s**n + 1 / zf)


def z_nrc(s, R0, rc_pairs, L=0.0):
    """Series R0, inductance L and ideal R||C pairs (the usual ECM for BMS)."""
    s = np.asarray(s, dtype=complex)
    z = R0 + s * L
    for R, C in rc_pairs:
        z = z + R / (1 + s * R * C)
    return z


# --------------------------------------------------------------------------
# Time domain: fixed Talbot inversion
# --------------------------------------------------------------------------

def talbot(F, t, M=24):
    """Inverse Laplace transform of F at times t (Abate & Valko 2004).

    F must be analytic off the negative real axis; poles and branch cuts there
    (RC poles, CPE cut, Warburg poles at -k^2 pi^2 / tau) are fine. Accuracy
    is about 10^(-0.6 M) until double-precision cancellation takes over near
    M ~ 24-30.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    k = np.arange(1, M)
    th = k * np.pi / M
    cot = 1 / np.tan(th)
    sig = th + (th * cot - 1) * cot
    out = np.empty_like(t)
    for i, ti in enumerate(t):
        r = 2 * M / (5 * ti)
        sk = r * th * (cot + 1j)
        acc = 0.5 * np.real(F(np.array([r + 0j]))[0]) * np.exp(r * ti)
        acc += np.sum(np.real(np.exp(ti * sk) * F(sk) * (1 + 1j * sig)))
        out[i] = r / M * acc
    return out


def step_response(z_func, t, M=20):
    """Voltage per ampere after a unit current step: L^-1{Z(s)/s}(t).

    The inductive term s*L gives a delta at t=0 only, so it is dropped.
    """
    return talbot(lambda s: z_func(s) / s, t, M)


def warburg_step_exact(t, Rd, tau, kmax=2000):
    """Closed-form step response of the reflective Warburg (series in poles).

    Partial fractions of coth(sqrt(s tau))/(s sqrt(s tau)):
      v/I = Rd [ t/tau + 1/3 - (2/pi^2) sum 1/k^2 exp(-k^2 pi^2 t / tau) ]
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    k = np.arange(1, kmax + 1)[:, None]
    tail = np.sum(np.exp(-(k * np.pi) ** 2 * t / tau) / k**2, axis=0)
    return Rd * (t / tau + 1 / 3 - 2 / np.pi**2 * tail)


# --------------------------------------------------------------------------
# Measurement simulation
# --------------------------------------------------------------------------

def freq_grid(fmax, fmin, per_decade):
    n = int(round(np.log10(fmax / fmin) * per_decade)) + 1
    return np.logspace(np.log10(fmax), np.log10(fmin), n)


def sweep_times(f, cycles=3.0, overhead=1.0):
    """Mid-point time of each frequency in a descending sweep [s].

    Each point integrates `cycles` periods plus a fixed settle overhead, so the
    sweep time is dominated by the lowest few frequencies.
    """
    dur = cycles / f + overhead
    start = np.concatenate(([0.0], np.cumsum(dur)[:-1]))
    return start + dur / 2, np.sum(dur)


def z_cell_drifting(f, p, alpha, idx=(1, 2, 5), **sweep_kw):
    """Spectrum taken while the resistances drift linearly during the sweep.

    Resistances in idx scale by (1 + alpha * t/T_sweep), e.g. a cell still
    cooling after a charge (Rct and diffusion resistance rise ~2-4 %/K).
    """
    tm, T = sweep_times(f, **sweep_kw)
    z = np.empty(len(f), complex)
    for i, (fi, ti) in enumerate(zip(f, tm)):
        q = np.array(p, dtype=float)
        q[list(idx)] *= 1 + alpha * ti / T
        z[i] = z_cell(np.array([2j * np.pi * fi]), q)[0]
    return z


def add_noise(z, rel_sigma, rng):
    """Proportional noise: each of Re, Im gets N(0, rel_sigma * |Z|)."""
    m = np.abs(z)
    return z + rel_sigma * m * (rng.standard_normal(z.shape) + 1j * rng.standard_normal(z.shape))


# --------------------------------------------------------------------------
# CNLS fitting
# --------------------------------------------------------------------------

def _residual(model, f, z, weight):
    def res(q):
        zm = model(2j * np.pi * f, q)
        d = (zm - z) / weight
        return np.concatenate((d.real, d.imag))
    return res


def fit_cnls(f, z, p0, model=z_cell, log_idx=None):
    """Modulus-weighted complex least squares.

    Positive parameters are fitted in log space (log_idx); the returned
    covariance is in natural units and scaled by the residual variance, so it
    is the right answer when the weighting matches the actual noise model.
    """
    p0 = np.asarray(p0, dtype=float)
    if log_idx is None:
        log_idx = np.ones(len(p0), bool)
    log_idx = np.asarray(log_idx, bool)

    def unpack(q):
        p = q.copy()
        p[log_idx] = np.exp(q[log_idx])
        return p

    q0 = p0.copy()
    q0[log_idx] = np.log(p0[log_idx])
    w = np.abs(z)
    r = _residual(lambda s, q: model(s, unpack(q)), f, z, w)
    sol = least_squares(r, q0, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
    p = unpack(sol.x)
    J = sol.jac
    dof = 2 * len(f) - len(p)
    s2 = np.sum(sol.fun**2) / dof
    cov_q = s2 * np.linalg.pinv(J.T @ J)
    dpdq = np.where(log_idx, p, 1.0)               # chain rule for log params
    cov = cov_q * np.outer(dpdq, dpdq)
    return p, cov, np.sqrt(s2), sol


def z_ecm(s, q, n_rc):
    """n-RC ECM with series capacitance for the OCV slope.

    q = (L, R0, Cs, R1, C1, ..., Rn, Cn). Cs = dQ/dOCV is what a BMS model
    carries as the state of charge integrator.
    """
    s = np.asarray(s, dtype=complex)
    pairs = [(q[3 + 2 * i], q[4 + 2 * i]) for i in range(n_rc)]
    return z_nrc(s, q[1], pairs, L=q[0]) + 1 / (s * q[2])


def fisher_cov_log(f, p, rel_sigma, model=z_cell, h=1e-6):
    """Cramer-Rao covariance of log(parameters) for proportional noise.

    Residuals are (Z_model - Z)/|Z| with per-component sigma rel_sigma, so the
    Fisher matrix is J^T J / rel_sigma^2 with J taken w.r.t. log parameters.
    Diagonal square roots are relative 1-sigma uncertainties.
    """
    p = np.asarray(p, dtype=float)
    s = 2j * np.pi * f
    m = np.abs(model(s, p))
    cols = []
    for i in range(len(p)):
        dp = p.copy()
        dp[i] *= np.exp(h)
        dm = p.copy()
        dm[i] *= np.exp(-h)
        dz = (model(s, dp) - model(s, dm)) / (2 * h) / m
        cols.append(np.concatenate((dz.real, dz.imag)))
    J = np.array(cols).T
    return rel_sigma**2 * np.linalg.inv(J.T @ J)


def fisher_sigma(f, p, rel_sigma, model=z_cell):
    return np.sqrt(np.diag(fisher_cov_log(f, p, rel_sigma, model)))


# --------------------------------------------------------------------------
# Lin-KK test
# --------------------------------------------------------------------------

def lin_kk(f, z, M, with_cap=True):
    """Fit M Voigt elements with fixed log-spaced tau, linear in the unknowns.

    Each R||C term is KK-consistent by construction, so a spectrum that this
    basis cannot reproduce to the noise level violates causality, linearity or
    stationarity. Unknowns: R0, L, (1/C series), R_1..R_M.
    Returns (Z_fit, R_k, mu, relative residuals re, im).
    """
    w = 2 * np.pi * f
    tau = np.logspace(np.log10(1 / w.max()), np.log10(1 / w.min()), M)
    cols = [np.ones_like(w, dtype=complex), 1j * w]
    if with_cap:
        cols.append(1 / (1j * w))
    for tk in tau:
        cols.append(1 / (1 + 1j * w * tk))
    A = np.array(cols).T
    m = np.abs(z)
    Aw = A / m[:, None]
    zw = z / m
    Ar = np.vstack((Aw.real, Aw.imag))
    br = np.concatenate((zw.real, zw.imag))
    x, *_ = np.linalg.lstsq(Ar, br, rcond=None)
    zf = A @ x
    Rk = x[-M:]
    pos = Rk[Rk >= 0].sum()
    neg = -Rk[Rk < 0].sum()
    mu = 1 - neg / pos if pos > 0 else -np.inf
    res = (z - zf) / m
    return zf, Rk, mu, res.real, res.imag


def lin_kk_auto(f, z, mu_crit=0.85, M_max=None):
    """Smallest M with mu < mu_crit (Schoenleber's under/over-fit criterion).

    Returns (M, Z_fit, R_k, mu, res_re, res_im).
    """
    if M_max is None:
        M_max = 2 * len(f) // 3
    best = None
    for M in range(3, M_max + 1):
        out = lin_kk(f, z, M)
        best = (M,) + out
        if out[2] < mu_crit:
            break
    return best


def kk_chi2(f, z, rel_sigma, mu_crit=0.85):
    """Lin-KK residual chi-square against the known noise level.

    Returns (M, chi2, dof, p-value). A small p-value means the spectrum is not
    explained by any KK-consistent Voigt network at the measurement noise.
    """
    from scipy.stats import chi2 as chi2_dist
    M, _, _, _, rr, ri = lin_kk_auto(f, z, mu_crit)
    c2 = np.sum(rr**2 + ri**2) / rel_sigma**2
    dof = 2 * len(f) - (M + 3)
    return M, c2, dof, chi2_dist.sf(c2, dof)
