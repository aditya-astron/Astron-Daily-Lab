# Astron Built this AP
# Project 078 | Kalman filtering and sensor fusion | Gyro noise identification by Allan variance
# Author: Aditya (aditya-astron)
# Date: 2026-12-04 IST
"""
Allan variance tools for a rate gyro.

Truth model (one axis, rate output y_k at interval t0, rad/s):
    y_k = w_k + x_k + r_k
    w_k  white rate noise, var N^2 / t0              (angle random walk N)
    x_k  first-order Gauss-Markov bias, sigma s, correlation time Tc,
         x_{k+1} = phi x_k + u_k, phi = exp(-t0/Tc), var u = s^2 (1 - phi^2)
    r_k  rate random walk, r_{k+1} = r_k + v_k, var v = K^2 t0

Everything here is written for the discrete process actually sampled, so the
"exact" curves are exact for the simulator, and the continuous textbook
formulas appear as the t0 -> 0 limit.

Estimator: overlapping Allan variance at tau = m t0 from the integrated angle
theta_j = t0 * sum_{i<j} y_i,
    AVAR(tau) = sum_k (theta_{k+2m} - 2 theta_{k+m} + theta_k)^2 / (2 tau^2 M),
    M = n - 2m + 1 terms.
"""
import numpy as np
from scipy.optimize import least_squares

DEG = np.pi / 180.0
HOUR = 3600.0

# Unit conversions to the datasheet units.
def arw_to_deg_rthr(N):          # rad/s^0.5 -> deg/sqrt(h)
    return N / DEG * np.sqrt(HOUR)


def rate_to_deg_hr(b):           # rad/s -> deg/h
    return b / DEG * HOUR


def rrw_to_deg_hr_rthr(K):       # rad/s^1.5 -> deg/h/sqrt(h)
    return K / DEG * HOUR * np.sqrt(HOUR)


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
def simulate(n, t0, N, s, Tc, K, rng, shape=(), components=False):
    """Rate samples of the truth model; shape prepends independent runs.

    The Gauss-Markov state starts in its stationary distribution so the
    record is stationary apart from the random walk (r_0 = 0). With
    components=True returns (w, x, r) instead of their sum.
    """
    from scipy.signal import lfilter
    size = tuple(shape) + (n,)
    w = rng.standard_normal(size) * (N / np.sqrt(t0))
    phi = np.exp(-t0 / Tc)
    u = rng.standard_normal(size) * (s * np.sqrt(1.0 - phi * phi))
    u[..., 0] = rng.standard_normal(shape) * s
    x = lfilter([1.0], [1.0, -phi], u, axis=-1)
    v = rng.standard_normal(size) * (K * np.sqrt(t0))
    v[..., 0] = 0.0
    r = np.cumsum(v, axis=-1)
    if components:
        return w, x, r
    return w + x + r


# --------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------
def tau_grid(n, per_decade=8, max_frac=0.25):
    """Integer cluster sizes m, log spaced, up to max_frac of the record."""
    mmax = int(n * max_frac)
    m = np.unique(np.round(np.logspace(0, np.log10(mmax),
                                       int(per_decade * np.log10(mmax)) + 1)))
    return m.astype(int)


def avar_overlapping(y, t0, m_list):
    """Overlapping AVAR of rate samples y (last axis) for each m."""
    y = np.asarray(y, dtype=float)
    theta = np.concatenate([np.zeros(y.shape[:-1] + (1,)),
                            np.cumsum(y, axis=-1)], axis=-1) * t0
    out = []
    for m in m_list:
        d = theta[..., 2 * m:] - 2.0 * theta[..., m:-m] + theta[..., :-2 * m]
        tau = m * t0
        out.append(np.mean(d * d, axis=-1) / (2.0 * tau * tau))
    return np.stack(out, axis=-1)


# --------------------------------------------------------------------------
# Exact expected AVAR of the discrete processes
# --------------------------------------------------------------------------
def avar_stationary(R, m):
    """Exact AVAR(m) for a stationary rate process with autocovariance R(k).

    With S1, S2 the sums over two adjacent clusters of m samples,
        AVAR = Var(S2 - S1) / (2 m^2) = (Var S - Cov(S1, S2)) / m^2
        Var S        = sum_{|k|<m} (m - |k|) R(|k|)
        Cov(S1, S2)  = sum_{k=1}^{2m-1} (m - |k - m|) R(k)
    """
    k = np.arange(2 * m)
    Rk = R(k)
    var_s = m * Rk[0] + 2.0 * np.sum((m - k[1:m]) * Rk[1:m])
    cov = np.sum((m - np.abs(k[1:] - m)) * Rk[1:])
    return (var_s - cov) / (m * m)


def avar_white(N, t0, m):
    return N * N / (m * t0)                              # exactly N^2 / tau


def avar_gm(s, Tc, t0, m):
    """Gauss-Markov case of avar_stationary with the geometric sums closed:
        Var S       = s^2 [m + 2 phi (m(1-phi) - (1-phi^m)) / (1-phi)^2]
        Cov(S1, S2) = s^2 phi (1-phi^m)^2 / (1-phi)^2
    (1 - phi computed with expm1 so t0 << Tc keeps its digits). For small m
    the m(1-phi) - (1-phi^m) difference cancels (1e-10 at m = 2), so there
    the direct sum is used instead."""
    m = np.asarray(m, dtype=float)
    phi = np.exp(-t0 / Tc)
    q = -np.expm1(-t0 / Tc)                   # 1 - phi
    qm = -np.expm1(-m * t0 / Tc)              # 1 - phi^m
    var_s = m + 2.0 * phi * (m * q - qm) / (q * q)
    cov = phi * qm * qm / (q * q)
    out = s * s * (var_s - cov) / (m * m)
    small = m < 256
    if np.any(small):
        direct = [avar_stationary(lambda k: s * s * phi ** k, int(mi))
                  for mi in np.atleast_1d(m)[np.atleast_1d(small)]]
        out = np.atleast_1d(out)
        out[np.atleast_1d(small)] = direct
        if m.ndim == 0:
            out = out[0]
    return out


def avar_rrw(K, t0, m):
    """Random walk: the increment entering at offset i carries weight i/m
    (i < m) or (2m - i)/m into the cluster difference, so
        Var(S2-S1)/m^2 = K^2 t0 (2 m^2 + 1) / (3 m)
        AVAR = K^2 tau / 3 + K^2 t0^2 / (6 tau)."""
    m = np.asarray(m, dtype=float)
    return K * K * t0 * (2.0 * m * m + 1.0) / (6.0 * m)


def avar_model(params, t0, m):
    N, s, Tc, K = params
    return avar_white(N, t0, m) + avar_gm(s, Tc, t0, m) + avar_rrw(K, t0, m)


# Continuous-time limits (textbook forms).
def avar_gm_continuous(s, Tc, tau):
    a = np.asarray(tau) / Tc
    return (s * Tc / tau) ** 2 * (2.0 * a - 3.0 + 4.0 * np.exp(-a) - np.exp(-2.0 * a))


def avar_rrw_continuous(K, tau):
    return K * K * np.asarray(tau) / 3.0


# --------------------------------------------------------------------------
# Exact distribution of the estimator (small records)
# --------------------------------------------------------------------------
def rate_covariance(n, t0, N, s, Tc, K):
    i = np.arange(n)
    phi = np.exp(-t0 / Tc)
    C = np.eye(n) * (N * N / t0)
    C += s * s * phi ** np.abs(i[:, None] - i[None, :])
    C += K * K * t0 * np.minimum(i[:, None], i[None, :])   # r_0 = 0
    return C


def estimator_moments(C, t0, m):
    """Mean and variance of the overlapping AVAR as a Gaussian quadratic form.

    AVAR = y' A y with A = D'D / (2 tau^2 M); for y ~ N(0, C)
        E = tr(A C),  Var = 2 tr((A C)^2) = 2 ||D C D'||_F^2 / (2 tau^2 M)^2
    and the equivalent chi-square degrees of freedom edf = 2 E^2 / Var.
    """
    n = C.shape[0]
    M = n - 2 * m + 1
    D = np.zeros((M, n))
    for k in range(M):
        D[k, k:k + m] = -t0
        D[k, k + m:k + 2 * m] = t0
    G = D @ C @ D.T
    c = 2.0 * (m * t0) ** 2 * M
    mean = np.trace(G) / c
    var = 2.0 * np.sum(G * G) / c ** 2
    return mean, var, 2.0 * mean * mean / var


def edf_white_fm(n_phase, m):
    """Overlapping-AVAR edf for white FM noise (Riley, NIST SP 1065, 5.3),
    n_phase = number of angle points = n + 1."""
    Np = float(n_phase)
    return (3.0 * (Np - 1.0) / (2.0 * m) - 2.0 * (Np - 2.0) / Np) \
        * 4.0 * m * m / (4.0 * m * m + 5.0)


def edf_rw_fm(n_phase, m):
    """Overlapping-AVAR edf for random-walk FM noise (Riley, NIST SP 1065)."""
    Np = float(n_phase)
    return (Np - 2.0) / m * ((Np - 1.0) ** 2 - 3.0 * m * (Np - 1.0) + 4.0 * m * m) \
        / (Np - 3.0) ** 2


# --------------------------------------------------------------------------
# Identification
# --------------------------------------------------------------------------
def fit_model(avar_hat, t0, m, n, p0):
    """Fit (N, s, Tc, K) to an AVAR curve on log scale.

    ln AVAR_hat has variance ~ 2/edf; edf is taken as the white-FM value,
    which is within a factor of ~2 of the truth for every term here, good
    enough for weights. Correlation between neighbouring taus is ignored,
    so the spread of the estimates is taken from Monte Carlo, not from
    the Jacobian.
    """
    w = np.sqrt(0.5 * np.maximum(edf_white_fm(n + 1, m), 1.0))
    la = np.log(avar_hat)

    def res(q):
        return w * (la - np.log(avar_model(np.exp(q), t0, m)))

    sol = least_squares(res, np.log(p0), method="lm", xtol=1e-12, ftol=1e-12)
    return np.exp(sol.x)


def slope_lines(avar_hat, t0, m, short_tau_max=1.0, long_decade=1.0):
    """IEEE Std 952 style reading of an ADEV plot.

    N : -1/2 line fitted to the points with tau <= short_tau_max, read at 1 s
    K : +1/2 line fitted to the last decade of tau, read at tau = 3 s
    B : minimum ADEV / 0.664 (flicker floor)
    """
    tau = m * t0
    adev = np.sqrt(avar_hat)
    sel = tau <= short_tau_max
    N = np.exp(np.mean(np.log(adev[sel] * np.sqrt(tau[sel]))))
    sel = tau >= tau[-1] / 10.0 ** long_decade
    K = np.exp(np.mean(np.log(adev[sel] / np.sqrt(tau[sel] / 3.0))))
    B = adev.min() / np.sqrt(2.0 * np.log(2.0) / np.pi)
    return N, K, B, tau[np.argmin(adev)]


# --------------------------------------------------------------------------
# Attitude drift during a star tracker outage
# --------------------------------------------------------------------------
def outage_angle_var(params, t0, Kn):
    """Variance of the integrated angle error after Kn steps with the bias
    estimate frozen at its true value at the start of the outage.

    Rate error e_k = w_k + (x_k - x_0) + (r_k - r_0), k = 1..Kn,
    theta = t0 * sum e_k. Per term:
        white : t0^2 Kn N^2/t0                    -> N^2 T
        RW    : t0^2 K^2 t0 Kn(Kn+1)(2Kn+1)/6     -> K^2 T^3 / 3
        GM    : t0^2 s^2 [sum phi^|i-j| - 2 Kn sum phi^i + Kn^2]
    """
    N, s, Tc, K = params
    phi = np.exp(-t0 / Tc)
    white = t0 * Kn * N * N
    rw = t0 ** 3 * K * K * Kn * (Kn + 1.0) * (2.0 * Kn + 1.0) / 6.0
    g = phi * (1.0 - phi ** Kn) / (1.0 - phi)          # sum_{i=1}^{Kn} phi^i
    # sum_{i,j=1}^{Kn} phi^|i-j| = Kn + 2 sum_{d=1}^{Kn-1} (Kn-d) phi^d
    d = np.arange(1, Kn)
    sym = Kn + 2.0 * np.sum((Kn - d) * phi ** d)
    gm = t0 * t0 * s * s * (sym - 2.0 * Kn * g + Kn * Kn)
    return white, gm, rw


def outage_gm_continuous(s, Tc, T):
    a = T / Tc
    return s * s * (2.0 * Tc * Tc * (a - 1.0 + np.exp(-a))
                    - 2.0 * T * Tc * (1.0 - np.exp(-a)) + T * T)
