# Astron Built this AP
# Project 129 | Navigation | Photon-limited X-ray pulsar TOA estimation
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Pulse time-of-arrival estimation from individual X-ray photon events, the
# measurement behind pulsar-based (XNAV) spacecraft navigation.
#
# Events form an inhomogeneous Poisson process whose rate, folded at the
# predicted pulsar frequency, is lambda(phi - delta). The phase offset delta,
# times c / f, is the range error along the pulsar line of sight. The profile
# is a background plus a sum of von Mises peaks, which keeps every quantity
# needed (derivatives, bin integrals, Fourier coefficients) in closed form.

import numpy as np
from dataclasses import dataclass, field
from scipy.special import ive, i0e
from scipy.stats import norm

C_LIGHT = 299792458.0
TWO_PI = 2.0 * np.pi


def wrap(x):
    """Wrap a phase (cycles) into [-0.5, 0.5)."""
    return (np.asarray(x) + 0.5) % 1.0 - 0.5


@dataclass
class Profile:
    """Folded rate lambda(phi) = beta + alpha * sum w_i vM(phi; mu_i, kappa_i).

    vM has unit mean over a cycle, so alpha is the pulsed source rate and
    beta the unpulsed rate (background plus any DC source flux), counts/s.
    """
    alpha: float
    beta: float
    peaks: list = field(default_factory=list)   # (weight, mu, kappa), weights sum to 1
    freq: float = 1.0                           # pulse frequency, Hz

    def _terms(self, phi):
        phi = np.asarray(phi, dtype=float)
        for w, mu, k in self.peaks:
            x = TWO_PI * (phi - mu)
            v = np.exp(k * (np.cos(x) - 1.0)) / i0e(k)
            yield w, k, x, v

    def rate(self, phi):
        out = np.full(np.shape(phi), self.beta, dtype=float)
        for w, k, x, v in self._terms(phi):
            out += self.alpha * w * v
        return out

    def derivs(self, phi):
        """lambda, d lambda/d phi, d2 lambda/d phi2 (phi in cycles)."""
        lam = np.full(np.shape(phi), self.beta, dtype=float)
        d1 = np.zeros(np.shape(phi))
        d2 = np.zeros(np.shape(phi))
        for w, k, x, v in self._terms(phi):
            a = self.alpha * w * v
            s, c = np.sin(x), np.cos(x)
            lam += a
            d1 += -TWO_PI * k * s * a
            d2 += TWO_PI**2 * (k * k * s * s - k * c) * a
        return lam, d1, d2

    def cumulative(self, phi):
        """Integral of lambda from 0 to phi, from the von Mises Fourier series
        vM = 1 + 2 sum (I_n/I_0) cos(2 pi n (phi - mu))."""
        phi = np.asarray(phi, dtype=float)
        out = (self.beta + self.alpha) * phi
        for w, mu, k in self.peaks:
            n = np.arange(1, 4 * int(k) + 60)
            rho = ive(n, k) / ive(0, k)
            n, rho = n[rho > 1e-18], rho[rho > 1e-18]
            arg = TWO_PI * np.multiply.outer(phi - mu, n)
            s = (np.sin(arg) - np.sin(-TWO_PI * mu * n)) @ (rho / (np.pi * n))
            out = out + self.alpha * w * s
        return out

    @property
    def total_rate(self):
        return self.alpha + self.beta

    def sample(self, T, rng, delta=0.0, nu=0.0):
        """Event times on [0, T) and phases folded at the nominal frequency.

        For a fixed time the folded phase density is lambda shifted by
        delta + nu t, and the event rate is constant, so drawing t uniform
        and the profile phase psi from lambda is exact.
        """
        n_tot = rng.poisson(self.total_rate * T)
        t = rng.uniform(0.0, T, n_tot)
        weights = [self.beta] + [self.alpha * w for w, _, _ in self.peaks]
        which = rng.choice(len(weights), n_tot, p=np.array(weights) / sum(weights))
        psi = rng.uniform(0.0, 1.0, n_tot)
        for j, (w, mu, k) in enumerate(self.peaks, start=1):
            m = which == j
            psi[m] = mu + rng.vonmises(0.0, k, m.sum()) / TWO_PI
        return t, (psi + delta + nu * t) % 1.0


def fisher_rate(prof, n=1 << 16):
    """J = integral over one cycle of lambda'^2 / lambda, per second, per cycle^2.

    The integrand is smooth and periodic, so the trapezoid rule converges
    geometrically."""
    phi = np.arange(n) / n
    lam, d1, _ = prof.derivs(phi)
    return np.mean(d1 * d1 / lam)


def crlb_phase(prof, T):
    """Cramer-Rao bound on phase (cycles), known frequency: 1/sqrt(T J)."""
    return 1.0 / np.sqrt(T * fisher_rate(prof))


def crlb_range(prof, T):
    """Range sigma along the line of sight, metres: c sigma_phi / f."""
    return C_LIGHT * crlb_phase(prof, T) / prof.freq


def fisher_binned(prof, T, bins, offset=0.0):
    """Fisher information of the bin counts of an epoch-folded profile.

    mu_j = T [Lambda(e_{j+1} - d) - Lambda(e_j - d)], d mu_j / d d =
    -T [lambda(e_{j+1} - d) - lambda(e_j - d)], I = sum (d mu_j)^2 / mu_j.
    offset is where the true phase sits within a bin, in bins."""
    e = (np.arange(bins + 1) - offset) / bins
    cum = prof.cumulative(e)
    lam = prof.rate(e)
    mu = T * np.diff(cum)
    dmu = -T * np.diff(lam)
    return np.sum(dmu * dmu / mu)


# ---------------------------------------------------------------- estimators

def loglike_grid(phi, prof, m=4096):
    """Approximate l(delta) = sum log lambda(phi_k - delta) on m grid points by
    histogramming events into m bins and circular correlation with log lambda."""
    h = np.bincount(np.floor(phi * m).astype(int) % m, minlength=m).astype(float)
    g = np.log(prof.rate((np.arange(m) + 0.5) / m))
    ll = np.real(np.fft.ifft(np.fft.fft(h) * np.conj(np.fft.fft(g))))
    return np.arange(m) / m, ll


def _newton_phase(phi, prof, d0, iters=30):
    d = d0
    for _ in range(iters):
        lam, d1, d2 = prof.derivs(phi - d)
        g = -np.sum(d1 / lam)                    # dl/d delta
        h = np.sum(d2 / lam - (d1 / lam) ** 2)   # d2l/d delta2
        if h >= 0:                               # not concave here: gradient step
            step = 1e-3 * np.sign(g)
        else:
            step = -g / h
        step = np.clip(step, -0.01, 0.01)
        d += step
        if abs(step) < 1e-13:
            break
    ll = np.sum(np.log(prof.rate(phi - d)))
    return d, ll


def mle_phase(phi, prof, m=4096, candidates=4):
    """Maximum-likelihood phase offset (cycles, wrapped to [-0.5, 0.5)).

    The gridded log-likelihood picks the strongest local maxima; each is
    refined by Newton on the exact unbinned likelihood and the best kept."""
    grid, ll = loglike_grid(phi, prof, m)
    peaks = np.where((ll > np.roll(ll, 1)) & (ll >= np.roll(ll, -1)))[0]
    peaks = peaks[np.argsort(ll[peaks])[::-1][:candidates]]
    best = None
    for p in peaks:
        d, l = _newton_phase(phi, prof, grid[p])
        if best is None or l > best[1]:
            best = (d, l)
    return float(wrap(best[0]))


def mle_phase_freq(t, phi, prof, T, centred=True):
    """Joint ML estimate of phase offset and frequency error nu (cycles/s) for
    phi_k = psi_k + delta + nu t_k. With centred=True delta refers to the
    mid-observation epoch, which decouples it from nu."""
    tr = t - 0.5 * T if centred else t
    d = mle_phase(phi, prof)
    x = np.array([d, 0.0])
    for _ in range(40):
        lam, d1, d2 = prof.derivs(phi - x[0] - x[1] * tr)
        u, v = d1 / lam, d2 / lam - (d1 / lam) ** 2
        g = -np.array([np.sum(u), np.sum(u * tr)])
        H = np.array([[np.sum(v), np.sum(v * tr)],
                      [np.sum(v * tr), np.sum(v * tr * tr)]])
        step = -np.linalg.solve(H, g)
        x += step
        if abs(step[0]) < 1e-13 and abs(step[1]) * T < 1e-13:
            break
    return float(wrap(x[0])), float(x[1])


def mle_binned(phi, prof, T, bins, grid=4096):
    """ML phase from the epoch-folded histogram only (Poisson bin counts)."""
    n = np.bincount(np.floor(phi * bins).astype(int) % bins, minlength=bins)
    e = np.arange(bins + 1) / bins

    def ll(d):
        mu = T * np.diff(prof.cumulative(e - d))
        return np.sum(n * np.log(mu)), mu

    def grad_hess(d):
        mu = T * np.diff(prof.cumulative(e - d))
        lam, d1, _ = prof.derivs(e - d)
        dmu = -T * np.diff(lam)
        d2mu = T * np.diff(d1)
        g = np.sum(n * dmu / mu)
        h = np.sum(n * (d2mu / mu - (dmu / mu) ** 2))
        return g, h

    # coarse search through the circular correlation of counts with log mu(0)
    k = np.arange(bins)
    mu0 = T * np.diff(prof.cumulative(e))
    c = np.real(np.fft.ifft(np.fft.fft(n) * np.conj(np.fft.fft(np.log(mu0)))))
    order = np.argsort(c)[::-1][:4]
    best = None
    for j in order:
        d = k[j] / bins
        for _ in range(40):
            g, h = grad_hess(d)
            step = np.clip(-g / h if h < 0 else 1e-3 * np.sign(g), -0.5 / bins, 0.5 / bins)
            d += step
            if abs(step) < 1e-13:
                break
        l, _ = ll(d)
        if best is None or l > best[1]:
            best = (d, l)
    return float(wrap(best[0]))


# ---------------------------------------------------------------- threshold

def expected_loglike(prof, m=1 << 14):
    """E l(d) / T = int lambda(phi) log lambda(phi - d) d phi on m offsets."""
    phi = np.arange(m) / m
    lam = prof.rate(phi)
    g = np.log(lam)
    return phi, np.real(np.fft.ifft(np.fft.fft(lam) * np.conj(np.fft.fft(g)))) / m


def secondary_offsets(prof, m=1 << 14, window=0.01, prominence=0.05):
    """Offsets other than d = 0 where the expected log-likelihood has a
    significant local maximum: where a noisy estimate can lock on.

    A maximum counts if it is the largest value within +-window cycles and
    rises above the median (the flat off-pulse plateau) by at least
    `prominence` of the main peak's rise. Returns offsets in [-0.5, 0.5)."""
    d, el = expected_loglike(prof, m)
    w = max(1, int(window * m))
    stack = np.stack([np.roll(el, s) for s in range(-w, w + 1)])
    base = np.median(el)
    keep = (el >= stack.max(axis=0)) & (el - base > prominence * (el.max() - base))
    d = wrap(d[keep])
    return np.sort(d[np.abs(d) > window])


def _lock_terms(prof, d0, n=1 << 15):
    phi = np.arange(n) / n
    lam = prof.rate(phi)
    g = np.log(lam / prof.rate(phi - d0))
    return lam, g


def lock_probability_gauss(prof, T, d0):
    """P[l(d0) > l(0)] with l(0) - l(d0) = sum_k g(phi_k) treated as Gaussian:
    mean T int lambda g, variance T int lambda g^2 (Campbell)."""
    lam, g = _lock_terms(prof, d0)
    mean = T * np.mean(lam * g)
    var = T * np.mean(lam * g * g)
    return norm.sf(mean / np.sqrt(var))


def lock_probability(prof, T, d0):
    """P[l(d0) > l(0)] by the Lugannani-Rice saddle-point formula.

    The sum X = sum_k g(phi_k) over a Poisson process has cumulant generating
    function K(s) = T int lambda (exp(s g) - 1) d phi. With few photons X is
    strongly skewed and the Gaussian tail is badly off; the saddle point
    s* (K'(s*) = 0, negative since the mean is positive) gives
    P(X <= 0) ~ Phi(w) + phi(w) (1/w - 1/u), w = -sqrt(-2 K(s*)),
    u = s* sqrt(K''(s*)). The atom P(N = 0) = exp(-T int lambda) is added,
    counted as half a lock (a tie)."""
    lam, g = _lock_terms(prof, d0)

    def k(s, order):
        e = lam * np.exp(s * g)
        return T * np.mean(e * g**order) if order else T * np.mean(e - lam)

    s = 0.0
    for _ in range(100):            # Newton on K'(s) = 0, K convex
        step = -k(s, 1) / k(s, 2)
        s += step
        if abs(step) < 1e-14:
            break
    w = -np.sqrt(max(-2.0 * k(s, 0), 0.0))
    u = s * np.sqrt(k(s, 2))
    p = norm.cdf(w) + norm.pdf(w) * (1.0 / w - 1.0 / u)
    return p + 0.5 * np.exp(-T * np.mean(lam))


def predicted_rmse(prof, T):
    """CRLB inside the main lobe plus a lock-on term for each secondary
    maximum: MSE = (1 - sum P_i) CRLB^2 + sum P_i d_i^2."""
    crlb2 = crlb_phase(prof, T) ** 2
    ds = secondary_offsets(prof)
    ps = np.array([lock_probability(prof, T, d) for d in ds])
    ps = np.minimum(ps, 0.5)
    return np.sqrt((1 - ps.sum()) * crlb2 + np.sum(ps * ds * ds))
