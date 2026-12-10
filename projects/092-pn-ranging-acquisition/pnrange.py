# Astron Built this AP
# Project 092 | Navigation / RF ranging | PN ranging code acquisition: component correlation, M-ary error and CRT range resolution
# Author: Aditya (aditya-astron)
# Date: 2026-12-10 IST
"""Composite PN ranging codes in the style of CCSDS 414.1-B.

The ranging code is built from six short periodic components with pairwise
coprime lengths 2, 7, 11, 15, 19, 23, combined chip by chip as

    s(n) = sign( v*C1(n) + C2(n) + C3(n) + C4(n) + C5(n) + C6(n) )

with v = 2 (T2B, acquisition-friendly) or v = 4 (T4B, tracking-friendly).
v is even and five unit terms are added, so the sum is odd and never zero.
The period is the product of the lengths, 1 009 470 chips.

The receiver never searches a million phases. It correlates the received
code against each component separately (2+7+11+15+19+23 = 77 correlators),
picks the best phase of each, and rebuilds the full code phase with the
Chinese remainder theorem.

Component sequences: C1 = [+1, -1] (the range clock), C4 an m-sequence of
x^4 + x + 1, and C2, C3, C5, C6 Legendre sequences of primes p = 3 mod 4.
All have a two-level periodic autocorrelation (1 at zero lag, -1/L elsewhere,
-1 for C1). The lengths and the combining rule are those of the standard;
the individual sequences are constructed here rather than copied, so the
exact correlation numbers are for this code family.

Key fact used throughout: because the lengths are coprime, over one full
period every 6-tuple of component phases occurs exactly once. Averages of
any function of the components over the period are therefore averages over
the product of the per-component empirical distributions, which gives exact
rational correlation values without generating the long code.
"""
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
from scipy import integrate, optimize, special, stats

LENGTHS = (2, 7, 11, 15, 19, 23)
PERIOD = prod(LENGTHS)  # 1 009 470


def legendre_sequence(p):
    """+1 at 0 and at quadratic residues, -1 at non-residues (p prime)."""
    qr = {(i * i) % p for i in range(1, p)}
    return np.array([1] + [1 if i in qr else -1 for i in range(1, p)], dtype=np.int64)


def msequence_15():
    """Length-15 m-sequence from the LFSR x^4 + x + 1, mapped 0 -> +1, 1 -> -1."""
    state = [1, 0, 0, 0]
    out = []
    for _ in range(15):
        out.append(state[-1])
        fb = state[-1] ^ state[0]  # taps for x^4 + x + 1
        state = [fb] + state[:-1]
    return np.array([1 - 2 * b for b in out], dtype=np.int64)


def components():
    c1 = np.array([1, -1], dtype=np.int64)
    return [c1, legendre_sequence(7), legendre_sequence(11), msequence_15(),
            legendre_sequence(19), legendre_sequence(23)]


def periodic_autocorr(c):
    """Normalised periodic autocorrelation, exact (Fractions)."""
    L = len(c)
    return [Fraction(int(np.dot(c, np.roll(c, -j))), L) for j in range(L)]


def composite(v, n=None, comps=None):
    """Composite chips s(n) for chip indices n (default: one full period)."""
    comps = comps or components()
    if n is None:
        n = np.arange(PERIOD, dtype=np.int64)
    acc = v * comps[0][n % 2]
    for c in comps[1:]:
        acc = acc + c[n % len(c)]
    return np.sign(acc).astype(np.int8)


def _cond_mean_sign(v, k, comps):
    """f_k(c) = E[sign(S) | C_k = c] under the exact per-period distribution.

    Each other component C_m is +1 with probability (#ones)/L_m and, by the
    CRT argument, independent of C_k over the full period.
    """
    weights = [v, 1, 1, 1, 1, 1]
    p_plus = [Fraction(int((c == 1).sum()), len(c)) for c in comps]
    others = [m for m in range(6) if m != k]
    f = {}
    for ck in (1, -1):
        total = Fraction(0)
        for signs in product((1, -1), repeat=5):
            pr = Fraction(1)
            acc = weights[k] * ck
            for m, sgn in zip(others, signs):
                pr *= p_plus[m] if sgn == 1 else 1 - p_plus[m]
                acc += weights[m] * sgn
            total += pr * (1 if acc > 0 else -1)
        f[ck] = total
    return f


def exact_component_correlation(v, comps=None):
    """R_k(j) = (1/P) sum_n s(n) C_k(n + j) over one period, as Fractions.

    Returns a list of length-L_k lists. Lag 0 is the in-phase correlation
    that sets acquisition power for component k.
    """
    comps = comps or components()
    out = []
    for k, c in enumerate(comps):
        f = _cond_mean_sign(v, k, comps)
        L = len(c)
        out.append([sum(f[int(c[p])] * int(c[(p + j) % L]) for p in range(L)) / L
                    for j in range(L)])
    return out


def independent_model_correlation(v):
    """Lag-0 R_k if every component were a fair coin (no length imbalance)."""
    weights = [v, 1, 1, 1, 1, 1]
    out = []
    for k in range(6):
        acc = Fraction(0)
        for signs in product((1, -1), repeat=6):
            s = 1 if sum(w * x for w, x in zip(weights, signs)) > 0 else -1
            acc += Fraction(s * signs[k], 64)
        out.append(acc)
    return out


def crt(residues, moduli=LENGTHS):
    """Smallest non-negative x with x = r_i mod m_i (moduli pairwise coprime)."""
    M = prod(moduli)
    x = 0
    for r, m in zip(residues, moduli):
        Mi = M // m
        x += r * Mi * pow(Mi, -1, m)
    return x % M


def mary_error(delta, M):
    """Probability that the in-phase correlator loses to one of M-1 others.

    Decision statistics: in-phase mean exceeds every out-of-phase mean by the
    same amount, and the noise covariance is two-level (a sigma^2 between
    distinct lags). Subtracting the common part leaves M independent
    Gaussians of variance sigma^2 (1 - a), i.e. orthogonal M-ary signalling:

        Pe = 1 - int phi(x) Phi(x + delta)^(M-1) dx

    with delta = (mean_0 - mean_off) / (sigma sqrt(1 - a)).
    """
    if M == 2:
        return float(stats.norm.sf(delta / np.sqrt(2.0)))
    # integrate 1 - Phi^(M-1) directly so small Pe keeps its relative accuracy
    f = lambda x: stats.norm.pdf(x) * -np.expm1((M - 1) * special.log_ndtr(x + delta))
    val, _ = integrate.quad(f, -delta - 12.0, 12.0, points=[-delta], limit=400,
                            epsabs=0.0, epsrel=1e-11)
    return val


def component_delta(prn0_T, R0, Roff, a):
    """Separation for one component given total Pr*T/N0 (linear).

    Chip-level model r(n) = sqrt(Ec) s(n) + w(n), w ~ N(0, N0/2), N chips:
    mean_j = sqrt(Ec) N R(j), noise cov = (N0/2) N A(i - j). Hence
    delta = sqrt(2 Pr T / N0) (R0 - Roff) / sqrt(1 - a).
    """
    return np.sqrt(2.0 * prn0_T) * (R0 - Roff) / np.sqrt(1.0 - a)


def acquisition_failure(prn0_T, v, corr=None, comps=None):
    """Per-component error and P(any component wrong) assuming independence."""
    comps = comps or components()
    corr = corr or exact_component_correlation(v, comps)
    pe = []
    for c, R in zip(comps, corr):
        A = periodic_autocorr(c)
        pe.append(mary_error(component_delta(prn0_T, float(R[0]), float(R[1]),
                                             float(A[1])), len(c)))
    return pe, float(-np.expm1(np.sum(np.log1p(-np.array(pe)))))


def required_prn0_T(target, v, corr=None):
    """Pr*T/N0 (linear) giving P(acquisition failure) = target."""
    corr = corr or exact_component_correlation(v)
    g = lambda x_db: np.log(acquisition_failure(10 ** (x_db / 10), v, corr)[1]) - np.log(target)
    return 10 ** (optimize.brentq(g, 0.0, 40.0, xtol=1e-10) / 10)


def simulate_acquisition(v, prn0_T, trials, rng, periods=1, comps=None):
    """Chip-level Monte Carlo of the 77-correlator acquisition.

    Each trial draws a random code phase tau, sends `periods` full periods
    of s(n + tau) in AWGN, folds the samples modulo each component length
    (the sufficient statistic for that component), correlates against all
    phases, takes the argmax and rebuilds tau by CRT.
    Returns (per-component error counts, full-range error count).
    """
    comps = comps or components()
    s = composite(v, comps=comps).astype(np.float64)
    N = PERIOD * periods
    # Ec / (N0/2) per chip so that Ec N / N0 = prn0_T; noise sigma = 1
    amp = np.sqrt(2.0 * prn0_T / N)
    n = np.arange(N, dtype=np.int64)
    errs = np.zeros(6, dtype=np.int64)
    range_errs = 0
    for _ in range(trials):
        tau = int(rng.integers(PERIOD))
        r = amp * np.tile(np.roll(s, -tau), periods) + rng.standard_normal(N)
        est = []
        for k, c in enumerate(comps):
            L = len(c)
            z = np.bincount(n % L, weights=r, minlength=L)
            # r(n) ~ s(n + tau) correlates with C_k(n + tau): y_j = sum_p z(p) C_k(p + j)
            y = [np.dot(z, np.roll(c, -j)) for j in range(L)]
            j = int(np.argmax(y))
            est.append(j)
            errs[k] += j != tau % L
        range_errs += crt(est) != tau
    return errs, range_errs
