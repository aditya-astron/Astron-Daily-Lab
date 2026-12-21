# Astron Built this AP
# Project 119 | Navigation | LAMBDA integer ambiguity resolution for formation-flying GPS
# Author: Aditya (aditya-astron)
# Date: 2026-12-21 IST
"""
Integer least squares (ILS) for carrier-phase ambiguities, LAMBDA style.

Given a float ambiguity vector a_hat with covariance Q (cycles), find the
integer vector minimising (a - a_hat)^T Q^-1 (a - a_hat).

1. Factor Q = L^T D L (L unit lower triangular). Conditioning runs from the
   last component to the first, so D[i] is the variance of a_i given
   a_{i+1..n-1}.
2. Decorrelate with an integer unimodular Z (integer Gauss transforms plus
   swaps that push small conditional variances to the back). Z^T Q Z has the
   same ADOP but a much flatter D spectrum, which makes the search cheap and
   bootstrapping almost optimal.
3. Depth-first Schnorr-Euchner search inside a shrinking ellipsoid, keeping
   the best m candidates (m = 2 for the ratio test).

References: Teunissen (1995) J. Geodesy 70; de Jonge & Tiberius (1996)
LGR-12; Teunissen (1998) bootstrapped success rate; Verhagen (2005).
"""
import math
import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2, norm


def ldl(Q):
    """Q = L^T diag(D) L with L unit lower triangular (LAMBDA convention)."""
    Q = np.array(Q, dtype=float, copy=True)
    n = Q.shape[0]
    L = np.zeros((n, n))
    D = np.zeros(n)
    for i in range(n - 1, -1, -1):
        D[i] = Q[i, i]
        if D[i] <= 0.0:
            raise np.linalg.LinAlgError("matrix not positive definite")
        L[i, :i + 1] = Q[i, :i + 1] / math.sqrt(D[i])
        for j in range(i):
            Q[j, :j + 1] -= L[i, :j + 1] * L[i, j]
        L[i, :i + 1] /= L[i, i]
    return L, D


def decorrelate(Q):
    """Return integer Z, and L, D of Z^T Q Z = L^T D L."""
    L, D = ldl(Q)
    n = len(D)
    iZt = np.eye(n)          # inverse transpose of Z, built alongside L
    i1 = n - 2
    swapped = True
    while swapped:
        i = n - 1
        swapped = False
        while not swapped and i > 0:
            i -= 1
            if i <= i1:
                for j in range(i + 1, n):
                    mu = round(L[j, i])
                    if mu != 0:
                        L[j:, i] -= mu * L[j:, j]
                        iZt[:, j] += mu * iZt[:, i]
            delta = D[i] + L[i + 1, i] ** 2 * D[i + 1]
            if delta < D[i + 1]:
                lam = D[i + 1] * L[i + 1, i] / delta
                eta = D[i] / delta
                D[i] = eta * D[i + 1]
                D[i + 1] = delta
                L[i:i + 2, :i] = np.array([[-L[i + 1, i], 1.0], [eta, lam]]) @ L[i:i + 2, :i]
                L[i + 1, i] = lam
                tmp = L[i + 2:, i].copy()
                L[i + 2:, i] = L[i + 2:, i + 1]
                L[i + 2:, i + 1] = tmp
                tmp = iZt[:, i].copy()
                iZt[:, i] = iZt[:, i + 1]
                iZt[:, i + 1] = tmp
                i1 = i
                swapped = True
    Z = np.rint(np.linalg.inv(iZt).T)
    return Z, L, D


def search(zhat, L, D, m=2):
    """Best m integer vectors for sum_i (z_i - zc_i)^2 / D_i.

    zc_i = zhat_i + sum_{j>i} L[j,i] (z_j - zc_j): conditional estimate of
    component i given the integers already fixed at j > i.
    Returns (candidates n x m, squared norms m), sorted ascending.
    """
    n = len(zhat)
    best = []                     # list of (norm, vector), kept sorted
    radius = math.inf
    z = np.zeros(n)
    zc = np.zeros(n)
    resid = np.zeros(n)           # z_j - zc_j
    partial = np.zeros(n + 1)     # partial[i] = cost of components i..n-1
    step = np.zeros(n)

    def cond(i):
        return zhat[i] + L[i + 1:, i] @ resid[i + 1:]

    k = n - 1
    zc[k] = zhat[k]
    z[k] = round(zc[k])
    step[k] = 1.0 if zc[k] - z[k] > 0 else -1.0
    while True:
        r = z[k] - zc[k]
        cost = partial[k + 1] + r * r / D[k]
        if cost < radius:
            if k > 0:
                resid[k] = r
                partial[k] = cost
                k -= 1
                zc[k] = cond(k)
                z[k] = round(zc[k])
                step[k] = 1.0 if zc[k] - z[k] > 0 else -1.0
                continue
            best.append((cost, z.copy()))
            best.sort(key=lambda t: t[0])
            if len(best) > m:
                best.pop()
            if len(best) == m:
                radius = best[-1][0]
            # next sibling at level 0 (zig-zag around zc)
            z[0] += step[0]
            step[0] = -step[0] - math.copysign(1.0, step[0])
            continue
        # outside the ellipsoid: go up one level and take the next sibling
        if k == n - 1:
            break
        k += 1
        z[k] += step[k]
        step[k] = -step[k] - math.copysign(1.0, step[k])
    cands = np.array([b[1] for b in best]).T
    norms = np.array([b[0] for b in best])
    return cands, norms


def lambda_ils(ahat, Q, m=2):
    """ILS solution of the float ambiguities. Returns (afix n x m, sqnorm m, Z)."""
    ahat = np.asarray(ahat, dtype=float)
    shift = np.floor(ahat)                    # search near zero, add back later
    Z, L, D = decorrelate(Q)
    zhat = Z.T @ (ahat - shift)
    zfix, sq = search(zhat, L, D, m)
    afix = np.linalg.solve(Z.T, zfix)
    return np.rint(afix) + shift[:, None], sq, Z


def bootstrap(ahat, L, D):
    """Sequential conditional rounding, last component first."""
    n = len(ahat)
    z = np.zeros(n)
    resid = np.zeros(n)
    for i in range(n - 1, -1, -1):
        zc = ahat[i] + L[i + 1:, i] @ resid[i + 1:]
        z[i] = round(zc)
        resid[i] = z[i] - zc
    return z


def success_bootstrap(D):
    """Exact bootstrapped success rate (Teunissen 1998)."""
    return float(np.prod(2.0 * norm.cdf(0.5 / np.sqrt(D)) - 1.0))


def adop(Q):
    """Ambiguity dilution of precision, det(Q)^(1/2n), in cycles."""
    sign, logdet = np.linalg.slogdet(Q)
    return math.exp(logdet / (2 * Q.shape[0]))


def success_ils_upper(Q):
    """ADOP-based upper bound on the ILS success rate (Teunissen 2000):
    pull-in region volume equals 1, so P <= P(chi2_n <= c_n / ADOP^2)
    with c_n the squared radius of the unit-volume n-ball over pi."""
    n = Q.shape[0]
    log_cn = (2.0 / n) * (math.log(n / 2.0) + gammaln(n / 2.0)) - math.log(math.pi)
    return float(chi2.cdf(math.exp(log_cn) / adop(Q) ** 2, n))
