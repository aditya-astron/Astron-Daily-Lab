# Astron Built this AP
# Project 084 | Error correction | LDPC density evolution vs finite-length decoding
# Author: Aditya (aditya-astron)
# Date: 2026-12-06 IST
"""
Regular LDPC codes: asymptotic thresholds and what a real code of finite
length actually does.

Conventions. LLR L = log P(x=0)/P(x=1), BPSK x -> 1 - 2x, AWGN with noise
std sigma, channel LLR 2y/sigma^2 ~ N(2/sigma^2, 4/sigma^2) for the
all-zero word. Rate R = 1 - dv/dc, Eb/N0 = 1 / (2 R sigma^2).

Asymptotic tools (cycle-free limit, all-zero word by channel/decoder symmetry):

  * BEC: exact threshold eps* = min_x x / lambda(1 - rho(1 - x)).
  * Discretized density evolution on a uniform LLR grid (Richardson-Urbanke):
    variable node = convolution of pmfs (FFT), check node = pairwise
    box-plus x [+] y = 2 atanh(tanh(x/2) tanh(y/2)) through a precomputed
    grid table, applied by repeated squaring of the pmf. The same machinery
    with min(|x|,|y|) gives exact DE for min-sum (and offset min-sum) on the
    grid, because min-sum outputs are grid points already.
  * Gaussian approximation (Chung et al.): track only the message mean,
    m_v = 2/sigma^2 + (dv-1) m_u, 1 - phi(m_u) = (1 - phi(m_v))^(dc-1).

Finite-length tools:

  * Regular (dv, dc) Tanner graph from the configuration model, double edges
    and 4-cycles removed by random socket swaps.
  * Systematic encoder from GF(2) Gauss-Jordan elimination of H.
  * Batched flooding decoders: sum-product in the phi domain
    (phi(x) = -log tanh(x/2) is its own inverse), min-sum and offset
    min-sum, with per-frame syndrome stopping.
"""
import numpy as np
from scipy import sparse
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expit


# ---------------------------------------------------------------- rates

def ebn0_db(sigma, rate):
    return 10 * np.log10(1.0 / (2 * rate * sigma**2))


def sigma_from_ebn0(ebn0, rate):
    return np.sqrt(1.0 / (2 * rate * 10 ** (ebn0 / 10)))


def biawgn_capacity(sigma):
    """C = 1 - E[log2(1 + exp(-L))], L ~ N(2/s^2, 4/s^2), bits per use."""
    m = 2 / sigma**2
    s = 2 / sigma

    def f(z):
        L = m + s * z
        return np.logaddexp(0, -L) / np.log(2) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)

    return 1 - quad(f, -40, 40, limit=400, epsabs=1e-14)[0]


def shannon_sigma(rate):
    return brentq(lambda s: biawgn_capacity(s) - rate, 0.3, 3.0, xtol=1e-12)


# ---------------------------------------------------------------- BEC

def bec_threshold(dv, dc):
    """eps* = min over x in (0,1] of x / (1 - (1-x)^(dc-1))^(dv-1)."""
    g = lambda x: x / (1 - (1 - x) ** (dc - 1)) ** (dv - 1)
    xs = np.linspace(1e-6, 1, 200001)
    i = np.argmin(g(xs))
    lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, len(xs) - 1)]
    # golden-section polish
    for _ in range(100):
        a = lo + 0.382 * (hi - lo)
        b = lo + 0.618 * (hi - lo)
        if g(a) < g(b):
            hi = b
        else:
            lo = a
    x = 0.5 * (lo + hi)
    return g(x), x


def bec_de(eps, dv, dc, iters=100000, tol=1e-12):
    """Erasure probability recursion x <- eps (1 - (1-x)^(dc-1))^(dv-1)."""
    x = eps
    for it in range(iters):
        xn = eps * (1 - (1 - x) ** (dc - 1)) ** (dv - 1)
        if xn < tol or abs(xn - x) < 1e-15:
            return xn, it + 1
        x = xn
    return x, iters


# ---------------------------------------------------------------- discretized DE

class GridDE:
    """Density evolution on LLR grid i*delta, |i| <= K, saturating at the ends."""

    def __init__(self, dv, dc, delta=0.05, lmax=30.0, rule="bp", offset=0.0):
        self.dv, self.dc = dv, dc
        self.delta = delta
        self.K = int(round(lmax / delta))
        self.L = 2 * self.K + 1
        self.x = np.arange(-self.K, self.K + 1) * delta
        self.rule = rule
        self.offset = offset
        a = self.x[:, None]
        b = self.x[None, :]
        mag = np.minimum(np.abs(a), np.abs(b))
        sgn = np.sign(a) * np.sign(b)
        if rule == "bp":
            with np.errstate(divide="ignore", over="ignore"):
                # phi is decreasing and self-inverse; phi(0) = inf, phi(inf) = 0
                z = phi(phi(np.abs(a)) + phi(np.abs(b)))
            z = np.nan_to_num(z, nan=0.0, posinf=self.K * delta)
            mag = np.minimum(z, mag)
        elif rule != "minsum":
            raise ValueError(rule)
        idx = np.rint(sgn * mag / delta).astype(np.int64) + self.K
        self.table = idx.ravel()

    # -- pmf helpers
    def gaussian_pmf(self, mean, var):
        """Channel LLR pmf: N(mean, var) integrated over grid cells, tails to end bins."""
        from scipy.special import ndtr
        edges = (np.arange(-self.K, self.K + 2) - 0.5) * self.delta
        cdf = ndtr((edges - mean) / np.sqrt(var))
        p = np.diff(cdf)
        p[0] += cdf[0]
        p[-1] += 1 - cdf[-1]
        return p

    def box(self, p, q):
        return np.bincount(self.table, weights=np.outer(p, q).ravel(), minlength=self.L)

    def check(self, p):
        """Distribution of the check-to-variable message from dc-1 inputs."""
        n = self.dc - 1
        out, base = None, p
        while n:
            if n & 1:
                out = base if out is None else self.box(out, base)
            n >>= 1
            if n:
                base = self.box(base, base)
        if self.rule == "minsum" and self.offset > 0:
            out = self.apply_offset(out)
        return out

    def apply_offset(self, p):
        """|m| <- max(|m| - beta, 0) with sign kept; beta a multiple of delta."""
        s = int(round(self.offset / self.delta))
        K = self.K
        q = np.zeros_like(p)
        pos, neg = p[K + 1:], p[:K][::-1]  # magnitudes 1..K
        q[K] = p[K] + pos[:s].sum() + neg[:s].sum()
        q[K + 1:K + 1 + (K - s)] = pos[s:]
        q[K - (K - s):K] = neg[s:][::-1]
        return q

    def conv(self, p, q):
        """Sum of independent LLRs, clipped back to the grid."""
        n = 2 * self.L - 1
        nf = 1 << (n - 1).bit_length()
        r = np.fft.irfft(np.fft.rfft(p, nf) * np.fft.rfft(q, nf), nf)[:n]
        r = np.maximum(r, 0)
        # index j in r corresponds to grid value (j - 2K) * delta
        K = self.K
        out = r[K:K + self.L].copy()
        out[0] += r[:K].sum()
        out[-1] += r[K + self.L:].sum()
        return out / out.sum()

    def power(self, p, n):
        out, base = None, p
        while n:
            if n & 1:
                out = base if out is None else self.conv(out, base)
            n >>= 1
            if n:
                base = self.conv(base, base)
        return out

    def error_prob(self, p):
        return p[:self.K].sum() + 0.5 * p[self.K]

    def run(self, sigma, max_iter=3000, target=1e-9):
        """Return (converged, final Pe of variable-to-check message, iterations)."""
        ch = self.gaussian_pmf(2 / sigma**2, 4 / sigma**2)
        v = ch
        pe_hist = []
        for it in range(1, max_iter + 1):
            u = self.check(v)
            v = self.conv(ch, self.power(u, self.dv - 1))
            pe = self.error_prob(v)
            pe_hist.append(pe)
            if pe < target:
                return True, pe, it
            # a fixed point: Pe has stopped moving
            if it > 50 and pe_hist[-50] - pe < 1e-10 * pe_hist[-50]:
                return False, pe, it
        return False, pe, max_iter

    def threshold(self, lo, hi, tol=2e-4, **kw):
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            ok = self.run(mid, **kw)[0]
            lo, hi = (mid, hi) if ok else (lo, mid)
        return 0.5 * (lo + hi)


# ---------------------------------------------------------------- Gaussian approximation

def phi_ga_exact(m):
    """phi(m) = 1 - E[tanh(u/2)], u ~ N(m, 2m); written as E[2 expit(-u)]."""
    if m <= 0:
        return 1.0
    s = np.sqrt(2 * m)
    f = lambda z: 2 * expit(-(m + s * z)) * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    return quad(f, -40, 40, limit=400, epsabs=0, epsrel=1e-12, points=[-m / s])[0]


class GaussApprox:
    def __init__(self, dv, dc):
        self.dv, self.dc = dv, dc
        lm = np.linspace(np.log(1e-6), np.log(400.0), 600)
        lp = np.log([phi_ga_exact(np.exp(v)) for v in lm])
        self._f = CubicSpline(lm, lp)      # log m -> log phi
        self._g = CubicSpline(lp[::-1], lm[::-1])  # log phi -> log m (phi decreasing)
        self.lm, self.lp = lm, lp

    def phi(self, m):
        return np.exp(self._f(np.log(m)))

    def phi_inv(self, y):
        return np.exp(self._g(np.log(y)))

    def run(self, sigma, max_iter=20000):
        mu0 = 2 / sigma**2
        mu = 0.0
        for it in range(1, max_iter + 1):
            mv = mu0 + (self.dv - 1) * mu
            if mv >= np.exp(self.lm[-1]):
                return True, it
            y = 1 - (1 - self.phi(mv)) ** (self.dc - 1)
            mu_new = self.phi_inv(max(y, np.exp(self.lp[-1])))
            if mu_new - mu < 1e-12:
                return False, it
            mu = mu_new
        return False, max_iter

    def threshold(self, lo=0.6, hi=1.2, tol=1e-6):
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.run(mid)[0] else (lo, mid)
        return 0.5 * (lo + hi)


# ---------------------------------------------------------------- code construction

def regular_tanner(n, dv, dc, rng, max_sweeps=200):
    """Edge list (check, var) of a (dv, dc)-regular graph with no 4-cycles."""
    assert (n * dv) % dc == 0
    m = n * dv // dc
    E = n * dv
    var = np.repeat(np.arange(n), dv)
    chk = np.repeat(np.arange(m), dc)
    rng.shuffle(chk)
    for _ in range(max_sweeps):
        bad = _bad_edges(var, chk, n, m)
        if not bad.size:
            break
        # swap each offending edge's check socket with a random edge
        others = rng.integers(0, E, bad.size)
        for a, b in zip(bad, others):
            chk[a], chk[b] = chk[b], chk[a]
    else:
        raise RuntimeError("could not remove short cycles")
    return chk, var, m


def _bad_edges(var, chk, n, m):
    H = sparse.csr_matrix((np.ones(var.size, dtype=np.int64), (chk, var)), shape=(m, n))
    bad = set()
    # double edges
    dup = H.data > 1
    if dup.any():
        rows = np.repeat(np.arange(m), np.diff(H.indptr))
        for r, c in zip(rows[dup], H.indices[dup]):
            bad.update(np.flatnonzero((chk == r) & (var == c))[:1].tolist())
    # 4-cycles: two variables sharing two or more checks
    Hb = (H > 0).astype(np.int64)
    G = (Hb.T @ Hb).tocoo()
    sel = (G.row < G.col) & (G.data > 1)
    for v1, v2 in zip(G.row[sel], G.col[sel]):
        # break the cycle at an edge of v1 that lands on a shared check
        shared = np.intersect1d(chk[var == v1], chk[var == v2])
        e = np.flatnonzero((var == v1) & (chk == shared[0]))
        bad.add(int(e[0]))
    return np.array(sorted(bad), dtype=np.int64)


def parity_matrix(chk, var, m, n):
    H = np.zeros((m, n), dtype=np.uint8)
    H[chk, var] = 1
    return H


def systematic_encoder(H):
    """Return (info_cols, parity_cols, P) with c[parity_cols] = P @ c[info_cols] mod 2."""
    A = H.copy().astype(np.uint8)
    m, n = A.shape
    pivots = []
    r = 0
    for c in range(n):
        if r == m:
            break
        rows = np.flatnonzero(A[r:, c]) + r
        if not rows.size:
            continue
        p = rows[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        hit = np.flatnonzero(A[:, c])
        hit = hit[hit != r]
        A[hit] ^= A[r]
        pivots.append(c)
        r += 1
    A = A[:r]
    piv = np.array(pivots)
    info = np.setdiff1d(np.arange(n), piv)
    # rows of A: c[piv_i] + sum_j A[i, info_j] c[info_j] = 0
    return info, piv, A[:, info]


def encode(info_bits, enc):
    info, piv, P = enc
    F, k = info_bits.shape
    n = info.size + piv.size
    c = np.zeros((F, n), dtype=np.uint8)
    c[:, info] = info_bits
    c[:, piv] = (info_bits.astype(np.int64) @ P.T.astype(np.int64)) & 1
    return c


# ---------------------------------------------------------------- decoders

PHI_MIN, PHI_MAX = 1e-12, 60.0


def phi(x):
    """-log tanh(x/2) = log((e^x + 1)/(e^x - 1)), its own inverse on (0, inf)."""
    # log(1 - e^-x): expm1 form for small x, log1p form for large x (keeps
    # full relative precision of the tiny result above x ~ 20)
    e = np.exp(-x)
    with np.errstate(divide="ignore"):
        tail = np.where(x > np.log(2), np.log1p(-np.minimum(e, 0.5)), np.log(-np.expm1(-x)))
    return np.log1p(e) - tail


class Decoder:
    """Flooding message passing on an edge list sorted by check node."""

    def __init__(self, chk, var, m, n):
        order = np.lexsort((var, chk))
        self.chk = chk[order]
        self.var = var[order]
        self.m, self.n = m, n
        self.starts = np.flatnonzero(np.r_[True, np.diff(self.chk) != 0])
        self.deg = np.diff(np.r_[self.starts, self.chk.size])
        E = self.chk.size
        self.A = sparse.csr_matrix((np.ones(E), (np.arange(E), self.var)), shape=(E, n))
        self.AT = self.A.T.tocsr()

    def _seg(self, x, ufunc):
        return ufunc.reduceat(x, self.starts, axis=1)

    def _expand(self, s):
        return np.repeat(s, self.deg, axis=1)

    def check_update(self, v, rule, offset=0.0):
        neg = (v < 0)
        parity = self._expand(self._seg(neg.astype(np.int64), np.add) & 1) ^ neg
        sgn = 1 - 2 * parity.astype(np.float64)
        a = np.abs(v)
        if rule == "bp":
            f = phi(np.clip(a, PHI_MIN, PHI_MAX))
            tot = self._expand(self._seg(f, np.add))
            mag = phi(np.clip(tot - f, PHI_MIN, PHI_MAX))
        else:
            mn = self._seg(a, np.minimum)
            mnE = self._expand(mn)
            is_min = a == mnE
            cnt = self._expand(self._seg(is_min.astype(np.int64), np.add))
            a2 = np.where(is_min, np.inf, a)
            mn2 = self._expand(self._seg(a2, np.minimum))
            # extrinsic minimum: the edge holding the unique minimum sees the second one
            mag = np.where(is_min & (cnt == 1), mn2, mnE)
            if offset:
                mag = np.maximum(mag - offset, 0.0)
        return sgn * mag

    def decode(self, llr, rule="bp", iters=50, offset=0.0, stop=True):
        """llr: (F, n). Returns hard decisions (F, n), posterior LLRs, iterations used.

        stop=False runs every iteration even after the syndrome clears (used to
        reach the exact fixed point on cycle-free graphs)."""
        F = llr.shape[0]
        Lv = llr[:, self.var]                  # variable-to-check, edge order
        post = llr.copy()
        done = np.zeros(F, dtype=bool)
        used = np.full(F, iters)
        hard = (post < 0).astype(np.uint8)
        for it in range(1, iters + 1):
            act = ~done
            if not act.any():
                break
            u = self.check_update(Lv[act], rule, offset)
            tot = (self.AT @ u.T).T + llr[act]
            Lv[act] = tot[:, self.var] - u
            post[act] = tot
            hard[act] = (tot < 0)
            syn = (hard[act][:, self.var].astype(np.int64))
            ok = ~(self._seg(syn, np.add) & 1).any(axis=1)
            idx = np.flatnonzero(act)
            if stop:
                done[idx[ok]] = True
                used[idx[ok]] = it
        return hard, post, used
