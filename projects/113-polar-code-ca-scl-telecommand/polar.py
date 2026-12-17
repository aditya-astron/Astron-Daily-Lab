# Astron Built this AP
# Project 113 | Telemetry and error correction | CRC-aided polar codes for short telecommand frames
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
Polar code toolkit: construction (exact BEC Bhattacharyya, Gaussian
approximation for BI-AWGN), encoding, SC and CRC-aided SC list decoding with
exact LLR path metrics, and the finite-length normal approximation used as
the benchmark.

Conventions
-----------
x = u G_N with G_N = F^{(x)n}, F = [[1, 0], [1, 1]], natural (non bit-reversed)
order. Splitting u = (u_a, u_b) gives x = ((u_a + u_b) G_{N/2}, u_b G_{N/2}),
so the decoder tree visits the first half first:

    left child  LLR  f(a, b) = 2 atanh(tanh(a/2) tanh(b/2))
    right child LLR  g(a, b, v) = b + (1 - 2 v) a

and returns partial sums (v_a xor v_b, v_b). BPSK maps 0 -> +1, channel
LLR = 2 y / sigma^2.

Path metric (Balatsoukas-Stimming et al. 2015): PM += ln(1 + exp(-(1 - 2u) L))
at every leaf, frozen or not. Summed over all N leaves this is exactly
-ln P(u | y) up to a path-independent constant, so a list that is never
pruned performs ML decoding.
"""
import numpy as np
from scipy.special import erfc
from scipy.stats import norm


# ---------------------------------------------------------------- encoding

def polar_transform(u):
    """x = u F^{(x)n} over GF(2), for a (..., N) array of 0/1."""
    x = np.array(u, dtype=np.uint8, copy=True)
    N = x.shape[-1]
    h = 1
    while h < N:
        x = x.reshape(x.shape[:-1] + (N // (2 * h), 2, h))
        x[..., 0, :] ^= x[..., 1, :]
        x = x.reshape(x.shape[:-3] + (N,))
        h *= 2
    return x


def generator_matrix(N):
    F = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    G = np.array([[1]], dtype=np.uint8)
    while G.shape[0] < N:
        G = np.kron(G, F)
    return G


# ------------------------------------------------------------ construction

def bec_bhattacharyya(n, eps):
    """Exact erasure probabilities of the N = 2^n synthetic channels of a
    BEC(eps), natural order. The first polarization step acts on the raw
    channels and corresponds to the most significant index bit (first half
    of u = 'minus' channel 2z - z^2, second half = 'plus' channel z^2), so
    each later step appends a less significant bit."""
    z = np.array([eps], dtype=float)
    for _ in range(n):
        z = np.stack([2 * z - z * z, z * z], axis=1).ravel()
    return z


def phi(m):
    """Chung's approximation to phi(m) = 1 - E[tanh(L/2)], L ~ N(m, 2m)."""
    m = np.asarray(m, dtype=float)
    out = np.ones_like(m)
    lo = (m > 0) & (m < 10)
    hi = m >= 10
    out[lo] = np.exp(-0.4527 * m[lo] ** 0.86 + 0.0218)
    mh = m[hi]
    out[hi] = np.sqrt(np.pi / mh) * np.exp(-mh / 4) * (1 - 10 / (7 * mh))
    return out


def phi_exact(m):
    """phi(m) by direct quadrature; used only to check the approximation."""
    from scipy.integrate import quad
    s = np.sqrt(2 * m)
    # 1 - tanh(u/2) = 2/(1 + e^u), integrated against the Gaussian density
    f = lambda u: 2.0 / (1.0 + np.exp(u)) * norm.pdf(u, m, s)
    return quad(f, m - 40 * s, m + 40 * s, limit=400, points=[0.0, m])[0]


def phi_inv(y):
    """Invert phi by bisection on log m (phi is strictly decreasing)."""
    y = np.asarray(y, dtype=float)
    lo = np.full_like(y, -20.0)
    hi = np.full_like(y, np.log(1e4))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        big = phi(np.exp(mid)) > y
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    return np.exp(0.5 * (lo + hi))


def ga_means(n, sigma):
    """Gaussian-approximation LLR means of the synthetic channels."""
    m = np.array([2.0 / sigma ** 2])
    for _ in range(n):
        minus = phi_inv(1 - (1 - phi(m)) ** 2)
        m = np.stack([minus, 2 * m], axis=1).ravel()   # same order as BEC
    return m


def ga_error_prob(n, sigma):
    """Genie-aided bit error probability Q(sqrt(m/2)) per synthetic channel."""
    m = ga_means(n, sigma)
    return 0.5 * erfc(np.sqrt(m / 2) / np.sqrt(2))


def info_set(reliab_err, K):
    """Indices of the K most reliable channels (lowest error), sorted."""
    return np.sort(np.argsort(reliab_err, kind="stable")[:K])


# --------------------------------------------------------------------- CRC

class CRC:
    """Bitwise MSB-first CRC with zero initial value, no final xor."""

    def __init__(self, poly, width):
        self.poly, self.w = poly, width

    def bits(self, msg):
        reg = 0
        top = 1 << (self.w - 1)
        mask = (1 << self.w) - 1
        for b in msg:
            fb = ((reg & top) != 0) ^ int(b)
            reg = (reg << 1) & mask
            if fb:
                reg ^= self.poly
        return np.array([(reg >> (self.w - 1 - i)) & 1 for i in range(self.w)],
                        dtype=np.uint8)

    def append(self, msg):
        return np.concatenate([np.asarray(msg, dtype=np.uint8), self.bits(msg)])

    def check(self, word):
        """A message with its CRC appended leaves a zero remainder."""
        return not self.bits(word).any()


# 5G NR CRC11 polynomial x^11 + x^10 + x^9 + x^5 + 1 (TS 38.212 5.1)
CRC11 = CRC(0x621, 11)
# CRC-8 x^8 + x^2 + x + 1
CRC8 = CRC(0x07, 8)


# ---------------------------------------------------------------- decoders

def f_llr(a, b):
    """Exact check-node LLR, stable form of 2 atanh(tanh(a/2) tanh(b/2))."""
    return (np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
            + np.log1p(np.exp(-np.abs(a + b))) - np.log1p(np.exp(-np.abs(a - b))))


def softplus_neg(x):
    """ln(1 + exp(-x)), stable."""
    return np.logaddexp(0.0, -x)


class SCList:
    """SC list decoder; L = 1 is plain SC.

    The recursion carries LLR arrays of shape (paths, m). Whenever a leaf
    duplicates or prunes paths it returns a survivor index vector; each
    ancestor reindexes the state it holds (its upper-half LLRs and the
    left partial sums) by that vector, so no path ever copies a full
    decoder state.
    """

    def __init__(self, N, info, L=1, crc=None):
        self.N, self.L, self.crc = N, L, crc
        self.frozen = np.ones(N, dtype=bool)
        self.frozen[info] = False
        self.info = np.asarray(info)

    def _leaf(self, llr, i):
        # llr has shape (P,), one per current path
        if self.frozen[i]:
            self.pm = self.pm + softplus_neg(llr)
            self.u[:, i] = 0
            return np.zeros((llr.size, 1), dtype=np.uint8), np.arange(llr.size)
        P = llr.size
        pm2 = np.concatenate([self.pm + softplus_neg(llr),      # u = 0
                              self.pm + softplus_neg(-llr)])    # u = 1
        keep = np.argsort(pm2, kind="stable")[:min(self.L, 2 * P)]
        parent = keep % P
        bit = (keep >= P).astype(np.uint8)
        self.pm = pm2[keep]
        self.u = self.u[parent]
        self.u[:, i] = bit
        return bit[:, None], parent

    def _node(self, llr, start):
        m = llr.shape[1]
        if m == 1:
            return self._leaf(llr[:, 0], start)
        h = m // 2
        a, b = llr[:, :h], llr[:, h:]
        va, p1 = self._node(f_llr(a, b), start)
        a, b = a[p1], b[p1]
        vb, p2 = self._node(b + (1.0 - 2.0 * va) * a, start + h)
        va = va[p2]
        return np.concatenate([va ^ vb, vb], axis=1), p1[p2]

    def decode(self, llr, return_list=False):
        """Return the decoded u (length N). With a CRC the best path that
        passes the check is taken; if none passes, the best path."""
        self.pm = np.zeros(1)
        self.u = np.zeros((1, self.N), dtype=np.uint8)
        self._node(np.asarray(llr, dtype=float)[None, :], 0)
        order = np.argsort(self.pm, kind="stable")
        pick = order[0]
        if self.crc is not None:
            for j in order:
                if self.crc.check(self.u[j, self.info]):
                    pick = j
                    break
        if return_list:
            return self.u[pick].copy(), self.u[order], self.pm[order]
        return self.u[pick].copy()


def path_metric(u, llr):
    """-ln P(u | y) + const evaluated by running SC with u forced (genie)."""
    N = len(u)
    pm = 0.0

    def node(l, start):
        nonlocal pm
        m = l.size
        if m == 1:
            pm += float(softplus_neg((1 - 2 * int(u[start])) * l[0]))
            return np.array([u[start]], dtype=np.uint8)
        h = m // 2
        a, b = l[:h], l[h:]
        va = node(f_llr(a, b), start)
        vb = node(b + (1.0 - 2.0 * va) * a, start + h)
        return np.concatenate([va ^ vb, vb])

    node(np.asarray(llr, dtype=float), 0)
    return pm


def genie_bit_llrs(u, llr):
    """Synthetic-channel LLRs seen by SC when all earlier bits are correct."""
    out = np.empty(len(u))

    def node(l, start):
        m = l.size
        if m == 1:
            out[start] = l[0]
            return np.array([u[start]], dtype=np.uint8)
        h = m // 2
        a, b = l[:h], l[h:]
        va = node(f_llr(a, b), start)
        vb = node(b + (1.0 - 2.0 * va) * a, start + h)
        return np.concatenate([va ^ vb, vb])

    node(np.asarray(llr, dtype=float), 0)
    return out


# ------------------------------------------------- finite-length benchmark

def biawgn_capacity_dispersion(snr_lin):
    """Capacity C (bits) and dispersion V (bits^2) of BPSK on AWGN at
    Es/N0 = snr_lin, via the information density i = 1 - log2(1 + e^{-L})
    with L ~ N(4 Es/N0, 8 Es/N0) the LLR given s = +1."""
    from scipy.integrate import quad
    mu = 4 * snr_lin
    sd = np.sqrt(8 * snr_lin)
    i = lambda l: 1 - np.logaddexp(0, -l) / np.log(2)
    pdf = lambda l: norm.pdf(l, mu, sd)
    lo, hi = mu - 12 * sd, mu + 12 * sd
    C = quad(lambda l: i(l) * pdf(l), lo, hi, limit=400)[0]
    M2 = quad(lambda l: i(l) ** 2 * pdf(l), lo, hi, limit=400)[0]
    return C, M2 - C * C


def normal_approx_bler(n, k, esn0_db):
    """Polyanskiy-Poor-Verdu normal approximation with the 1/2 log2 n term."""
    C, V = biawgn_capacity_dispersion(10 ** (esn0_db / 10))
    return norm.sf((n * C - k + 0.5 * np.log2(n)) / np.sqrt(n * V))
