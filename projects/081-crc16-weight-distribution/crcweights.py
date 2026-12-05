# Astron Built this AP
# Project 081 | Telemetry framing / CRC | CRC-16 weight distribution and undetected-error probability
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
"""
Error-detection performance of a 16-bit CRC on a frame of n bits.

A frame protected by a CRC with generator g(x) of degree r is a codeword of
a shortened cyclic [n, n-r] code. An error pattern e(x) slips through
exactly when g(x) divides e(x), i.e. when e itself is a codeword, so
everything about undetected errors on a binary symmetric channel follows
from the weight distribution A_0..A_n of that code:

    Pud(p) = sum_{i>=1} A_i p^i (1-p)^(n-i)

A_i is out of reach by enumeration (2^(n-r) codewords), but the dual code
has only 2^r = 65536 words. Its generator matrix is the parity-check matrix
H, whose column for the bit sent at exponent j is h_j = x^j mod g(x). For a
dual word indexed by u in GF(2)^16 the weight is

    w(u) = #{ j : parity(u & h_j) = 1 } = (n - W(u)) / 2,
    W(u) = sum_c m(c) (-1)^popcount(u & c)

with m(c) the multiplicity of column value c. W is the Walsh-Hadamard
transform of the column histogram, so the whole dual distribution B_w costs
16 * 2^16 operations whatever n is. MacWilliams then gives A exactly:

    A_i = 2^-r sum_w B_w K_i(w; n)
    K_i(w; n) = sum_j (-1)^j C(w, j) C(n - w, i - j)       (Krawtchouk)

and Pud directly from the dual:

    Pud(p) = 2^-r sum_w B_w (1 - 2p)^w - (1 - p)^n

which cancels badly at small p, so it is evaluated in 90-digit decimal.
"""
from decimal import Decimal, getcontext
from math import comb

import numpy as np

R = 16
MASK = (1 << R) - 1


# --------------------------------------------------------------------------
# The CRC itself (MSB first, no reflection, no final XOR: CCSDS FECF style)

def crc16_bits(bits, poly, init=0xFFFF):
    """Shift-register CRC over a sequence of 0/1 bits."""
    reg = init
    for b in bits:
        fb = ((reg >> 15) & 1) ^ (int(b) & 1)
        reg = (reg << 1) & MASK
        if fb:
            reg ^= poly
    return reg


def crc16_bytes(data, poly, init=0xFFFF):
    bits = [(byte >> (7 - k)) & 1 for byte in data for k in range(8)]
    return crc16_bits(bits, poly, init)


# --------------------------------------------------------------------------
# GF(2) polynomial helpers on Python ints (bit k = coefficient of x^k)

def full_poly(poly):
    """Generator with its implicit x^16 term."""
    return (1 << R) | poly


def pmod(a, m):
    dm = m.bit_length() - 1
    while a and a.bit_length() - 1 >= dm:
        a ^= m << (a.bit_length() - 1 - dm)
    return a


def pmulmod(a, b, m):
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a = pmod(a << 1, m)
    return pmod(out, m)


def ppowmod(base, e, m):
    out, base = 1, pmod(base, m)
    while e:
        if e & 1:
            out = pmulmod(out, base, m)
        base = pmulmod(base, base, m)
        e >>= 1
    return out


def pdivmod(a, b):
    q, db = 0, b.bit_length() - 1
    while a and a.bit_length() - 1 >= db:
        s = a.bit_length() - 1 - db
        q ^= 1 << s
        a ^= b << s
    return q, a


def poly_order(p):
    """Smallest e > 0 with x^e = 1 mod p (p(0) = 1). Brute force, fine for deg <= 16."""
    x, e = pmod(2, p), 1
    while x != 1:
        x = pmod(x << 1, p)
        e += 1
    return e


# --------------------------------------------------------------------------
# Parity-check columns and syndromes

def columns(poly, n):
    """h_t = x^(n-1-t) mod g for bit t = 0..n-1 in transmission order."""
    g = full_poly(poly)
    out = np.empty(n, dtype=np.int64)
    h = 1
    for j in range(n):
        out[n - 1 - j] = h
        h <<= 1
        if h >> R:
            h ^= g
    return out


def syndrome(err_positions, cols):
    s = 0
    for t in err_positions:
        s ^= int(cols[t])
    return s


# --------------------------------------------------------------------------
# Weight distributions

def fwht(a):
    """Unnormalized Walsh-Hadamard transform of a length-2^k integer array."""
    a = np.array(a, dtype=np.int64)
    h = 1
    while h < a.size:
        a = a.reshape(-1, 2, h)
        a = np.concatenate([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1)
        h *= 2
    return a.reshape(-1)


def dual_distribution(poly, n):
    """B_w as a dict {weight: count} for the dual of the length-n CRC code."""
    m = np.bincount(columns(poly, n), minlength=1 << R)
    w = (n - fwht(m)) // 2
    ws, counts = np.unique(w, return_counts=True)
    return {int(a): int(b) for a, b in zip(ws, counts)}


def krawtchouk(i, w, n):
    return sum((-1) ** j * comb(w, j) * comb(n - w, i - j) for j in range(i + 1))


def weight_distribution(poly, n, imax, B=None):
    """Exact A_0..A_imax by MacWilliams (Python ints, so no overflow)."""
    if B is None:
        B = dual_distribution(poly, n)
    A = []
    for i in range(imax + 1):
        s = sum(cnt * krawtchouk(i, w, n) for w, cnt in B.items())
        q, rem = divmod(s, 1 << R)
        assert rem == 0, "MacWilliams sum not divisible by 2^r"
        A.append(q)
    return A


def hamming_distance(A):
    """First nonzero weight > 0 in A, or None if all checked weights are 0."""
    for i in range(1, len(A)):
        if A[i]:
            return i
    return None


def count_weight2(cols):
    """A_2: pairs of equal columns."""
    _, c = np.unique(cols, return_counts=True)
    return int(sum(k * (k - 1) // 2 for k in c))


def count_weight3_4(cols):
    """
    Independent A_3 and A_4 when all columns are distinct (A_2 = 0).

    Bucket the n(n-1)/2 pairwise XORs. A weight-4 codeword {a,b,c,d} shows
    up as three equal-XOR pairings, and two pairs sharing a member cannot
    collide when columns are distinct, so A_4 = sum C(N_s, 2) / 3. A
    weight-3 codeword is a pair whose XOR equals a third column, counted
    once per member, so A_3 = sum_c N_c / 3.
    """
    cols = np.asarray(cols, dtype=np.int64)
    n = cols.size
    N = np.zeros(1 << R, dtype=np.int64)
    for i in range(n - 1):
        N += np.bincount(cols[i] ^ cols[i + 1:], minlength=1 << R)
    a4 = int(np.sum(N * (N - 1) // 2))
    a3 = int(np.sum(N[cols]))
    assert a4 % 3 == 0 and a3 % 3 == 0
    return a3 // 3, a4 // 3


# --------------------------------------------------------------------------
# Undetected-error probability

getcontext().prec = 90


def pud_dual(B, n, p, exact=False):
    """Pud(p) from the dual distribution in 90-digit decimal (Decimal if exact)."""
    p = Decimal(repr(float(p))) if not isinstance(p, Decimal) else p
    x = 1 - 2 * p
    s = sum(Decimal(cnt) * (x ** w if w else Decimal(1)) for w, cnt in B.items())
    out = s / Decimal(1 << R) - (1 - p) ** n
    return out if exact else float(out)


def pud_series(A, n, p):
    """Truncated sum over the low weights in A (valid when p n << 1)."""
    return sum(A[i] * p ** i * (1 - p) ** (n - i) for i in range(1, len(A)))


def p_frame_error(n, p):
    return -np.expm1(n * np.log1p(-p))
