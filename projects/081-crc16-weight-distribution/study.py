# Astron Built this AP
# Project 081 | Telemetry framing / CRC | CRC-16 weight distribution and undetected-error probability
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
"""
How good is the CCSDS CRC-16 FECF, and how does it compare with other
16-bit generators, for frames from 64 octets up to the 1024-octet TC limit?

Every number below comes from the exact weight distribution of the
shortened code (dual enumeration + MacWilliams), cross-checked by brute
force, pair counting, Monte Carlo and burst enumeration.
"""
import time
from math import comb

import numpy as np

from crcweights import (R, columns, count_weight2, count_weight3_4, crc16_bits,
                        dual_distribution, full_poly, hamming_distance,
                        p_frame_error, pdivmod, poly_order, pud_dual,
                        pud_series, weight_distribution)

POLYS = [
    (0x1021, "CCITT (CCSDS FECF)"),
    (0x8005, "IBM / ANSI"),
    (0xC867, "CDMA2000"),
    (0x3D65, "DNP / EN-13757"),
]
LENGTHS = [("64-octet frame", 64 * 8), ("1024-octet TC frame", 1024 * 8)]
BERS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]


def factor_note(poly):
    g = full_poly(poly)
    q, rem = pdivmod(g, 0b11)
    if rem == 0:
        return f"(x+1) * q(x), ord q = {poly_order(q)}", poly_order(q)
    return f"no (x+1) factor, ord g = {poly_order(g)}", poly_order(g)


def hd_at(poly, n, imax=6):
    A = weight_distribution(poly, n, imax)
    hd = hamming_distance(A)
    return hd if hd is not None else imax + 1


def max_data_bits(poly, d, n_hi=65535 + R):
    """Largest data length k = n - 16 with HD >= d (HD is non-increasing in n)."""
    lo, hi = R + 1, n_hi
    if hd_at(poly, lo) < d:
        return 0
    if hd_at(poly, hi) >= d:
        return hi - R
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if hd_at(poly, mid) >= d:
            lo = mid
        else:
            hi = mid
    return lo - R


def section(title):
    print()
    print(title)
    print("-" * len(title))


def main():
    t0 = time.time()

    section("1. Generators: factorization, period and HD profile (data bits k)")
    print(f"{'poly':>6}  {'name':<20} {'structure':<34} {'HD>=3':>7} {'HD>=4':>7} {'HD>=5':>7} {'HD>=6':>7}")
    for poly, name in POLYS:
        note, _ = factor_note(poly)
        ks = [max_data_bits(poly, d) for d in (3, 4, 5, 6)]
        print(f"0x{poly:04X}  {name:<20} {note:<34} " + " ".join(f"{k:>7}" for k in ks))

    spectra = {}
    for label, n in LENGTHS:
        section(f"2. Low-weight spectrum, {label} (n = {n} bits incl. FECF)")
        print(f"{'poly':>6}  {'HD':>3}  {'A_2':>8} {'A_3':>10} {'A_4':>12} {'A_5':>14} {'A_6':>18}   A_4/C(n,4)*2^16")
        for poly, _ in POLYS:
            B = dual_distribution(poly, n)
            A = weight_distribution(poly, n, 8, B)
            spectra[(poly, n)] = (A, B)
            ratio = A[4] / comb(n, 4) * 2 ** R
            print(f"0x{poly:04X}  {hamming_distance(A):>3}  {A[2]:>8} {A[3]:>10} {A[4]:>12} {A[5]:>14} {A[6]:>18}   {ratio:.3f}")

    for label, n in LENGTHS:
        section(f"3. Undetected-error probability Pud on a BSC, {label}")
        print(f"{'BER':>8}  {'P(frame err)':>12}  " + "  ".join(f"0x{p:04X}".rjust(10) for p, _ in POLYS))
        for ber in BERS:
            row = [pud_dual(spectra[(p, n)][1], n, ber) for p, _ in POLYS]
            print(f"{ber:>8.0e}  {p_frame_error(n, ber):>12.3e}  " + "  ".join(f"{v:>10.3e}" for v in row))
        print(f"{'0.5':>8}  {p_frame_error(n, 0.5):>12.3e}  " + "  ".join(
            f"{pud_dual(spectra[(p, n)][1], n, 0.5):>10.3e}" for p, _ in POLYS))
        print(f"  2^-16 = {2.0 ** -R:.3e}")

    section("4. Properness: is Pud(p) <= Pud(1/2) = 2^-16 - 2^-n for every p <= 1/2?")
    grid = np.concatenate([np.logspace(-8, -1, 141), np.linspace(0.1, 0.5, 81)[:-1]])
    print(f"{'poly':>6}  {'n':>5}  {'max Pud':>10}  {'at p':>9}  {'max excess over Pud(1/2)':>26}  proper")
    for label, n in LENGTHS:
        for poly, _ in POLYS:
            B = spectra[(poly, n)][1]
            half = pud_dual(B, n, 0.5, exact=True)
            vals = [pud_dual(B, n, p, exact=True) for p in grid]
            j = max(range(len(vals)), key=lambda k: vals[k])
            excess = float((vals[j] - half) / half)
            print(f"0x{poly:04X}  {n:>5}  {float(vals[j]):>10.4e}  {grid[j]:>9.2e}  {excess:>+26.3e}  "
                  f"{'yes' if excess <= 0 else 'NO'}")

    section("5. Cross-checks")
    # (a) brute force: all 2^10 codewords of a 26-bit CCITT code
    n_small, k_small = 26, 10
    hist = np.zeros(n_small + 1, dtype=np.int64)
    for m in range(1 << k_small):
        bits = [(m >> (k_small - 1 - i)) & 1 for i in range(k_small)]
        fecf = crc16_bits(bits, 0x1021, init=0)
        word = bits + [(fecf >> (15 - i)) & 1 for i in range(16)]
        hist[sum(word)] += 1
    A_mw = weight_distribution(0x1021, n_small, n_small)
    print(f"(a) n=26 CCITT, brute force vs MacWilliams, all 27 weights equal: {list(hist) == A_mw}")
    print(f"    A = {A_mw[:12]} ...")

    # (b) pair counting at the 64-octet length
    n = 512
    for poly, _ in POLYS[:3]:
        cols = columns(poly, n)
        a2 = count_weight2(cols)
        a3, a4 = count_weight3_4(cols) if a2 == 0 else (None, None)
        A = spectra[(poly, n)][0]
        print(f"(b) 0x{poly:04X} n=512 pair counting A2,A3,A4 = {a2}, {a3}, {a4}  "
              f"MacWilliams = {A[2]}, {A[3]}, {A[4]}")

    # (c) series vs exact at low BER, 1024-octet CCITT
    n = 8192
    A, B = spectra[(0x1021, n)]
    for ber in (1e-7, 1e-5):
        ex, se = pud_dual(B, n, ber), pud_series(A, n, ber)
        print(f"(c) 0x1021 n=8192 BER {ber:.0e}: exact {ex:.6e}  sum A_i p^i(1-p)^(n-i), i<=8: {se:.6e}")

    # (d) Monte Carlo on a short frame at a BER high enough to see escapes
    rng = np.random.default_rng(81)
    n, ber, trials = 48, 0.08, 4_000_000
    for poly in (0x1021, 0x8005):
        cols = columns(poly, n)
        colbits = ((cols[:, None] >> np.arange(R)) & 1).astype(np.int32)
        undetected = 0
        for _ in range(trials // 200_000):
            E = (rng.random((200_000, n)) < ber).astype(np.int32)
            s = (E @ colbits) & 1
            undetected += int(np.sum(~s.any(axis=1) & E.any(axis=1)))
        exact = pud_dual(dual_distribution(poly, n), n, ber)
        sigma = np.sqrt(exact * trials) / trials
        print(f"(d) 0x{poly:04X} n=48 BER {ber}: MC {undetected / trials:.4e} ({undetected} of {trials})  "
              f"exact {exact:.4e}  z = {(undetected / trials - exact) / sigma:+.2f}")

    # (e) burst errors: every pattern of length b at one interior offset
    n = 8192
    cols = columns(0x1021, n)
    off = 3000
    for b in (16, 17, 18, 19):
        inner = np.arange(1 << (b - 2), dtype=np.int64)
        s = int(cols[off]) ^ int(cols[off + b - 1]) ^ np.zeros_like(inner)
        for j in range(b - 2):
            s ^= np.where((inner >> j) & 1, cols[off + 1 + j], 0)
        frac = np.count_nonzero(s == 0) / inner.size
        expect = 0.0 if b <= 16 else (2.0 ** -15 if b == 17 else 2.0 ** -16)
        print(f"(e) 0x1021 bursts of length {b}: undetected fraction {frac:.4e}  theory {expect:.4e}")

    print(f"\nrun time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
