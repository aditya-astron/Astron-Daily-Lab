# Astron Built this AP
# Project 081 | Telemetry framing / CRC | CRC-16 weight distribution and undetected-error probability
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
"""Verification of the CRC, the dual/MacWilliams machinery and Pud. Run: pytest -q"""
import random

import numpy as np
import pytest

from crcweights import (R, columns, count_weight2, count_weight3_4, crc16_bits,
                        crc16_bytes, dual_distribution, full_poly,
                        hamming_distance, pdivmod, pmulmod, poly_order,
                        ppowmod, pud_dual, pud_series, weight_distribution)

CHECK = b"123456789"


def test_catalogue_check_values():
    # Reveng catalogue: IBM-3740 (CCSDS), UMTS, CDMA2000, EN-13757 (xorout FFFF)
    assert crc16_bytes(CHECK, 0x1021, 0xFFFF) == 0x29B1
    assert crc16_bytes(CHECK, 0x8005, 0x0000) == 0xFEE8
    assert crc16_bytes(CHECK, 0xC867, 0xFFFF) == 0x4C06
    assert crc16_bytes(CHECK, 0x3D65, 0x0000) ^ 0xFFFF == 0xC2B7


def test_appended_fecf_leaves_zero_residue():
    rng = random.Random(1)
    bits = [rng.randrange(2) for _ in range(200)]
    fecf = crc16_bits(bits, 0x1021)
    word = bits + [(fecf >> (15 - i)) & 1 for i in range(16)]
    assert crc16_bits(word, 0x1021) == 0


@pytest.mark.parametrize("poly", [0x1021, 0x8005, 0xC867])
def test_detection_depends_only_on_error_pattern(poly):
    """With a nonzero preset the CRC is affine; the change it sees is the
    zero-preset CRC of e, which is x^16 * (e mod g): zero iff g | e."""
    rng = random.Random(poly)
    n = 120
    cols = columns(poly, n)
    g = full_poly(poly)
    x16 = 1 << 16
    for _ in range(50):
        m = [rng.randrange(2) for _ in range(n)]
        e = [1 if rng.random() < 0.05 else 0 for _ in range(n)]
        me = [a ^ b for a, b in zip(m, e)]
        delta = crc16_bits(me, poly) ^ crc16_bits(m, poly)
        syn = 0
        for t, b in enumerate(e):
            if b:
                syn ^= int(cols[t])
        assert delta == crc16_bits(e, poly, init=0)
        assert delta == pmulmod(syn, x16, g)


def test_columns_are_powers_of_x():
    g = full_poly(0x1021)
    n = 700
    cols = columns(0x1021, n)
    for t in (0, 1, 333, n - 17, n - 16, n - 1):
        assert cols[t] == ppowmod(2, n - 1 - t, g)


def test_ccitt_structure_and_period():
    g = full_poly(0x1021)
    q, rem = pdivmod(g, 0b11)
    assert rem == 0
    order = 2 ** 15 - 1                      # 7 * 31 * 151
    assert ppowmod(2, order, q) == 1
    for p in (7, 31, 151):
        assert ppowmod(2, order // p, q) != 1   # primitive
    # HD 4 holds up to n = 32767 (k = 32751); one more bit and x^32767 + 1 is a codeword
    assert count_weight2(columns(0x1021, 32767)) == 0
    assert count_weight2(columns(0x1021, 32768)) == 1


def test_dnp_hd6_to_135_bits():
    q, rem = pdivmod(full_poly(0x3D65), 0b11)
    assert rem == 0 and poly_order(q) == 151
    assert hamming_distance(weight_distribution(0x3D65, 135 + R, 6)) == 6
    assert hamming_distance(weight_distribution(0x3D65, 136 + R, 6)) == 2


def brute_force_spectrum(poly, k):
    n = k + R
    hist = [0] * (n + 1)
    for m in range(1 << k):
        bits = [(m >> (k - 1 - i)) & 1 for i in range(k)]
        f = crc16_bits(bits, poly, init=0)
        hist[sum(bits) + bin(f).count("1")] += 1
    return hist


@pytest.mark.parametrize("poly", [0x1021, 0x8005, 0xC867, 0x3D65])
def test_macwilliams_matches_enumeration(poly):
    k = 9
    n = k + R
    A = weight_distribution(poly, n, n)
    assert A == brute_force_spectrum(poly, k)
    assert sum(A) == 2 ** k and A[0] == 1


@pytest.mark.parametrize("poly", [0x1021, 0xC867])
def test_pair_counting_matches(poly):
    n = 300
    cols = columns(poly, n)
    a3, a4 = count_weight3_4(cols)
    A = weight_distribution(poly, n, 4)
    assert (count_weight2(cols), a3, a4) == tuple(A[2:5])


def test_dual_distribution_totals():
    B = dual_distribution(0x1021, 1000)
    assert sum(B.values()) == 2 ** R and B[0] == 1
    # (x+1) | g puts the all-ones word in the dual: weight n appears once
    assert B[1000] == 1


@pytest.mark.parametrize("n", [64, 512, 8192])
def test_pud_at_half_and_low_ber(n):
    B = dual_distribution(0x1021, n)
    assert pud_dual(B, n, 0.5) == pytest.approx(2.0 ** -R - 2.0 ** -n, rel=1e-14)
    A = weight_distribution(0x1021, n, 8, B)
    for p in (1e-8, 1e-6):
        assert pud_series(A, n, p) == pytest.approx(pud_dual(B, n, p), rel=1e-9)


def test_burst_detection():
    n = 400
    cols = columns(0x1021, n)
    off = 150
    for b, expect in ((16, 0), (17, 1), (18, 1)):
        hits = 0
        for inner in range(1 << (b - 2)):
            s = int(cols[off]) ^ int(cols[off + b - 1])
            for j in range(b - 2):
                if (inner >> j) & 1:
                    s ^= int(cols[off + 1 + j])
            hits += s == 0
        assert hits == expect      # none; 2^15 patterns * 2^-15; 2^16 patterns * 2^-16
