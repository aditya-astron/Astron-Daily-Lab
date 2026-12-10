# Astron Built this AP
# Project 092 | Navigation / RF ranging | PN ranging code acquisition: component correlation, M-ary error and CRT range resolution
# Author: Aditya (aditya-astron)
# Date: 2026-12-10 IST
"""Verification for the PN ranging acquisition model. Run: python3 -m pytest -q"""
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from pnrange import (LENGTHS, PERIOD, acquisition_failure, components, composite,
                     crt, exact_component_correlation, independent_model_correlation,
                     mary_error, periodic_autocorr, required_prn0_T,
                     simulate_acquisition)


def test_period_and_coprime():
    assert PERIOD == 1_009_470
    assert all(np.gcd(a, b) == 1 for i, a in enumerate(LENGTHS) for b in LENGTHS[i + 1:])


def test_two_level_autocorrelation():
    for c in components():
        L = len(c)
        A = periodic_autocorr(c)
        assert A[0] == 1
        assert set(A[1:]) == {Fraction(-1, L) if L > 2 else Fraction(-1)}


def test_msequence_is_maximal():
    c = components()[3]
    # every nonzero 4-bit window appears once in one period
    bits = (1 - c) // 2
    windows = {tuple(np.roll(bits, -i)[:4]) for i in range(15)}
    assert len(windows) == 15 and (0, 0, 0, 0) not in windows


@pytest.mark.parametrize("v", [2, 4])
def test_exact_correlation_matches_full_period_sum(v):
    comps = components()
    R = exact_component_correlation(v, comps)
    s = composite(v, comps=comps).astype(np.int64)
    n = np.arange(PERIOD, dtype=np.int64)
    for k, c in enumerate(comps):
        L = len(c)
        z = np.bincount(n % L, weights=s, minlength=L)
        direct = [Fraction(int(round(np.dot(z, np.roll(c, -j)))), PERIOD) for j in range(L)]
        assert direct == R[k]
        assert len(set(R[k][1:])) == 1  # all off-peak lags equal


def test_fair_coin_values_by_hand():
    # v=2: C1 loses only if the five unit terms sum to -3 or -5: 6/32 -> R1 = 20/32
    # v=4: C1 loses only if all five are -1: 1/32 -> R1 = 30/32; Ck decides only
    # when the other four are all opposite C1: 2/32 -> 1/16
    assert independent_model_correlation(2)[0] == Fraction(5, 8)
    assert independent_model_correlation(4)[0] == Fraction(15, 16)
    assert independent_model_correlation(4)[1] == Fraction(1, 16)
    assert independent_model_correlation(2)[1] == Fraction(1, 4)


def test_mary_error_limits():
    assert mary_error(0.0, 7) == pytest.approx(6 / 7, rel=1e-9)
    assert mary_error(1.3, 2) == pytest.approx(stats.norm.sf(1.3 / np.sqrt(2)), rel=1e-12)
    # union bound becomes tight at high SNR
    pe = mary_error(8.0, 23)
    assert pe == pytest.approx(22 * stats.norm.sf(8 / np.sqrt(2)), rel=1e-2)


def test_mary_error_vs_correlated_gaussian_mc():
    rng = np.random.default_rng(5)
    M, a, d = 11, -1 / 11, 2.5
    cov = (1 - a) * np.eye(M) + a
    mean = np.zeros(M)
    mean[0] = d * np.sqrt(1 - a)
    y = rng.multivariate_normal(mean, cov, size=200_000)
    p = np.mean(y.argmax(axis=1) != 0)
    pe = mary_error(d, M)
    assert abs(p - pe) < 4 * np.sqrt(pe * (1 - pe) / 200_000)


def test_crt_roundtrip():
    rng = np.random.default_rng(3)
    for t in rng.integers(PERIOD, size=500):
        assert crt([int(t) % L for L in LENGTHS]) == t


def test_required_energy_hits_target():
    for v in (2, 4):
        x = required_prn0_T(1e-3, v)
        assert acquisition_failure(x, v)[1] == pytest.approx(1e-3, rel=1e-6)


def test_chip_level_monte_carlo_small():
    rng = np.random.default_rng(11)
    x = 10 ** (20 / 10)
    pe, pfail = acquisition_failure(x, 2)
    trials = 300
    errs, rerr = simulate_acquisition(2, x, trials, rng)
    assert abs(rerr / trials - pfail) < 4 * np.sqrt(pfail * (1 - pfail) / trials)
