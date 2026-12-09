# Astron Built this AP
# Project 090 | Navigation | Strapdown coning compensation: algorithm design, drift error and update-rate sizing
# Author: Aditya (aditya-astron)
# Date: 2026-12-09 IST
from fractions import Fraction as F

import mpmath as mp
import numpy as np
import pytest

from coning import (MILLER, IGNAGNI_1PLUS1, design_lag_weights, drift_coefficient,
                    leading_error, lag_sums, lag_pairs, drift_error, simulate,
                    coning_quat, coning_rate, increment, trapezoid_gain,
                    _qmul, _qconj, _q_to_rv)

W = 2 * np.pi


def test_classic_coefficients():
    assert design_lag_weights(2)[0] == [F(2, 3)]
    # Ignagni's 3-sample 27/40 on dth2 x (dth3 - dth1) is lag-1 sum 27/20
    assert design_lag_weights(3)[0] == [F(27, 20), F(9, 20)]
    assert design_lag_weights(4)[0] == [F(214, 105), F(92, 105), F(54, 105)]
    assert design_lag_weights(1, 1)[0] == [F(1, 12)]


@pytest.mark.parametrize("n, denom", [(2, 960), (3, 204120), (4, 82575360)])
def test_drift_in_terms_of_update_interval(n, denom):
    # eps = alpha^2 W (W T)^(2n) / denom, T = n h
    D, q = drift_coefficient(n)
    assert q == 2 * n
    assert -D / n ** q == F(1, denom)


def test_miller_forms_reduce_to_expected_orders():
    assert lag_sums(MILLER[2]) == [F(2, 3)]
    assert leading_error(lag_sums(MILLER[3]), 3) == (F(3, 80), 5)   # no better than 2-sample order
    assert leading_error(lag_sums(MILLER[4]), 4) == (F(8, 189), 7)  # 3-sample order
    for n in (2, 3, 4, 5):
        K, c, p = design_lag_weights(n)
        assert leading_error(K, n) == (c, p)


def test_one_plus_one_equals_two_sample_for_all_lambda():
    lam = np.linspace(0.1, 2.5, 50)
    a = drift_error(MILLER[2], 2, 0.01, W, lam / W)
    b = drift_error(IGNAGNI_1PLUS1, 1, 0.01, W, lam / W)
    assert np.allclose(a, b, rtol=1e-9, atol=0)


def test_rate_is_quaternion_derivative():
    with mp.workdps(30):
        al, Om, t = mp.mpf("0.3"), mp.mpf("2.1"), mp.mpf("0.77")
        q = coning_quat(t, al, Om)
        qd = [mp.diff(lambda x, k=k: coning_quat(x, al, Om)[k], t) for k in range(4)]
        w = _qmul(_qconj(q), tuple(qd))
        for k, wk in enumerate(coning_rate(t, al, Om)):
            assert abs(2 * w[k + 1] - wk) < mp.mpf(10) ** -25
        assert abs(w[0]) < mp.mpf(10) ** -25


def test_increment_matches_quadrature():
    with mp.workdps(30):
        al, Om = mp.mpf("0.2"), mp.mpf("3.0")
        d = increment(mp.mpf("0.1"), mp.mpf("0.45"), al, Om)
        for k in range(3):
            ref = mp.quad(lambda t: coning_rate(t, al, Om)[k], [mp.mpf("0.1"), mp.mpf("0.45")])
            assert abs(d[k] - ref) < mp.mpf(10) ** -25


def test_truth_correction_to_order_alpha2():
    # phi_x(true) = -W T (1 - cos a) + sin^2 a (W T - sin W T) / 2 + O(a^4)
    with mp.workdps(40):
        Om, T = mp.mpf(1), mp.mpf("0.9")
        for al in (mp.mpf("1e-3"), mp.mpf("2e-3")):
            ex = _q_to_rv(_qmul(_qconj(coning_quat(0, al, Om)), coning_quat(T, al, Om)))[0]
            th = Om * T
            approx = -th * (1 - mp.cos(al)) + mp.sin(al) ** 2 * (th - mp.sin(th)) / 2
            assert abs(ex - approx) < 0.1 * al ** 4


def test_trapezoid_gain():
    lam = 0.7
    with mp.workdps(30):
        al, Om, h = mp.mpf("0.1"), mp.mpf(1), mp.mpf(lam)
        ex = increment(0, h, al, Om)
        tr = increment(0, h, al, Om, "trapezoid")
        ratio = mp.sqrt(tr[1] ** 2 + tr[2] ** 2) / mp.sqrt(ex[1] ** 2 + ex[2] ** 2)
        assert abs(float(ratio) - float(trapezoid_gain(lam))) < 1e-14


ALGS = [(MILLER[2], 2), (MILLER[3], 3), (MILLER[4], 4), (IGNAGNI_1PLUS1, 1),
        (lag_pairs(design_lag_weights(3)[0], 3), 3),
        ({(1 - l, 1): k for l, k in enumerate(design_lag_weights(1, 2)[0], 1)}, 1)]


@pytest.mark.parametrize("pairs, n", ALGS)
@pytest.mark.parametrize("gyro", ["integrating", "trapezoid"])
def test_simulation_matches_theory(pairs, n, gyro):
    al = 1e-4
    s, h = simulate(pairs, n, al, W, 12 // n, 2, gyro=gyro)
    p = drift_error(pairs, n, W * np.sin(al), W, h, gyro)
    assert s / p == pytest.approx(1.0, abs=1e-5)


def test_alpha4_residual_scales_as_alpha4():
    pairs = lag_pairs(design_lag_weights(3)[0], 3)
    r = []
    for al in (0.01, 0.02):
        s, h = simulate(pairs, 3, al, W, 4, 2)
        r.append((s - drift_error(pairs, 3, W * np.sin(al), W, h)) / al ** 4)
    assert r[1] / r[0] == pytest.approx(1.0, abs=5e-3)


def test_series_limit_of_exact_drift():
    # exact error -> leading term as lambda -> 0 (lambda kept large enough
    # that corr - truth is not lost to double-precision cancellation)
    for n, lam in ((2, 0.05), (3, 0.05), (4, 0.1)):
        K, c, p = design_lag_weights(n)
        e = drift_error(lag_pairs(K, n), n, 1e-3 * W, W, lam / W)
        lead = float(c) / n * 1e-6 * W * lam ** (p - 1)
        assert e / lead == pytest.approx(1.0, abs=1e-2)


def test_trapezoid_floor_is_lambda_squared():
    # any coning algorithm fed trapezoid increments drifts at -a^2 W lam^2 / 12
    K = design_lag_weights(4)[0]
    for lam in (0.02, 0.01):
        e = drift_error(lag_pairs(K, 4), 4, 1e-3 * W, W, lam / W, "trapezoid")
        assert e / (-1e-6 * W * lam ** 2 / 12) == pytest.approx(1.0, abs=1e-3)
