# Astron Built this AP
# Project 089 | Embedded firmware / Signal processing | Fixed-point elliptic IIR cascade for a 16-bit MCU
# Author: Aditya (aditya-astron)
# Date: 2026-12-08 IST
import numpy as np
import pytest
from scipy import signal

import iir_fixed as fx

SOS = fx.design()
BEST = [1, 3, 0, 2]


@pytest.fixture(scope="module")
def shipped():
    s = fx.scale(SOS[BEST], "linf")
    f = fx.coef_frac_bits(s)
    si, sq = fx.quantize(s, f)
    return f, si, sq


def test_design_meets_spec_in_float():
    assert SOS.shape == (4, 6)
    ripple, atten, rmax = fx.spec_metrics(SOS)
    assert ripple <= fx.RP_DB + 1e-6
    assert atten >= fx.RS_DB - 1e-6
    assert rmax < 1


@pytest.mark.parametrize("k", range(4))
def test_allpole_norm_three_ways(k):
    a = SOS[k, 3:]
    one = np.array([1.0, 0, 0])
    cf = fx.l2sq_allpole_closed_form(a[1], a[2])
    ly = fx.l2sq([(one, a)])
    h = fx.impulse([(one, a)], 40000)
    assert ly == pytest.approx(cf, rel=1e-9)
    assert (h ** 2).sum() == pytest.approx(cf, rel=1e-9)


def test_cascade_state_space_matches_sosfilt():
    secs = fx.as_sections(SOS)
    A, B, C, D = fx.cascade_ss(secs)
    n = 400
    h_ss = np.empty(n)
    x = np.zeros((A.shape[0], 1))
    for i in range(n):
        u = 1.0 if i == 0 else 0.0
        h_ss[i] = (C @ x + D * u)[0, 0]
        x = A @ x + B * u
    h = fx.impulse(secs, n)
    assert np.max(np.abs(h_ss - h)) < 1e-12
    full = fx.impulse(secs, fx.impulse_length(secs))
    assert fx.l2sq(secs) == pytest.approx((full ** 2).sum(), rel=1e-9)


@pytest.mark.parametrize("norm", ["linf", "l1"])
def test_scaling_puts_every_node_at_target(norm):
    s = fx.as_sections(fx.scale(SOS[BEST], norm))
    meas = fx.linf if norm == "linf" else fx.l1
    for k in range(4):
        assert meas(s[:k + 1]) == pytest.approx(fx.HEADROOM, rel=1e-9)


def test_quantizer_modes():
    # -3 / 2 = -1.5: round half up -> -1, floor -> -2, toward zero -> -1
    assert fx.quant_shift(-3, 1, "round") == -1
    assert fx.quant_shift(-3, 1, "floor") == -2
    assert fx.quant_shift(-3, 1, "magnitude") == -1
    assert fx.quant_shift(5, 2, "round") == 1          # 1.25
    assert fx.quant_shift(6, 2, "round") == 2          # 1.5 rounds up
    assert fx.quant_shift(-7, 2, "magnitude") == -1    # -1.75 toward zero


def test_single_fir_section_roundoff_is_q2_over_12():
    # Hand check: no feedback, so the output error is just one rounding.
    si, sq = fx.quantize(np.array([[0.3, 0.2, 0.1, 1.0, 0.0, 0.0]]), 14)
    x = fx.to_q15(0.4 * np.random.default_rng(1).uniform(-1, 1, 60000))
    y, _ = fx.df1_cascade_fixed(x, si, 14)
    e = y * fx.Q15 - signal.sosfilt(sq, x * fx.Q15)
    assert e.var() / (fx.Q15 ** 2 / 12) == pytest.approx(1.0, abs=0.03)
    assert fx.predicted_noise_var(sq) == pytest.approx(fx.Q15 ** 2 / 12, rel=1e-12)


def test_bit_exact_noise_matches_prediction(shipped):
    f, si, sq = shipped
    x = fx.to_q15(0.3 * np.random.default_rng(7).standard_normal(120_000).clip(-3, 3))
    y, sat = fx.df1_cascade_fixed(x, si, f)
    err = (y * fx.Q15 - signal.sosfilt(sq, x * fx.Q15))[5000:]
    assert sat == 0
    assert err.var() / fx.predicted_noise_var(sq) == pytest.approx(1.0, abs=0.08)
    assert abs(err.mean()) < 0.5 * fx.Q15


def test_truncation_bias_follows_dc_noise_gain(shipped):
    # floor() error has mean -q/2 per section; the output bias is that times
    # the DC gain of each noise transfer function.
    f, si, sq = shipped
    secs = fx.as_sections(sq)
    dc = 0.0
    for k in range(4):
        g = [(np.array([1.0, 0, 0]), secs[k][1])] + secs[k + 1:]
        dc += np.prod([np.sum(b) / np.sum(a) for b, a in g])
    x = fx.to_q15(0.3 * np.random.default_rng(3).standard_normal(40_000).clip(-3, 3))
    y, _ = fx.df1_cascade_fixed(x, si, f, "floor")
    err = (y * fx.Q15 - signal.sosfilt(sq, x * fx.Q15))[5000:]
    assert err.mean() / fx.Q15 == pytest.approx(-0.5 * dc, rel=0.05)


def test_ordering_spread_and_best(shipped):
    rows = sorted(fx.ordering_study(SOS), key=lambda r: r[1])
    assert list(rows[0][0]) == BEST
    assert 10 * np.log10(rows[-1][1] / rows[0][1]) > 4.0


def test_overflow_behaviour_of_the_two_norms(shipped):
    f, si, sq = shipped
    _, H = signal.sosfreqz(sq, worN=fx.GRID, fs=fx.FS)
    fpk = fx.GRID[np.argmax(np.abs(H))]
    tone = fx.to_q15(0.999 * np.sin(2 * np.pi * fpk / fx.FS * np.arange(8000)))
    assert fx.df1_cascade_fixed(tone, si, f)[1] == 0

    def worst_case_sats(s_int, s_q, fq):
        secs = fx.as_sections(s_q)
        total = 0
        for k in range(4):
            hk = fx.impulse(secs[:k + 1], fx.impulse_length(secs[:k + 1]))
            xw = fx.to_q15(0.999 * np.sign(hk[::-1]))
            total += fx.df1_cascade_fixed(xw, s_int, fq)[1]
        return total

    assert worst_case_sats(si, sq, f) > 0              # Linf is not a hard guarantee
    s1 = fx.scale(SOS[BEST], "l1")
    f1 = fx.coef_frac_bits(s1)
    si1, sq1 = fx.quantize(s1, f1)
    assert worst_case_sats(si1, sq1, f1) == 0          # L1 is


def test_shipped_q14_cascade_meets_spec(shipped):
    f, _, sq = shipped
    assert f == 14
    assert fx.meets_spec(fx.spec_metrics(sq))


def test_direct_form_needs_far_more_bits():
    b, a = signal.sos2tf(SOS)
    assert fx.int_bits_needed(a) == 6
    _, aq = fx.quantize(a, 15 - fx.int_bits_needed(a))
    assert abs(np.roots(aq)).max() > 1.0               # unstable in 16 bits
    fc = fx.min_frac_bits_sos(fx.scale(SOS[BEST], "linf"))
    fd = fx.min_frac_bits_direct(b, a)
    assert fc <= 13 and fd >= 25


def test_first_order_pole_sensitivity():
    _, a = signal.sos2tf(SOS)
    p, S = fx.pole_sensitivity(a)
    for k in (1, 4, 8):
        da = np.zeros_like(a)
        da[k] = 1e-10
        p2 = np.roots(a + da)
        for i in range(len(p)):
            exact = p2[np.argmin(np.abs(p2 - p[i]))] - p[i]
            assert abs(exact - S[i, k - 1] * 1e-10) < 0.02 * abs(exact)


def _brute_force_cycles(a1, a2, frac, mode, B):
    amp = 0
    for s1 in range(-B, B + 1):
        for s2 in range(-B, B + 1):
            y1, y2, seen = s1, s2, {}
            for n in range(20000):
                if (y1, y2) in seen:
                    break
                seen[(y1, y2)] = n
                y = fx.quant_shift(-a1 * y1 - a2 * y2, frac, mode)
                y1, y2 = y, y1
            start = seen[(y1, y2)]
            cyc = [st for st, n in seen.items() if n >= start]
            amp = max(amp, max(max(abs(u), abs(v)) for u, v in cyc))
    return amp


@pytest.mark.parametrize("mode", ["round", "floor", "magnitude"])
def test_limit_cycle_search_matches_brute_force(mode):
    si, sq = fx.quantize(SOS[2], 14)                    # Q = 4.2 section, small box
    emax = 0.5 if mode == "round" else 1.0
    B = int(np.ceil(fx.limit_cycle_bound(sq[4], sq[5], emax)))
    amp, _ = fx.zero_input_cycles(int(si[4]), int(si[5]), 14, mode, B)
    assert amp == _brute_force_cycles(int(si[4]), int(si[5]), 14, mode, B)


def test_sharp_section_limit_cycles(shipped):
    f, si, sq = shipped
    k = BEST.index(3)
    a1, a2 = int(si[k, 4]), int(si[k, 5])
    bound = fx.limit_cycle_bound(sq[k, 4], sq[k, 5], 0.5)
    amp, cycles = fx.zero_input_cycles(a1, a2, f, "round", int(np.ceil(bound)))
    assert 0 < amp <= bound
    assert amp > 0.5 / (1 - sq[k, 5])                  # Jackson's estimate is not a bound
    # every reported cycle really is periodic under the recursion
    for ys in cycles[:5]:
        y1, y2 = int(ys[0]), int(ys[-1])
        trace = []
        for _ in range(len(ys)):
            y = fx.quant_shift(-a1 * y1 - a2 * y2, f, "round")
            y1, y2 = y, y1
            trace.append(y1)
        assert trace == np.roll(ys, -1).tolist()
    amp_mt, cyc_mt = fx.zero_input_cycles(a1, a2, f, "magnitude",
                                          int(np.ceil(fx.limit_cycle_bound(sq[k, 4], sq[k, 5], 1.0))))
    assert amp_mt == 0 and not cyc_mt
