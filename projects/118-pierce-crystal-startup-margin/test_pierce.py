# Astron Built this AP
# Project 118 | Electronics and circuit analysis | Pierce crystal oscillator startup margin
# Author: Aditya (aditya-astron)
# Date: 2026-12-20 IST
"""Checks for pierce.py. Run: python3 -m pytest -q"""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from pierce import (Amp, Crystal, Loads, cycle_peaks, frequency_estimate,
                    gm_crit, gm_crit_exact, oscillation_pole, predicted_amplitude,
                    pulled_frequency, rneg_max, sigma_estimate, simulate,
                    tanh_gm_eff, vittoz_re_zc, zc)

XT = Crystal(fs=20e6, R1=30.0, C1=15e-15, C0=4e-12)
LD = Loads(Cg=22e-12, Cd=22e-12)
W = 2 * np.pi * 20.01e6


def test_motional_values():
    # L1 from series resonance; Q = 1/(w R1 C1)
    assert XT.L1 == pytest.approx(4.2217e-3, rel=1e-4)
    assert XT.Q == pytest.approx(1 / (2 * np.pi * 20e6 * 30 * 15e-15), rel=1e-12)


@pytest.mark.parametrize("gm", [1e-4, 2e-3, 2e-2, 0.3])
def test_nodal_matches_vittoz(gm):
    z = zc(XT, Amp(gm=gm), LD, W)
    assert z.real == pytest.approx(vittoz_re_zc(XT, gm, LD, W), rel=1e-10)


def test_hand_calc_small_gm():
    # gm << w Cs / C0: Re Zc ~= -gm / (w^2 Cg Cd) * (Cg Cd / Cs)^2
    gm = 1e-4
    Cs = LD.Cg * LD.Cd + XT.C0 * (LD.Cg + LD.Cd)
    hand = -gm * LD.Cg * LD.Cd / (W * Cs) ** 2
    assert vittoz_re_zc(XT, gm, LD, W) == pytest.approx(hand, rel=1e-3)


def test_rneg_peak_is_maximum():
    rmax, gpk = rneg_max(XT, LD, W)
    res = minimize_scalar(lambda lg: vittoz_re_zc(XT, 10 ** lg, LD, W),
                          bounds=(-5, 1), method="bounded",
                          options={"xatol": 1e-10})
    assert -res.fun == pytest.approx(rmax, rel=1e-8)
    assert 10 ** res.x == pytest.approx(gpk, rel=1e-4)


def test_gm_crit_roots_give_minus_r1():
    lo, hi = gm_crit(XT, LD, W)
    for g in (lo, hi):
        assert vittoz_re_zc(XT, g, LD, W) == pytest.approx(-XT.R1, rel=1e-10)
    assert lo < rneg_max(XT, LD, W)[1] < hi


def test_no_start_above_rneg_max():
    rmax, gpk = rneg_max(XT, LD, W)
    bad = Crystal(fs=XT.fs, R1=1.01 * rmax, C1=XT.C1, C0=XT.C0)
    assert gm_crit(bad, LD, W) is None
    for g in np.logspace(-4, 1, 60):
        assert oscillation_pole(bad, Amp(gm=g), LD).real < 0


def test_pole_crosses_at_gm_crit():
    amp = Amp(gm=5e-3)          # Go = 0, Rf open: Vittoz conditions
    w = 2 * np.pi * frequency_estimate(XT, Amp(gm=gm_crit(XT, LD, W)[0]), LD)
    g_analytic = gm_crit(XT, LD, w)[0]
    assert gm_crit_exact(XT, amp, LD) == pytest.approx(g_analytic, rel=1e-4)


def test_losses_raise_gm_crit():
    g0 = gm_crit_exact(XT, Amp(gm=5e-3), LD)
    g1 = gm_crit_exact(XT, Amp(gm=5e-3, Go=50e-6, Rf=1e6), LD)
    assert g1 > g0


def test_sigma_estimate_matches_pole():
    amp = Amp(gm=5e-3, Go=50e-6, Rf=1e6)
    assert sigma_estimate(XT, amp, LD) == pytest.approx(
        oscillation_pole(XT, amp, LD).real, rel=1e-3)


def test_pulling_gm_free_limit():
    # with a vanishing amplifier the pole sits at fs (1 + C1/(2(C0+CL)))
    p = oscillation_pole(XT, Amp(gm=1e-9), LD)
    df_pole = p.imag / (2 * np.pi) / XT.fs - 1
    df_form = pulled_frequency(XT, LD) / XT.fs - 1
    assert df_pole == pytest.approx(df_form, rel=1e-3)


def test_pulling_depends_on_gm():
    f1 = oscillation_pole(XT, Amp(gm=1e-3), LD).imag
    f2 = oscillation_pole(XT, Amp(gm=10e-3), LD).imag
    assert (f2 - f1) / (2 * np.pi) / XT.fs > 20e-6
    f_est = frequency_estimate(XT, Amp(gm=10e-3), LD)
    # estimate is taken on the jw axis; the pole has sigma > 0, hence ~0.3 ppm
    assert f_est == pytest.approx(f2 / (2 * np.pi), rel=1e-6)


def test_tanh_describing_function_limits():
    gm, isat = 1e-3, 1e-4
    assert tanh_gm_eff(gm, isat, 1e-6) == pytest.approx(gm, rel=1e-6)
    # hard limit: fundamental of a square wave of height Isat is 4 Isat / pi
    a = 100.0
    assert tanh_gm_eff(gm, isat, a) * a == pytest.approx(4 * isat / np.pi, rel=1e-3)


def test_transient_ceramic():
    cer = Crystal(fs=4e6, R1=10.0, C1=5e-12, C0=35e-12)
    lc = Loads(Cg=30e-12, Cd=30e-12)
    amp = Amp(gm=0.5e-3, Go=20e-6, Rf=1e6, Isat=20e-6)
    spc = 64
    t, vg, _ = simulate(cer, amp, lc, cycles=2500, steps_per_cycle=spc)
    tc, pk = cycle_peaks(t, vg, cer.fs, spc)
    lin = (pk > 3 * pk[5]) & (pk < 0.02 * amp.Isat / amp.gm)
    slope = np.polyfit(tc[lin], np.log(pk[lin]), 1)[0]
    assert slope == pytest.approx(oscillation_pole(cer, amp, lc).real, rel=5e-3)
    assert pk[-100:].mean() == pytest.approx(predicted_amplitude(cer, amp, lc), rel=5e-3)
    # oscillation frequency from zero crossings of the settled waveform
    seg = vg[-200 * spc:]
    zc_idx = np.where((seg[:-1] < 0) & (seg[1:] >= 0))[0]
    frac = -seg[zc_idx] / (seg[zc_idx + 1] - seg[zc_idx])
    tz = (zc_idx + frac) * (t[1] - t[0])
    f_sim = (len(tz) - 1) / (tz[-1] - tz[0])
    f_lin = oscillation_pole(cer, amp, lc, gm=gm_crit_exact(cer, amp, lc)).imag / (2 * np.pi)
    assert f_sim == pytest.approx(f_lin, rel=2e-4)
