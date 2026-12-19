# Astron Built this AP
# Project 116 | Signal processing | Blind IQ imbalance compensation for a low-IF receiver
# Author: Aditya (aditya-astron)
# Date: 2026-12-19 IST
"""Checks for iqcomp.py. Run: python3 -m pytest -q  (or python3 test_iqcomp.py)."""
import numpy as np

from iqcomp import (apply_imbalance, blind_w, block_m2_var_gaussian, block_residual_irr_pred,
                    compensate, db, gaussian_case, imbalance_coeffs, irr_closed_form, lms_residual_irr_pred,
                    lms_w, low_if_link, low_if_spectrum, mirror_overlap, qpsk_symbols, residual_coeffs,
                    residual_irr, tone_irr)

GDB, PDEG = 0.5, 3.0


def test_branch_model_equals_widely_linear_form():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    for gdb, pdeg in [(0.5, 3.0), (-1.2, -7.0), (0.0, 0.0), (2.0, 15.0)]:
        mu, nu = imbalance_coeffs(gdb, pdeg)
        assert np.max(abs(apply_imbalance(x, gdb, pdeg) - (mu * x + nu * np.conj(x)))) < 1e-13


def test_irr_closed_form_tone_and_coefficients_agree():
    for gdb in (-1.0, 0.1, 0.5, 1.5):
        for pdeg in (-5.0, 0.5, 3.0, 10.0):
            mu, nu = imbalance_coeffs(gdb, pdeg)
            ref = irr_closed_form(gdb, pdeg)
            assert abs(abs(mu) ** 2 / abs(nu) ** 2 / ref - 1) < 1e-12
            assert abs(tone_irr(gdb, pdeg) / ref - 1) < 1e-9
    # Small-error rule of thumb: IRR ~ 4 / (eps^2 + phi^2), first-order in eps off (numerator 4(1 + eps)).
    eps, phi = 10 ** (0.05 / 20) - 1, np.radians(0.3)
    assert abs(db(irr_closed_form(0.05, 0.3)) - db(4 / (eps ** 2 + phi ** 2))) < 0.03


def test_population_moments_give_exact_compensation():
    for gdb, pdeg in [(0.5, 3.0), (3.0, 20.0), (-2.0, -12.0)]:
        mu, nu = imbalance_coeffs(gdb, pdeg)
        P = 2.7
        m2, py = 2 * mu * nu * P, (abs(mu) ** 2 + abs(nu) ** 2) * P
        w = -m2 / (py + np.sqrt(py * py - abs(m2) ** 2))
        assert abs(w - (-nu / np.conj(mu))) < 1e-14
        assert abs(residual_coeffs(mu, nu, w)[1]) < 1e-14


def test_block_estimate_on_long_white_record():
    rng = np.random.default_rng(2)
    mu, nu = imbalance_coeffs(GDB, PDEG)
    x = qpsk_symbols(rng, 400000)
    y = apply_imbalance(x, GDB, PDEG)
    w = blind_w(y)
    # White QPSK floor is 4N: 62 dB; allow a generous margin for one record.
    assert db(residual_irr(mu, nu, w)) > 55
    z = compensate(y, w)
    assert abs(np.mean(z * z)) < 1e-12 * np.mean(abs(z) ** 2)


def test_finite_n_variance_matches_brute_force_double_sum():
    rng = np.random.default_rng(3)
    N = 37
    R = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) * np.exp(-np.arange(N) / 5)
    R[0] = 3.0
    def Rk(k):
        return R[k] if k >= 0 else np.conj(R[-k])
    brute = sum(2 * Rk(i - j) ** 2 for i in range(N) for j in range(N)) / N ** 2
    assert abs(brute.imag) < 1e-12
    assert abs(block_m2_var_gaussian(R, N) - brute.real) < 1e-12


def test_mirror_overlap_flat_band():
    n = 1 << 12
    f = np.fft.fftfreq(n)
    S = (abs(f) < 0.125).astype(float)          # symmetric, beta = 0.25
    assert abs(1 / mirror_overlap(S) - 0.25) < 1e-3
    S2 = ((f > 0.05) & (f < 0.30)).astype(float)  # mirror lands on empty spectrum
    assert mirror_overlap(S2) == 0.0
    S3 = ((f > -0.025) & (f < 0.225)).astype(float)   # overlaps its mirror on |f| < 0.025
    assert abs(mirror_overlap(S3) - 0.05 / 0.25 ** 2) < 2e-3


def test_block_monte_carlo_matches_theory():
    rng = np.random.default_rng(4)
    mu, nu = imbalance_coeffs(GDB, PDEG)
    for width, fc, floor, N in [(1.0, 0.0, 0.0, 1000), (0.25, 0.0, 0.0, 4000), (0.25, 0.1, 0.0, 4000),
                                (0.25, 0.2, 1e-3, 4000)]:
        gamma, pred, mc, er2 = gaussian_case(rng, mu, nu, GDB, PDEG, width, fc, floor, N, 1500)
        # |r|^2 is near-exponential: relative SE of the mean ~ 1/sqrt(trials) = 2.6 %.
        assert abs(db(mc) - db(pred)) < 0.35, (width, fc, db(mc), db(pred))
    # Asymptote 2N beta for a flat white record.
    R = np.ones(1, dtype=complex)
    assert abs(db(block_residual_irr_pred(R, 1000, mu, nu)) - db(2000)) < 1e-9


def test_lms_steady_state_floor():
    rng = np.random.default_rng(5)
    mu, nu = imbalance_coeffs(GDB, PDEG)
    runs, n, step = 400, 12000, 1e-3
    for kappa, gen in ((1.0, lambda: qpsk_symbols(rng, n * runs).reshape(n, runs)),
                       (2.0, lambda: ((rng.standard_normal((n, runs)) + 1j * rng.standard_normal((n, runs)))
                                      / np.sqrt(2)))):
        y = apply_imbalance(gen(), GDB, PDEG)
        wt = lms_w(y, step)
        pred, tau = lms_residual_irr_pred(mu, nu, step, 1.0, kappa)
        tail = wt[int(10 * tau):: 50]               # decimate to thin correlation
        er2 = np.mean(abs(nu + tail * np.conj(mu)) ** 2)
        c = residual_coeffs(mu, nu, -nu / np.conj(mu))[0]
        assert abs(db(abs(c) ** 2 / er2) - db(pred)) < 0.3, (kappa, db(abs(c) ** 2 / er2), db(pred))
    # Mean convergence: time constant 1/(step a P).
    y = apply_imbalance(qpsk_symbols(rng, 3000 * runs).reshape(3000, runs), GDB, PDEG)
    wt = lms_w(y, step)
    w0 = -nu / np.conj(mu)
    err = abs(np.mean(wt, axis=1) - w0) / abs(w0)
    k = int(round(tau))
    assert abs(err[k] - np.exp(-1)) < 0.02


def test_bpsk_improper_without_cfo_fails():
    rng = np.random.default_rng(6)
    mu, nu = imbalance_coeffs(GDB, PDEG)
    s = 2.0 * rng.integers(0, 2, 20000) - 1.0
    noise = 0.1 * (rng.standard_normal(20000) + 1j * rng.standard_normal(20000)) / np.sqrt(2)
    w0 = blind_w(apply_imbalance(s + noise, GDB, PDEG))
    w1 = blind_w(apply_imbalance(s * np.exp(2j * np.pi * 0.01234 * np.arange(20000)) + noise, GDB, PDEG))
    assert db(residual_irr(mu, nu, w0)) < 5
    assert db(residual_irr(mu, nu, w1)) > 45


def test_low_if_scenario():
    rng = np.random.default_rng(7)
    _, R, g_link, g_one = low_if_spectrum()
    assert abs(1 / g_one - 0.125 / (1 - 0.35 / 4)) < 1e-4     # raised-cosine PSD: beta_eff = Rs/fs/(1 - a/4)
    assert 2 * 2048 / g_link > 1e6                            # > 60 dB from 2048 samples
    none, _ = low_if_link(rng, 4000, GDB, PDEG, 40.0, 20.0, "none")
    ideal, _ = low_if_link(rng, 4000, GDB, PDEG, 40.0, 20.0, "ideal")
    blk, w = low_if_link(rng, 4000, GDB, PDEG, 40.0, 20.0, "block")
    assert abs(none - (db(irr_closed_form(GDB, PDEG)) - 40)) < 1.0
    assert abs(ideal - 20.0) < 0.5
    assert ideal - blk < 0.3


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
