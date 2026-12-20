# Astron Built this AP
# Project 117 | RF link budgets | TWTA backoff for a multicarrier transponder
# Author: Aditya (aditya-astron)
# Date: 2026-12-20 IST
"""Checks for twta.py. Run: python3 -m pytest -q  (or python3 test_twta.py)."""
import numpy as np
from scipy import special

import twta
from twta import (A_SAT, R_SAT, Expansion, amam_power_closed_form, bussgang,
                  cnir_db, distortion_psd, distortion_psd_shaped, ibo_to_power,
                  irwin_hall_centered, laguerre, laguerre_coeff_quad,
                  limiter_closed_form, npr_predicted, npr_simulation,
                  optimum_backoff, saleh)


def test_saleh_saturation_point():
    # dA/dr = 0 at r = 1/sqrt(ba), A = aa / (2 sqrt(ba))
    h = 1e-6
    dA = (abs(saleh(R_SAT + h)) - abs(saleh(R_SAT - h))) / (2 * h)
    assert abs(dA) < 1e-9
    assert abs(A_SAT - 2.1587 / (2 * np.sqrt(1.1517))) < 1e-15
    assert abs(np.degrees(np.angle(saleh(R_SAT))) - 22.3654) < 1e-3


def test_bussgang_closed_forms():
    for ibo in (-3.0, 0.0, 4.0, 10.0, 20.0):
        P = float(ibo_to_power(ibo))
        K, Py, _ = bussgang("limiter", P)
        Kc, Pc = limiter_closed_form(P)
        assert abs(K - Kc) < 1e-12 * abs(Kc)
        assert abs(Py - Pc) < 1e-12 * Pc
        Pa = bussgang("amam", P)[1]
        assert abs(Pa - amam_power_closed_form(P)) < 1e-11 * Pa


def test_laguerre_coefficients():
    for model in ("saleh", "amam", "limiter"):
        for ibo in (0.0, 6.0):
            P = float(ibo_to_power(ibo))
            ex = laguerre(model, P)
            K = bussgang(model, P)[0]
            assert abs(ex.a[0] - K) < 1e-11 * abs(K)               # a_0 is Bussgang
            for k in (1, 4, 15):
                if k < len(ex.a):
                    ref = laguerre_coeff_quad(model, P, k)
                    assert abs(ex.a[k] - ref) < 1e-9 * abs(ex.a[1])
            assert ex.resid >= -1e-12
            assert ex.resid < (1e-8 if model != "limiter" else 3e-5) * ex.Py   # Parseval


def test_cubic_expansion_exact():
    # x|x|^2 = P x (2 - L_1^(1)(s)): y = x - c x|x|^2 has a0 = 1 - 2cP, a1 = cP
    c, P = 0.07, 0.8
    twta.MODELS["cubic"] = lambda r: (np.asarray(r) - c * np.asarray(r) ** 3).astype(complex)
    twta.KNEES["cubic"] = None
    try:
        ex = laguerre("cubic", P, kmax=8)
    finally:
        del twta.MODELS["cubic"], twta.KNEES["cubic"]
    assert abs(ex.a[0] - (1 - 2 * c * P)) < 1e-13
    assert abs(ex.a[1] - c * P) < 1e-13
    assert np.all(np.abs(ex.a[2:]) < 1e-13)


def test_laguerre_cross_correlation_monte_carlo():
    # E[psi_k(x1) psi_l(x2)*] = delta_kl (k+1) P rho |rho|^2k
    rng = np.random.default_rng(7)
    n, P, rho = 2_000_000, 1.3, 0.6 * np.exp(0.7j)
    cg = lambda: (rng.normal(size=n) + 1j * rng.normal(size=n)) * np.sqrt(P / 2)
    x1 = cg()
    x2 = np.conj(rho) * x1 + np.sqrt(1 - abs(rho) ** 2) * cg()   # E[x1 x2*] = rho P
    psi = lambda x, k: x * special.eval_genlaguerre(k, 1, abs(x) ** 2 / P)
    for k in range(3):
        for l in range(3):
            m = np.mean(psi(x1, k) * np.conj(psi(x2, l)))
            ref = (k + 1) * P * rho * abs(rho) ** (2 * k) if k == l else 0.0
            assert abs(m - ref) < 0.03 * (k + 1) * P, (k, l, m, ref)


def test_irwin_hall():
    assert irwin_hall_centered(3, 0.0) == 0.75
    assert irwin_hall_centered(3, 0.5) == 0.5          # centre/edge IM3 ratio 3/2
    assert irwin_hall_centered(1, 0.2) == 1.0
    nu = np.linspace(-3.5, 3.5, 7001)
    vals = [irwin_hall_centered(7, v) for v in nu]
    assert abs(np.trapezoid(vals, nu) - 1.0) < 1e-6
    n = 301                                             # CLT, variance n/12
    g = 1 / np.sqrt(2 * np.pi * n / 12)
    assert abs(irwin_hall_centered(n, 0.0) / g - 1) < 1e-3


def test_shaped_psd_matches_irwin_hall():
    P = float(ibo_to_power(3.0))
    ex = laguerre("saleh", P)
    h = 1 / 2000
    nu = np.arange(-1000, 1001) * h
    S = (np.abs(nu) < 0.5).astype(float)
    S[np.isclose(np.abs(nu), 0.5)] = 0.5
    S /= S.sum() * h
    g, d = distortion_psd_shaped(ex, S, h)
    for v in (0.0, 0.25, 0.5, 1.2):
        i = np.argmin(abs(g - v))
        assert abs(d[i] / distortion_psd(ex, v) - 1) < 2e-6
    # total distortion power is conserved by the convolutions
    assert abs(d.sum() * h - ex.term_power[1:].sum() - ex.resid) < 1e-10


def test_npr_simulation_matches_prediction():
    for ibo in (3.0, 9.0):
        sim = npr_simulation("saleh", ibo, nblocks=1500, seed=11)
        assert abs(sim - npr_predicted("saleh", ibo)) < 0.12
    # the finite notch reads optimistic against the ideal NPR
    assert npr_predicted("saleh", 6.0) - npr_predicted("saleh", 6.0, None) > 0.15


def test_optimum_is_a_maximum_and_linearizer_helps():
    for cn in (12.0, 24.0):
        res = {}
        for m in ("saleh", "limiter"):
            ibo, obo, best = optimum_backoff(m, cn)
            for d in (-0.3, 0.3):
                assert cnir_db(m, ibo + d, cn)[0] < best
            res[m] = best
        assert res["limiter"] > res["saleh"]
    # far from saturation intermod vanishes and C/(N+I) -> C/N
    cnir, ci, cn = cnir_db("saleh", 30.0, 15.0)
    assert ci > 35.0 and abs(cnir - cn) < 0.02


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
