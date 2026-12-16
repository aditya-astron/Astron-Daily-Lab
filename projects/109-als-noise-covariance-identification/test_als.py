# Astron Built this AP
# Project 109 | Kalman filtering and sensor fusion | Gyro and star tracker noise identification by autocovariance least squares
# Author: Aditya (aditya-astron)
# Date: 2026-12-16 IST
"""Verification: run with `python -m pytest -q` or `python test_als.py`."""
import numpy as np

from als import (model, q_matrix, q_van_loan, kalman_gain, innovation_autocov,
                 als_matrix, sample_autocov, als_solve, simulate_innovations,
                 spectral_basis, periodogram, fisher, whittle_ml)

DT = 0.2
TRUE = np.array([4.4e-5**2, 3e-7**2, 4.85e-5**2])
A, C = model(DT)
Q = q_matrix(DT, TRUE[0], TRUE[1])
LO, _ = kalman_gain(A, C, Q, TRUE[2])
LM, _ = kalman_gain(A, C, q_matrix(DT, 0.1 * TRUE[0], 100 * TRUE[1]), 0.25 * TRUE[2])


def test_farrenkopf_q_matches_van_loan():
    for dt in (0.01, 0.2, 5.0):
        Qa = q_matrix(dt, 2.3, 0.7)
        assert np.allclose(Qa, q_van_loan(dt, 2.3, 0.7), rtol=1e-12, atol=0)


def test_optimal_gain_gives_white_innovations():
    # Orthogonality principle: C_j = 0 for j >= 1 at the Kalman gain
    c = innovation_autocov(A, C, LO, Q, TRUE[2], 50)
    assert np.all(np.abs(c[1:]) < 1e-12 * c[0])
    c = innovation_autocov(A, C, LM, Q, TRUE[2], 50)
    assert c[1] > 0.05 * c[0]


def test_als_exact_on_exact_autocov():
    for N in (3, 20, 200):
        Acal = als_matrix(A, C, LM, DT, N)
        c = innovation_autocov(A, C, LM, Q, TRUE[2], N)
        assert np.allclose(als_solve(Acal, c), TRUE, rtol=1e-8)
    assert np.linalg.matrix_rank(als_matrix(A, C, LM, DT, 2)) == 2


def test_lyapunov_autocov_matches_brute_force_sum():
    # C_j from an independent impulse-response sum of the error dynamics
    AL = A @ LM
    Ab = A - AL @ C
    c_ref = np.zeros(6)
    # Y_k = sum_i C Ab^(i-1) (w_{k-i} - AL v_{k-i}) + v_k
    h_w = [np.zeros((1, 2))] + [C @ np.linalg.matrix_power(Ab, i - 1) for i in range(1, 6000)]
    h_v = [np.array([[1.0]])] + [-(C @ np.linalg.matrix_power(Ab, i - 1) @ AL) for i in range(1, 6000)]
    for j in range(6):
        c_ref[j] = sum((h_w[i + j] @ Q @ h_w[i].T).item() +
                       TRUE[2] * (h_v[i + j] @ h_v[i].T).item()
                       for i in range(6000 - j))
    c = innovation_autocov(A, C, LM, Q, TRUE[2], 6)
    assert np.allclose(c, c_ref, rtol=1e-10)


def test_spectrum_inverts_to_autocov():
    n = 4096
    Sb = spectral_basis(A, C, LM, DT, n)
    ac = np.real(np.fft.ifft(TRUE @ Sb))[:30]
    ex = innovation_autocov(A, C, LM, Q, TRUE[2], 30)
    assert np.max(np.abs(ac - ex)) < 1e-12 * ex[0]


def test_crb_independent_of_gain():
    # innovations are an invertible filtering of y, so the information is the same
    n = 36000
    f1 = np.linalg.inv(fisher(spectral_basis(A, C, LO, DT, n), TRUE))
    f2 = np.linalg.inv(fisher(spectral_basis(A, C, LM, DT, n), TRUE))
    assert np.allclose(np.diag(f1), np.diag(f2), rtol=1e-6)


def test_simulation_matches_theory_and_estimators_unbiased():
    rng = np.random.default_rng(7)
    n, runs = 36000, 60
    Y = simulate_innovations(A, C, LM, DT, *TRUE, n, runs, rng)
    ex = innovation_autocov(A, C, LM, Q, TRUE[2], 4)
    ch = sample_autocov(Y, 4)
    se = ch.std(axis=0) / np.sqrt(runs)
    assert np.all(np.abs(ch.mean(axis=0) - ex) < 4 * se)
    Acal = als_matrix(A, C, LM, DT, 50)
    est = np.array([als_solve(Acal, c) for c in sample_autocov(Y, 50)]) / TRUE
    for k in (0, 2):                       # sv^2 and R are well determined
        assert abs(est[:, k].mean() - 1) < 4 * est[:, k].std() / np.sqrt(runs)
    Sb = spectral_basis(A, C, LM, DT, n)
    I = periodogram(Y)
    crb = np.sqrt(np.diag(np.linalg.inv(fisher(Sb, TRUE)))) / TRUE
    wh = np.array([whittle_ml(Sb, I[r], est[r] * TRUE) for r in range(runs)]) / TRUE
    for k in (0, 2):                       # efficient: scatter at the CRB
        assert 0.7 < wh[:, k].std() / crb[k] < 1.3


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError:
                fails += 1
                print(f"FAIL {name}")
    sys.exit(1 if fails else 0)
