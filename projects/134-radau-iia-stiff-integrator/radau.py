# Astron Built this AP
# Project 134 | Numerical methods | Radau IIA stiff integrator for chemical kinetics and spacecraft thermal networks
# Author: Aditya (aditya-astron)
# Date: 2026-12-29 IST
#
# Three-stage Radau IIA (order 5, stage order 3, L-stable) with adaptive steps.
#
# Stage increments Z = [z1; z2; z3], z_i = h * sum_j a_ij f(t + c_j h, y + z_j),
# are found by simplified Newton on G(Z) = Z - h (A x I) F(Z) = 0 with the
# iteration matrix M = I - h (A x J) frozen over the step. The method is
# stiffly accurate (b = last row of A), so y_{n+1} = y_n + z_3.
#
# Error estimate (Hairer & Wanner, Solving ODEs II, IV.8): an embedded
# order-3 solution with one explicit stage at gamma0 = 1/mu, mu the real
# eigenvalue of A^-1, filtered through (I - h gamma0 J)^-1 so the estimate
# stays bounded as h|lambda| -> inf instead of growing like h*lambda.
#
# The full 3n x 3n system is factored directly. That is fine for the small
# networks here; production codes block-diagonalise A^-1 to one real and one
# complex n x n factorisation.

import numpy as np
from scipy.linalg import lu_factor, lu_solve

S6 = np.sqrt(6.0)
C = np.array([(4 - S6) / 10, (4 + S6) / 10, 1.0])
A = np.array([
    [(88 - 7 * S6) / 360, (296 - 169 * S6) / 1800, (-2 + 3 * S6) / 225],
    [(296 + 169 * S6) / 1800, (88 + 7 * S6) / 360, (-2 - 3 * S6) / 225],
    [(16 - S6) / 36, (16 + S6) / 36, 1.0 / 9],
])
B = A[2].copy()
# Real eigenvalue of A^-1, and the weights that turn Z into the embedded
# error combination (h gamma0 f0 + e^T Z, scaled by 1/(h gamma0)).
MU_REAL = 3 + 3 ** (2 / 3) - 3 ** (1 / 3)
E = np.array([-13 - 7 * S6, -13 + 7 * S6, -1.0]) / 3


class Stats:
    def __init__(self):
        self.steps = self.rejected = self.nfev = self.njev = self.nlu = 0
        self.newton_fail = 0

    def __repr__(self):
        return (f"steps={self.steps} rejected={self.rejected} nfev={self.nfev} "
                f"njev={self.njev} nlu={self.nlu} newton_fail={self.newton_fail}")


def _rms(x):
    return np.sqrt(np.mean(x * x))


def radau_step(f, jac_y, t, y, h, newton_tol=1e-10, max_iter=20):
    """One fixed step with full Newton to convergence. Used for order tests."""
    n = y.size
    Jm = jac_y
    M = np.eye(3 * n) - h * np.kron(A, Jm)
    lu = lu_factor(M)
    Z = np.zeros((3, n))
    for _ in range(max_iter):
        F = np.array([f(t + C[i] * h, y + Z[i]) for i in range(3)])
        G = Z - h * (A @ F)
        dZ = lu_solve(lu, -G.ravel()).reshape(3, n)
        Z += dZ
        if np.max(np.abs(dZ)) <= newton_tol * (1 + np.max(np.abs(y))):
            break
    return y + Z[2]


def solve(f, jac, t_span, y0, rtol=1e-6, atol=1e-9, h0=None, t_eval=None,
          max_newton=7, max_steps=200000):
    """Integrate y' = f(t, y) on t_span. jac(t, y) returns df/dy.

    Returns (t_out, y_out, stats). Without t_eval, every accepted step is
    returned; with t_eval, steps land exactly on those times (no dense output).
    """
    t0, tf = map(float, t_span)
    y = np.array(y0, dtype=float)
    n = y.size
    I_n = np.eye(n)
    st = Stats()
    # Newton stopping level in scaled norm (Hairer's fnewt): Newton error
    # must sit well below the local error the step control accepts.
    kappa = max(10 * np.finfo(float).eps / rtol, min(0.03, rtol ** 0.5))

    stops = list(np.sort(t_eval)) if t_eval is not None else [tf]
    stops = [s for s in stops if s > t0] or [tf]
    ts, ys = [t0], [y.copy()]

    f0 = f(t0, y); st.nfev += 1
    if h0 is None:
        # Hairer-style starting guess from the size of y and y'.
        d0 = _rms(y / (atol + rtol * np.abs(y)))
        d1 = _rms(f0 / (atol + rtol * np.abs(y)))
        h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    h = min(h0, tf - t0)
    t = t0
    J = jac(t, y); st.njev += 1
    J_current = True
    lu_full = lu_real = None
    h_lu = None
    rejected_last = False
    first = True
    k_stop = 0

    while t < tf and st.steps < max_steps:
        t_next_stop = stops[k_stop]
        hit = False
        if t + h >= t_next_stop - 1e-14 * abs(t_next_stop):
            h = t_next_stop - t
            hit = True

        if lu_full is None or h != h_lu:
            lu_full = lu_factor(np.eye(3 * n) - h * np.kron(A, J))
            lu_real = lu_factor(MU_REAL / h * I_n - J)
            h_lu = h
            st.nlu += 1

        scale = atol + rtol * np.abs(y)
        Z = np.zeros((3, n))
        converged = False
        dnorm_old = None
        rate = None
        for it in range(max_newton):
            F = np.array([f(t + C[i] * h, y + Z[i]) for i in range(3)])
            st.nfev += 3
            G = Z - h * (A @ F)
            dZ = lu_solve(lu_full, -G.ravel()).reshape(3, n)
            dnorm = _rms(dZ / scale)
            if dnorm_old is not None:
                rate = dnorm / dnorm_old
                # Diverging, or too slow to finish within max_newton.
                if rate >= 1 or rate ** (max_newton - it) / (1 - rate) * dnorm > kappa:
                    break
            Z += dZ
            # Hairer's stopping rule: predicted remaining error below kappa.
            if dnorm == 0 or (rate is not None and rate / (1 - rate) * dnorm < kappa):
                converged = True
                break
            if rate is None and dnorm < 1e-3 * kappa:
                converged = True
                break
            dnorm_old = dnorm

        if not converged:
            st.newton_fail += 1
            if not J_current:
                J = jac(t, y); st.njev += 1
                J_current = True
            h *= 0.5
            lu_full = None
            continue

        y_new = y + Z[2]
        ZE = (E @ Z) / h
        err = lu_solve(lu_real, f0 + ZE)
        scale_e = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err_norm = _rms(err / scale_e)
        if err_norm > 1 and (first or rejected_last):
            # Second filtering pass for the first / post-reject step (HW IV.8).
            err = lu_solve(lu_real, f(t, y + err) + ZE); st.nfev += 1
            err_norm = _rms(err / scale_e)

        safety = 0.9 * (2 * max_newton + 1) / (2 * max_newton + it + 1)
        fac = 10.0 if err_norm == 0 else min(10.0, max(0.2, safety * err_norm ** -0.25))

        if err_norm > 1:
            st.rejected += 1
            rejected_last = True
            h *= min(fac, 0.9)
            lu_full = None
            continue

        # Accept.
        t = t_next_stop if hit else t + h
        y = y_new
        st.steps += 1
        first = False
        if t_eval is None or hit:
            ts.append(t); ys.append(y.copy())
        if hit:
            k_stop += 1
            if k_stop >= len(stops):
                break
        f0 = f(t, y); st.nfev += 1

        if rejected_last:
            fac = min(fac, 1.0)
        rejected_last = False
        # Keep the old factorisation for small changes in h (saves an LU);
        # refresh J only when Newton was sluggish.
        if rate is not None and rate > 1e-3:
            J = jac(t, y); st.njev += 1
            J_current = True
        else:
            J_current = False
        h_new = h * fac
        if 1.0 <= fac <= 1.2 and J_current is False:
            h_new = h
        else:
            lu_full = None
        h = h_new

    return np.array(ts), np.array(ys), st
