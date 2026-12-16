# Astron Built this AP
# Project 109 | Kalman filtering and sensor fusion | Gyro and star tracker noise identification by autocovariance least squares
# Author: Aditya (aditya-astron)
# Date: 2026-12-16 IST
"""
Single-axis gyro + star tracker filter, states x = [theta, b]:

    theta_{k+1} = theta_k + dt (omega_meas_k - b_k) + w1      (ARW, sigma_v)
    b_{k+1}     = b_k + w2                                    (RRW, sigma_u)
    y_k         = theta_k + v_k                               (star tracker, R)

The gyro reading is a known input and drops out of the error dynamics, so
only A, C and the noise covariances matter. Q is linear in (sv^2, su^2):

    Q = sv^2 [dt 0; 0 0] + su^2 [dt^3/3  -dt^2/2; -dt^2/2  dt]

(Farrenkopf discretisation, checked against Van Loan below).

ALS (Odelson, Rajamani, Rawlings 2006): run any stable predictor gain L and
record its innovations Y_k. With Abar = A - A L C the steady-state error
covariance and the innovation autocovariances are

    P   = Abar P Abar' + Q + A L R L' A'
    C_0 = C P C' + R
    C_j = C Abar^j P C' - C Abar^(j-1) A L R ,   j >= 1

all linear in theta = (sv^2, su^2, R). Stacking sample autocovariances for
j = 0..N-1 gives an overdetermined linear system solved with non-negativity.
"""
import numpy as np
from scipy.linalg import expm, solve_discrete_are, solve_discrete_lyapunov
from scipy.optimize import nnls


def model(dt):
    A = np.array([[1.0, -dt], [0.0, 1.0]])
    C = np.array([[1.0, 0.0]])
    return A, C


def q_basis(dt):
    Qv = np.array([[dt, 0.0], [0.0, 0.0]])
    Qu = np.array([[dt**3 / 3, -dt**2 / 2], [-dt**2 / 2, dt]])
    return Qv, Qu


def q_matrix(dt, sv2, su2):
    Qv, Qu = q_basis(dt)
    return sv2 * Qv + su2 * Qu


def q_van_loan(dt, sv2, su2):
    """Q from the continuous model by Van Loan's matrix exponential."""
    F = np.array([[0.0, -1.0], [0.0, 0.0]])
    Qc = np.diag([sv2, su2])
    M = np.zeros((4, 4))
    M[:2, :2] = -F
    M[:2, 2:] = Qc
    M[2:, 2:] = F.T
    E = expm(M * dt)
    Phi = E[2:, 2:].T
    return Phi @ E[:2, 2:]


def kalman_gain(A, C, Q, R):
    """Steady-state filter gain L (measurement update) and prior covariance."""
    P = solve_discrete_are(A.T, C.T, Q, np.atleast_2d(R))
    S = C @ P @ C.T + R
    return P @ C.T / S, P


def innovation_autocov(A, C, L, Q, R, nlag):
    """Exact innovation autocovariances C_0..C_{nlag-1} for gain L."""
    AL = A @ L
    Ab = A - AL @ C
    P = solve_discrete_lyapunov(Ab, Q + R * (AL @ AL.T))
    out = np.empty(nlag)
    out[0] = (C @ P @ C.T).item() + R
    M = np.eye(2)
    for j in range(1, nlag):
        prev = M
        M = Ab @ M
        out[j] = (C @ M @ P @ C.T).item() - R * (C @ prev @ AL).item()
    return out


def als_matrix(A, C, L, dt, nlag):
    """Columns map (sv^2, su^2, R) to the stacked autocovariances."""
    Qv, Qu = q_basis(dt)
    Z = np.zeros((2, 2))
    cols = [innovation_autocov(A, C, L, Qv, 0.0, nlag),
            innovation_autocov(A, C, L, Qu, 0.0, nlag),
            innovation_autocov(A, C, L, Z, 1.0, nlag)]
    return np.column_stack(cols)


def sample_autocov(Y, nlag):
    """Y: (runs, n). Unbiased lag products via zero-padded FFT."""
    n = Y.shape[-1]
    m = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(Y, m)
    r = np.fft.irfft(F * np.conj(F), m)[..., :nlag]
    return r / (n - np.arange(nlag))


def als_solve(Acal, chat):
    """Non-negative LS with columns scaled to unit norm (conditioning only)."""
    s = np.linalg.norm(Acal, axis=0)
    th, _ = nnls(Acal / s, chat)
    return th / s


def simulate_innovations(A, C, L, dt, sv2, su2, R, n, runs, rng, burn=4000):
    """Truth + predictor filter, vectorised over independent runs.

    Only the estimation error matters, so the truth starts at zero with the
    estimate offset and the gyro input is omitted (it cancels exactly)."""
    Q = q_matrix(dt, sv2, su2)
    Lq = np.linalg.cholesky(Q + 1e-30 * np.eye(2))
    AL = (A @ L).ravel()
    Ab = A - np.outer(AL, C.ravel())
    e = np.zeros((2, runs))
    Y = np.empty((runs, n))
    sr = np.sqrt(R)
    for k in range(burn + n):
        v = sr * rng.standard_normal(runs)
        y = e[0] + v
        if k >= burn:
            Y[:, k - burn] = y
        e = Ab @ e + Lq @ rng.standard_normal((2, runs)) - np.outer(AL, v)
    return Y


def posterior_sigma(A, C, L, Q, R):
    """1-sigma attitude error after the measurement update, any gain."""
    AL = A @ L
    Ab = A - AL @ C
    P = solve_discrete_lyapunov(Ab, Q + R * (AL @ AL.T))
    IKC = np.eye(2) - L @ C
    Pp = IKC @ P @ IKC.T + R * (L @ L.T)
    return np.sqrt(Pp[0, 0]), np.sqrt(Pp[1, 1])


def ljung_box(y, m):
    """Ljung-Box statistic over lags 1..m for a single innovation record."""
    n = y.size
    y = y - y.mean()
    c0 = np.dot(y, y) / n
    r = np.array([np.dot(y[j:], y[:n - j]) / n / c0 for j in range(1, m + 1)])
    return n * (n + 2) * np.sum(r**2 / (n - np.arange(1, m + 1)))


# --- Frequency domain: innovation spectrum, Whittle likelihood, CRB --------
#
# Y(z) = C G(z) W(z) + (1 - C G(z) A L) V(z),  G(z) = (zI - Abar)^-1,
# so S(w) = sum_i theta_i S_i(w) is linear in theta as well. The Whittle
# Fisher information for n samples is I_ij = 1/2 sum_k S_i S_j / S^2 over the
# n Fourier frequencies; its inverse is the asymptotic Cramer-Rao bound.

def spectral_basis(A, C, L, dt, n):
    """S_i(w_k), k = 0..n-1, for unit sv^2, su^2 and R. Shape (3, n)."""
    w = 2 * np.pi * np.arange(n) / n
    z = np.exp(1j * w)
    Ab = A - A @ L @ C
    AL = (A @ L).ravel()
    # closed-form 2x2 inverse of (zI - Ab)
    a, b, c, d = Ab[0, 0], Ab[0, 1], Ab[1, 0], Ab[1, 1]
    det = (z - a) * (z - d) - b * c
    g00, g01 = (z - d) / det, b / det        # first row of G: C G
    h = np.stack([g00, g01])                 # (2, n), row vector C G(z)
    out = []
    for Qi in q_basis(dt):
        out.append(np.real(np.einsum('in,ij,jn->n', h, Qi, np.conj(h))))
    out.append(np.abs(1 - (g00 * AL[0] + g01 * AL[1]))**2)
    return np.array(out)


def periodogram(Y):
    n = Y.shape[-1]
    return np.abs(np.fft.fft(Y, axis=-1))**2 / n


def fisher(Sb, th):
    S = th @ Sb
    return 0.5 * (Sb / S) @ (Sb / S).T


def whittle_ml(Sb, I, th0, iters=60, tol=1e-10):
    """Fisher scoring on the Whittle likelihood, kept inside theta > 0."""
    th = np.maximum(th0, 1e-6 * np.abs(th0).max())
    for _ in range(iters):
        S = th @ Sb
        g = 0.5 * Sb @ ((I - S) / S**2)
        F = 0.5 * (Sb / S) @ (Sb / S).T
        step = np.linalg.solve(F, g)
        # halve until every component stays positive
        a = 1.0
        while np.any(th + a * step <= 0):
            a *= 0.5
        th = th + a * step
        if np.all(np.abs(a * step) <= tol * th):
            break
    return th
