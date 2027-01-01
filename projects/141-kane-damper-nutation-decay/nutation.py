# Astron Built this AP
# Project 141 | Attitude control | Kane damper nutation decay of a spinning spacecraft
# Author: Aditya (aditya-astron)
# Date: 2027-01-01 IST
#
# A rigid body (principal inertia J, body-frame rate w) carries a Kane damper:
# a sphere of scalar inertia j in a viscous shell, absolute rate W (body-frame
# components), viscous torque c (W - w). In the body frame
#
#   J w' + w x J w =  c (W - w)
#   j (W' + w x W) = -c (W - w)
#
# Total H = J w + j W is constant inertially (|H| constant in the body frame)
# and T = w.J w / 2 + j |W|^2 / 2 falls as T' = -c |W - w|^2.
#
# Axisymmetric body, J = diag(A, A, C), spin n about z, complex transverse
# variables w = w1 + i w2, s = W1 + i W2, mu = (C - A) n:
#
#   A w' - i mu w = c (s - w)
#   j s' = (c + i n j)(w - s)
#
# With w, s ~ exp(p t) the modes are the roots of
#
#   A j p^2 + (A c + j c + i j (A n - mu)) p + mu (n j - i c) = 0
#
# c = 0 gives p = i mu / A (body nutation) and p = -i n (free sphere);
# c -> inf gives p = i mu / (A + j) (sphere locked, no dissipation). In
# between the nutation root has Re p != 0: decay for C > A, growth for C < A.
#
# Energy sink (small j): the body nutates at lambda = mu / A, the sphere is
# driven at lambda + n = n C / A relative to it and dissipates
# P = c j^2 lambda^2 |w|^2 / (c^2 + j^2 (n C/A)^2). With H fixed,
# dT/dtheta = H^2 sin cos (1/A - 1/C), so the cone angle obeys
#
#   theta'/theta = -c j^2 (C - A) n^2 C / (A^3 (c^2 + j^2 n^2 C^2 / A^2))
#
# peaking at c* = j n C / A with rate -j n (C - A) / (2 A^2).

import numpy as np
from scipy.integrate import solve_ivp


def skew(v):
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def rhs(t, x, J, j, c):
    w, W = x[:3], x[3:]
    tq = c * (W - w)
    dw = (-np.cross(w, J * w) + tq) / J
    dW = -np.cross(w, W) - tq / j
    return np.concatenate([dw, dW])


def momentum(x, J, j):
    return J * x[:3] + j * x[3:]


def energy(x, J, j):
    w, W = x[:3], x[3:]
    return 0.5 * np.dot(J * w, w) + 0.5 * j * np.dot(W, W)


def jacobian(J, j, c, n, axis=2):
    """Linearisation about w = W = n e_axis (J given as principal diagonal)."""
    e = np.zeros(3)
    e[axis] = n
    Jm = np.diag(J)
    Ji = np.diag(1.0 / J)
    I3 = np.eye(3)
    A11 = Ji @ (-(skew(e) @ Jm - skew(Jm @ e)) - c * I3)
    A12 = Ji * c
    A21 = skew(e) + (c / j) * I3
    A22 = -skew(e) - (c / j) * I3
    return np.block([[A11, A12], [A21, A22]])


def axisym_roots(A, C, j, c, n):
    """Both roots of the complex quadratic: (nutation, damper)."""
    mu = (C - A) * n
    a2 = A * j
    a1 = A * c + j * c + 1j * j * (A * n - mu)
    a0 = mu * (n * j - 1j * c)
    r = np.roots([a2, a1, a0])
    # the nutation root continues from i mu / A; the damper root from -i n
    k = np.argmin(np.abs(r.imag - mu / A))
    return r[k], r[1 - k]


def nutation_eig(J, j, c, n, axis=2):
    """Nutation-mode eigenvalue of the full 6x6 linearisation: the complex
    pair whose frequency is closest to the rigid-body nutation frequency."""
    ev = np.linalg.eigvals(jacobian(J, j, c, n, axis))
    o = [k for k in range(3) if k != axis]
    Ja, Jb, Jc = J[o[0]], J[o[1]], J[axis]
    lam = n * np.sqrt(abs((Jc - Ja) * (Jc - Jb) / (Ja * Jb)))
    cand = ev[ev.imag > 1e-9]
    if Jc - Ja < 0 and Jc - Jb < 0 or Jc - Ja > 0 and Jc - Jb > 0:
        return cand[np.argmin(np.abs(cand.imag - lam))]
    # intermediate axis: divergent real pair, return the growing one
    return ev[np.argmax(ev.real)]


def energy_sink_rate(A, C, j, c, n):
    return -c * j**2 * (C - A) * n**2 * C / (A**3 * (c**2 + (j * n * C / A)**2))


def energy_sink_opt(A, C, j, n):
    return j * n * C / A, -j * n * (C - A) / (2.0 * A**2)


def exact_opt(A, C, j, n):
    """Damping coefficient minimising Re p of the nutation root (golden
    section on log c around the energy-sink optimum)."""
    c0, _ = energy_sink_opt(A, C, j, n)
    f = lambda lc: axisym_roots(A, C, j, np.exp(lc), n)[0].real * np.sign(C - A)
    lo, hi = np.log(c0) - 3.0, np.log(c0) + 3.0
    g = (np.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1), f(x2)
    for _ in range(200):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2)
    c = np.exp(0.5 * (lo + hi))
    return c, axisym_roots(A, C, j, c, n)[0]


def initial_state(J, j, n, theta0, axis=2):
    """Body spinning at n about `axis`, sphere co-rotating, then tilted so the
    momentum vector makes angle theta0 with the axis (transverse rate added
    about the first other axis, spin rate held)."""
    o = [k for k in range(3) if k != axis][0]
    Jt = J[o] + j
    Js = J[axis] + j
    w = np.zeros(3)
    w[axis] = n
    w[o] = Js * n * np.tan(theta0) / Jt
    return np.concatenate([w, w])


def cone_angle(X, J, j, axis=2):
    H = J[:, None] * X[:3] + j * X[3:]
    return np.arccos(np.clip(np.abs(H[axis]) / np.linalg.norm(H, axis=0), -1, 1))


def simulate(J, j, c, x0, t_end, n_out=4001, rtol=1e-11, atol=1e-13):
    t = np.linspace(0.0, t_end, n_out)
    sol = solve_ivp(rhs, (0.0, t_end), x0, method="DOP853", t_eval=t,
                    args=(J, j, c), rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y


def fit_rate(t, theta, t0, t1):
    m = (t >= t0) & (t <= t1)
    return np.polyfit(t[m], np.log(theta[m]), 1)[0]
