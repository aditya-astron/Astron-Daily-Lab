# Astron Built this AP
# Project 088 | Numerical methods / Optimal control | Low-thrust maximum-radius orbit raising: direct collocation vs indirect shooting
# Author: Aditya (aditya-astron)
# Date: 2026-12-08 IST
"""Bryson and Ho's maximum-radius orbit transfer (Applied Optimal Control, 2.5).

Planar polar dynamics in canonical units (mu = 1, r0 = 1):

    r' = u
    u' = v^2/r - 1/r^2 + a(t) sin(phi)
    v' = -u v / r      + a(t) cos(phi)
    a(t) = T / (1 - mdot t)

phi is the thrust angle measured from the local horizontal. Start on the
circular orbit (1, 0, 1) and, after a fixed time tf, end on a circular orbit
(u = 0, v = r^-1/2) of the largest possible radius.

Two independent solution routes live here:
  * direct: Hermite-Simpson collocation, solved as a dense NLP by SLSQP with
    an analytic constraint Jacobian;
  * indirect: Pontryagin's principle, single shooting on the three initial
    costates with the terminal transversality condition.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, fsolve

# Bryson-Ho data: m0 = 10000 lb, T = 0.85 lbf, 12.9 lb/day, 193 days.
T_BH = 0.1405
MDOT_BH = 0.0749
TF_BH = 3.32          # 193 days at 58.13 days per time unit


class Problem:
    def __init__(self, thrust=T_BH, mdot=MDOT_BH, tf=TF_BH):
        self.T, self.mdot, self.tf = thrust, mdot, tf

    def accel(self, t):
        return self.T / (1.0 - self.mdot * t)

    # ---- dynamics and partials, vectorised over trailing axes ----
    def f(self, x, phi, t):
        r, u, v = x
        a = self.accel(t)
        return np.array([u,
                         v * v / r - 1.0 / r**2 + a * np.sin(phi),
                         -u * v / r + a * np.cos(phi)])

    def dfdx(self, x):
        r, u, v = x
        z = np.zeros_like(r)
        return np.array([[z, z + 1.0, z],
                         [-v * v / r**2 + 2.0 / r**3, z, 2.0 * v / r],
                         [u * v / r**2, -v / r, -u / r]])

    def dfdphi(self, phi, t):
        a = self.accel(t)
        return np.array([np.zeros_like(phi), a * np.cos(phi), -a * np.sin(phi)])


# ---------------------------------------------------------------------------
# Direct method: Hermite-Simpson (separated) collocation
# ---------------------------------------------------------------------------
class HermiteSimpson:
    """N segments, 2N+1 points (nodes even, midpoints odd).

    Decision vector z = [x_0..x_{2N} (3 each), phi_0..phi_{2N}].
    Per segment k, with points 2k, 2k+1, 2k+2:
      x_m - (x0 + x1)/2 - h/8 (f0 - f1)       = 0   (Hermite interpolant)
      x1 - x0 - h/6 (f0 + 4 fm + f1)          = 0   (Simpson quadrature)
    The scheme is fourth-order accurate in h for smooth solutions.
    """

    def __init__(self, prob, N):
        self.p, self.N = prob, N
        self.P = 2 * N + 1
        self.h = prob.tf / N
        self.t = np.linspace(0.0, prob.tf, self.P)
        self.nz = 4 * self.P

    def unpack(self, z):
        X = z[:3 * self.P].reshape(self.P, 3).T
        return X, z[3 * self.P:]

    def objective(self, z):
        return -z[3 * (self.P - 1)]

    def objective_grad(self, z):
        g = np.zeros(self.nz)
        g[3 * (self.P - 1)] = -1.0
        return g

    def constraints(self, z):
        X, ph = self.unpack(z)
        F = self.p.f(X, ph, self.t)
        h = self.h
        x0, xm, x1 = X[:, 0:-1:2], X[:, 1::2], X[:, 2::2]
        f0, fm, f1 = F[:, 0:-1:2], F[:, 1::2], F[:, 2::2]
        c1 = xm - 0.5 * (x0 + x1) - h / 8.0 * (f0 - f1)
        c2 = x1 - x0 - h / 6.0 * (f0 + 4.0 * fm + f1)
        rN, uN, vN = X[:, -1]
        bc = [X[0, 0] - 1.0, X[1, 0], X[2, 0] - 1.0, uN, vN - rN**-0.5]
        return np.concatenate([bc, c1.T.ravel(), c2.T.ravel()])

    def jacobian(self, z):
        X, ph = self.unpack(z)
        A = self.p.dfdx(X)                 # 3 x 3 x P
        B = self.p.dfdphi(ph, self.t)      # 3 x P
        h, N, P = self.h, self.N, self.P
        J = np.zeros((5 + 6 * N, self.nz))
        I3 = np.eye(3)
        xs = lambda j: slice(3 * j, 3 * j + 3)
        pc = lambda j: 3 * P + j
        J[0, 0] = J[1, 1] = J[2, 2] = 1.0
        rN, vN = X[0, -1], X[2, -1]
        J[3, 3 * (P - 1) + 1] = 1.0
        J[4, 3 * (P - 1) + 2] = 1.0
        J[4, 3 * (P - 1)] = 0.5 * rN**-1.5
        for k in range(N):
            j0, jm, j1 = 2 * k, 2 * k + 1, 2 * k + 2
            A0, Am, A1 = A[:, :, j0], A[:, :, jm], A[:, :, j1]
            r1 = slice(5 + 3 * k, 8 + 3 * k)
            r2 = slice(5 + 3 * N + 3 * k, 8 + 3 * N + 3 * k)
            J[r1, xs(jm)] = I3
            J[r1, xs(j0)] = -0.5 * I3 - h / 8.0 * A0
            J[r1, xs(j1)] = -0.5 * I3 + h / 8.0 * A1
            J[r1, pc(j0)] = -h / 8.0 * B[:, j0]
            J[r1, pc(j1)] = h / 8.0 * B[:, j1]
            J[r2, xs(j1)] = I3 - h / 6.0 * A1
            J[r2, xs(j0)] = -I3 - h / 6.0 * A0
            J[r2, xs(jm)] = -4.0 * h / 6.0 * Am
            J[r2, pc(j0)] = -h / 6.0 * B[:, j0]
            J[r2, pc(jm)] = -4.0 * h / 6.0 * B[:, jm]
            J[r2, pc(j1)] = -h / 6.0 * B[:, j1]
        return J

    def initial_guess(self, r_final=1.5):
        s = self.t / self.p.tf
        r = 1.0 + (r_final - 1.0) * s
        X = np.vstack([r, np.zeros_like(r), r**-0.5])
        # Outward early, inward late: the shape of the known optimum.
        ph = np.pi / 2 * np.cos(np.pi * s) + 0.0
        return np.concatenate([X.T.ravel(), ph])

    def guess_from(self, coarse, zc):
        """Interpolate a coarser solution onto this mesh."""
        Xc, pc = coarse.unpack(zc)
        X = np.vstack([np.interp(self.t, coarse.t, Xc[i]) for i in range(3)])
        ph = np.interp(self.t, coarse.t, pc)
        return np.concatenate([X.T.ravel(), ph])

    def solve(self, z0, tol=1e-12, maxiter=500):
        cons = {"type": "eq", "fun": self.constraints, "jac": self.jacobian}
        res = minimize(self.objective, z0, jac=self.objective_grad,
                       constraints=[cons], method="SLSQP",
                       options={"ftol": tol, "maxiter": maxiter})
        if not res.success:
            raise RuntimeError(f"SLSQP failed (N={self.N}): {res.message}")
        return res.x


def solve_direct(prob, meshes=(10, 20, 40)):
    """Mesh continuation: each mesh warm-starts the next. Returns list of
    (transcription, z) for every mesh."""
    out, prev = [], None
    for N in meshes:
        hs = HermiteSimpson(prob, N)
        z0 = hs.initial_guess() if prev is None else hs.guess_from(*prev)
        z = hs.solve(z0)
        out.append((hs, z))
        prev = (hs, z)
    return out


# ---------------------------------------------------------------------------
# Indirect method: Pontryagin + single shooting
# ---------------------------------------------------------------------------
# H = lr u + lu (v^2/r - 1/r^2 + a sin phi) + lv (-u v/r + a cos phi).
# Maximising H over phi: (sin phi, cos phi) = (lu, lv) / |(lu, lv)|.
# Costates: l' = -dH/dx.
# Terminal: maximise r_f with psi = [u_f, v_f - r_f^-1/2] = 0 ->
#   lr_f = 1 + nu2 / (2 r_f^1.5), lu_f = nu1, lv_f = nu2;
#   eliminating nu gives  lr_f - 1 - lv_f / (2 r_f^1.5) = 0.

def optimal_phi(lu, lv):
    return np.arctan2(lu, lv)


def costate_rhs(x, lam):
    r, u, v = x
    lr, lu, lv = lam
    return np.array([
        -(lu * (-v * v / r**2 + 2.0 / r**3) + lv * (u * v / r**2)),
        -(lr + lv * (-v / r)),
        -(lu * (2.0 * v / r) + lv * (-u / r)),
    ])


def hamiltonian(prob, t, x, lam):
    phi = optimal_phi(lam[1], lam[2])
    return float(np.dot(lam, prob.f(x, phi, t)))


def augmented_rhs(prob):
    def rhs(t, y):
        x, lam = y[:3], y[3:]
        phi = optimal_phi(lam[1], lam[2])
        return np.concatenate([prob.f(x, phi, t), costate_rhs(x, lam)])
    return rhs


def propagate(prob, lam0, dense=False, rtol=1e-12, atol=1e-13):
    y0 = np.concatenate([[1.0, 0.0, 1.0], lam0])
    return solve_ivp(augmented_rhs(prob), (0.0, prob.tf), y0, method="DOP853",
                     rtol=rtol, atol=atol, dense_output=dense)


def shooting_residual(prob, lam0):
    y = propagate(prob, lam0).y[:, -1]
    r, u, v, lr, lu, lv = y
    return np.array([u, v - r**-0.5, lr - 1.0 - lv / (2.0 * r**1.5)])


def solve_indirect(prob, lam0_guess):
    lam0, info, ier, msg = fsolve(lambda l: shooting_residual(prob, l),
                                  lam0_guess, xtol=1e-13, full_output=True)
    if ier != 1:
        raise RuntimeError("shooting did not converge: " + msg)
    return lam0


def costate_guess_from_direct(hs, z):
    """Recover lambda(0) from a direct solution with no NLP multipliers.

    Integrate the costate ODE backward along the (interpolated) direct state
    trajectory from lambda(tf) = (1 + nu2/(2 r^1.5), nu1, nu2), and pick
    (nu1, nu2) so that atan2(lu, lv) best matches the direct control. The
    costate equations are linear in lambda, so lambda(t) is affine in
    (nu1, nu2) and three backward sweeps give the least-squares fit exactly.
    """
    from scipy.interpolate import CubicSpline
    X, ph = hs.unpack(z)
    sp = CubicSpline(hs.t, X, axis=1)
    rf = X[0, -1]

    def sweep(lf):
        sol = solve_ivp(lambda t, l: costate_rhs(sp(t), l), (hs.p.tf, 0.0), lf,
                        t_eval=hs.t[::-1], rtol=1e-11, atol=1e-12)
        return sol.y[:, ::-1]

    L0 = sweep(np.array([1.0, 0.0, 0.0]))
    L1 = sweep(np.array([0.0, 1.0, 0.0]))
    L2 = sweep(np.array([0.5 * rf**-1.5, 0.0, 1.0]))
    # sin/cos matching is nonlinear in nu; enforce lu cos(phi) - lv sin(phi) = 0
    # which is linear: (L0 + nu1 L1 + nu2 L2) projected on (cos, -sin).
    c, s = np.cos(ph), np.sin(ph)
    proj = lambda L: L[1] * c - L[2] * s
    M = np.column_stack([proj(L1), proj(L2)])
    nu = np.linalg.lstsq(M, -proj(L0), rcond=None)[0]
    lam = L0 + nu[0] * L1 + nu[1] * L2
    return lam[:, 0], nu
