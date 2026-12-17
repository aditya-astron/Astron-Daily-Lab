# Astron Built this AP
# Project 112 | PID and control systems | Constrained MPC for a V-bar docking approach
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
Linear model predictive control of a chaser's final approach in the target's
Hill frame, with a dense QP solved by an OSQP-style ADMM and an active-set
polish that returns a KKT-certified optimum.

Frame: x radial (up), y along-track (V-bar), z orbit normal. Target in a
circular orbit of mean motion n. Clohessy-Wiltshire:

    xdd =  3 n^2 x + 2 n yd + ux
    ydd = -2 n xd           + uy
    zdd = -n^2 z            + uz

The docking port faces +y, so the chaser comes in along +V-bar.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm, solve_discrete_are

MU_EARTH = 3.986004418e14


# ----------------------------------------------------------------- dynamics
def cw_continuous(n):
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3, 0] = 3 * n * n
    A[3, 4] = 2 * n
    A[4, 3] = -2 * n
    A[5, 2] = -n * n
    B = np.zeros((6, 3))
    B[3:6, :] = np.eye(3)
    return A, B


def cw_discrete(n, dt):
    """Exact zero-order-hold model via the Van Loan block exponential
    expm([[A, B], [0, 0]] dt) = [[Ad, Bd], [0, I]]."""
    A, B = cw_continuous(n)
    M = np.zeros((9, 9))
    M[:6, :6] = A
    M[:6, 6:] = B
    E = expm(M * dt)
    return E[:6, :6], E[:6, 6:]


def cw_stm(n, t):
    """Closed-form CW state transition matrix, used to check cw_discrete."""
    s, c = np.sin(n * t), np.cos(n * t)
    P = np.zeros((6, 6))
    P[0] = [4 - 3 * c, 0, 0, s / n, 2 * (1 - c) / n, 0]
    P[1] = [6 * (s - n * t), 1, 0, -2 * (1 - c) / n, (4 * s - 3 * n * t) / n, 0]
    P[2] = [0, 0, c, 0, 0, s / n]
    P[3] = [3 * n * s, 0, 0, c, 2 * s, 0]
    P[4] = [-6 * n * (1 - c), 0, 0, -2 * s, 4 * c - 3, 0]
    P[5] = [0, 0, -n * s, 0, 0, c]
    return P


def relative_nonlinear_rhs(a_t, mu=MU_EARTH):
    """Full two-body relative motion in the rotating Hill frame of a target
    on a circular orbit of radius a_t (exact for a circular target)."""
    n = np.sqrt(mu / a_t**3)

    def f(t, s, u):
        x, y, z, vx, vy, vz = s
        r = np.sqrt((a_t + x) ** 2 + y**2 + z**2)
        k = mu / r**3
        ax = 2 * n * vy + n * n * x - k * (a_t + x) + mu / a_t**2 + u[0]
        ay = -2 * n * vx + n * n * y - k * y + u[1]
        az = -k * z + u[2]
        return np.array([vx, vy, vz, ax, ay, az])

    return f


def rk4_step(f, t, s, u, h, substeps=10):
    h_s = h / substeps
    for _ in range(substeps):
        k1 = f(t, s, u)
        k2 = f(t + h_s / 2, s + h_s / 2 * k1, u)
        k3 = f(t + h_s / 2, s + h_s / 2 * k2, u)
        k4 = f(t + h_s, s + h_s * k3, u)
        s = s + h_s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h_s
    return s


# ------------------------------------------------------------------- QP solver
class ADMMQP:
    """min 1/2 z'Pz + q'z  s.t.  l <= Az <= u   (P >= 0, dense)

    OSQP iteration (Stellato et al. 2020): Ruiz equilibration, over-relaxation
    alpha, a per-row step rho (1e3 x larger on equality rows) and adaptive
    rho. P + sigma I + A' diag(rho) A is factored once per rho; between MPC
    steps only q, l, u change, so warm starts are cheap.
    """

    def __init__(self, P, A, eq=None, rho=0.1, sigma=1e-6,
                 alpha=1.6, scaling=15):
        self.P0, self.A0 = P, A
        D, E, c = ruiz_equilibrate(P, A, scaling)
        self.D, self.E, self.c = D, E, c
        self.P = c * (D[:, None] * P * D[None, :])
        self.A = E[:, None] * A * D[None, :]
        self.eq = np.zeros(A.shape[0], bool) if eq is None else eq
        self.sigma, self.alpha = sigma, alpha
        self._set_rho(rho)
        self.x = np.zeros(P.shape[0])
        self.z = np.zeros(A.shape[0])
        self.y = np.zeros(A.shape[0])

    def _set_rho(self, rho):
        self.rho = rho
        self.rv = np.where(self.eq, 1e3 * rho, rho)
        K = (self.P + self.sigma * np.eye(self.P.shape[0])
             + self.A.T @ (self.rv[:, None] * self.A))
        # explicit inverse from the Cholesky factor: for the dense sizes
        # here a matvec is several times cheaper than two triangular solves
        self._Kinv = cho_solve(cho_factor(K), np.eye(K.shape[0]))

    def solve(self, q, l, u, eps_abs=1e-6, eps_rel=1e-6, max_iter=20000,
              polish=True, warm=True):
        q0, l0, u0 = q, l, u
        q, l, u = self.c * self.D * q, self.E * l, self.E * u
        P, A, al, sg = self.P, self.A, self.alpha, self.sigma
        if not warm:
            self.x[:], self.z[:], self.y[:] = 0, 0, 0
        x, z, y = self.x.copy(), np.clip(self.z, l, u), self.y.copy()
        it = 0
        for it in range(1, max_iter + 1):
            rv = self.rv
            xt = self._Kinv @ (sg * x - q + A.T @ (rv * z - y))
            zt = A @ xt
            x = al * xt + (1 - al) * x
            zr = al * zt + (1 - al) * z
            z_new = np.clip(zr + y / rv, l, u)
            y = y + rv * (zr - z_new)
            z = z_new
            if it % 10 == 0:
                Ax, Px, Aty = A @ x, P @ x, A.T @ y
                rp = np.max(np.abs(Ax - z))
                rd = np.max(np.abs(Px + q + Aty))
                sp = max(np.max(np.abs(Ax)), np.max(np.abs(z)))
                sd = max(np.max(np.abs(Px)), np.max(np.abs(Aty)), np.max(np.abs(q)))
                if rp <= eps_abs + eps_rel * sp and rd <= eps_abs + eps_rel * sd:
                    break
                if it % 50 == 0:
                    ratio = np.sqrt((rp / (sp + 1e-30)) / (rd / (sd + 1e-30) + 1e-30))
                    if ratio > 5 or ratio < 0.2:
                        self._set_rho(float(np.clip(self.rho * ratio, 1e-6, 1e6)))
        self.x, self.z, self.y = x, z, y
        self.iters = it
        # back to the original variables: x = D xs, y = E ys / c
        x, y = self.D * x, self.E * y / self.c
        self.y_unscaled = y
        self.polished = False
        if polish:
            xp = self._polish(q0, l0, u0, x, y)
            if xp is not None:
                x = xp
        return x

    def _polish(self, q, l, u, x, y, tol=1e-9, max_passes=20):
        """Primal-dual active-set refinement seeded by the ADMM duals.

        Each pass solves the equality-constrained QP on the working set,
        then drops rows whose multiplier has the wrong sign and adds rows
        that are violated. When a pass changes nothing, every KKT condition
        holds to rounding and the result is the exact optimum. Returns None
        if the passes run out, leaving the ADMM iterate in place.
        """
        A, P = self.A0, self.P0
        m, nx = A.shape
        dy = 1e-7 * max(1.0, np.max(np.abs(y)))
        lo = ~self.eq & (y < -dy)
        hi = ~self.eq & (y > dy)
        scale = 1.0 + np.abs(np.where(np.isfinite(l), l, 0)) + np.abs(np.where(np.isfinite(u), u, 0))
        for npass in range(1, max_passes + 1):
            act = self.eq | lo | hi
            idx = np.where(act)[0]
            b = np.where(lo | self.eq, l, u)[idx]
            Aa = A[idx]
            K = np.block([[P, Aa.T], [Aa, np.zeros((len(idx), len(idx)))]])
            rhs = np.concatenate([-q, b])
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:  # dependent working rows
                sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
            xs = sol[:nx]
            yf = np.zeros(m)
            yf[idx] = sol[nx:]
            Ax = A @ xs
            ysc = 1e-9 * max(1.0, np.max(np.abs(yf)))
            bad_lo, bad_hi = lo & (yf > ysc), hi & (yf < -ysc)
            v_lo = ~act & ((l - Ax) / scale > tol)
            v_hi = ~act & ((Ax - u) / scale > tol)
            if not (bad_lo.any() or bad_hi.any() or v_lo.any() or v_hi.any()):
                self.kkt = kkt_residuals(P, q, A, l, u, xs, yf)
                self.y_polished = yf
                self.polish_passes = npass
                self.polished = True
                return xs
            lo = (lo & ~bad_lo) | v_lo
            hi = (hi & ~bad_hi) | v_hi
        return None


def ruiz_equilibrate(P, A, iters=15):
    """Modified Ruiz equilibration as in OSQP: diagonal D (variables) and
    E (constraints) bring the columns of [[P, A'], [A, 0]] to unit infinity
    norm, then c rescales the cost. Does not change the solution set."""
    n, m = P.shape[0], A.shape[0]
    D, E, c = np.ones(n), np.ones(m), 1.0
    Ps, As = P.copy(), A.copy()
    for _ in range(iters):
        col_x = np.maximum(np.max(np.abs(Ps), axis=0), np.max(np.abs(As), axis=0))
        col_y = np.max(np.abs(As), axis=1)
        dx = 1 / np.sqrt(np.clip(col_x, 1e-4, 1e4))
        dy = 1 / np.sqrt(np.clip(col_y, 1e-4, 1e4))
        Ps = dx[:, None] * Ps * dx[None, :]
        As = dy[:, None] * As * dx[None, :]
        D, E = D * dx, E * dy
        gam = 1 / max(np.mean(np.max(np.abs(Ps), axis=0)), 1e-4)
        Ps, c = gam * Ps, c * gam
    return D, E, c


def kkt_residuals(P, q, A, l, u, x, y):
    """Stationarity, primal infeasibility and complementarity for the box
    form: y_i < 0 only at the lower bound, y_i > 0 only at the upper."""
    Ax = A @ x
    stat = np.max(np.abs(P @ x + q + A.T @ y))
    prim = np.max(np.maximum(0, np.maximum(l - Ax, Ax - u)))
    yl, yu = np.minimum(y, 0), np.maximum(y, 0)
    fin_l = np.isfinite(l)
    fin_u = np.isfinite(u)
    comp = max(np.max(np.abs(yl[fin_l] * (Ax - l)[fin_l]), initial=0),
               np.max(np.abs(yu[fin_u] * (u - Ax)[fin_u]), initial=0))
    return stat, prim, comp


# -------------------------------------------------------------- MPC problem
class DockingMPC:
    """MPC over N steps of dt with the sparse (uncondensed) QP

      z = [x_1 .. x_N, v_0 .. v_{N-1}, s],   u_k = u_max v_k

      min  sum_{k<N} x_k'Q x_k + x_N'Pf x_N + u_k'R u_k + w1 1's + w2 s's
      s.t. x_{k+1} = Ad x_k + Bd u_k             (equality rows)
           -1 <= v_k <= 1                         (thruster limit, per axis)
           cone  |x|, |z| <= (y + y_apex) tan(theta)   (square pyramid)
           gate  -yd <= v0 + k_gate y                   (closing-rate law)
           s >= 0

    The cone and gate are softened with one slack per row. The L1 weight
    w1 makes the penalty exact: once it exceeds the largest multiplier of
    the hard problem, feasible problems return s = 0 to solver precision.
    Pf is the DARE solution, so with no active constraints the first move is
    the infinite-horizon LQR control. Long-horizon condensed QPs are badly
    conditioned for ADMM; the sparse form keeps every row local in time.
    """

    def __init__(self, n, dt, N, Q, R, u_max, theta_deg=10.0, y_apex=2.0,
                 v0=0.02, k_gate=0.002, w_l1=1e4, w_l2=1.0, cone=True, gate=True,
                 y_ref=0.0):
        self.n, self.dt, self.N = n, dt, N
        # Any point on V-bar at rest is a CW equilibrium, so regulating
        # e = x - r with r = (0, y_ref, 0, 0, 0, 0) uses the same model.
        # y_ref < 0 puts the aim point behind the port face, so the chaser
        # reaches contact (y = 0) still closing.
        self.r = np.array([0, y_ref, 0, 0, 0, 0], float)
        self.Ad, self.Bd = Ad, Bd = cw_discrete(n, dt)
        self.u_max = u_max
        self.Q, self.R = Q, R
        self.Pf = solve_discrete_are(Ad, Bd, Q, R)
        self.K_lqr = np.linalg.solve(R + Bd.T @ self.Pf @ Bd, Bd.T @ self.Pf @ Ad)

        tn = np.tan(np.radians(theta_deg))
        rows, rhs = [], []
        if cone:
            for sgn in (1, -1):
                rows.append([sgn, -tn, 0, 0, 0, 0]); rhs.append(y_apex * tn)
                rows.append([0, -tn, sgn, 0, 0, 0]); rhs.append(y_apex * tn)
        if gate:
            rows.append([0, -k_gate, 0, 0, -1, 0]); rhs.append(v0)
        G = np.array(rows, float).reshape(-1, 6)
        g0 = np.array(rhs, float)
        if len(G):
            nrm = np.linalg.norm(G, axis=1)
            G, g0 = G / nrm[:, None], g0 / nrm
        self.G = G
        self.g0 = g0 - G @ self.r if len(G) else g0   # constraint on e
        nc = G.shape[0]

        nx, nu = 6, 3
        NX, NV, NS = N * nx, N * nu, N * nc
        nz = NX + NV + NS
        self.NX, self.NV, self.NS, self.nc = NX, NV, NS, nc
        P = np.zeros((nz, nz))
        for k in range(N):
            P[k * nx:(k + 1) * nx, k * nx:(k + 1) * nx] = self.Pf if k == N - 1 else Q
        Ru = u_max**2 * R
        for k in range(N):
            i = NX + k * nu
            P[i:i + nu, i:i + nu] = Ru
        P[NX + NV:, NX + NV:] = w_l2 * np.eye(NS)
        # the solver minimises 1/2 z'Pz + q'z; doubling P makes that equal to
        # the LQR cost sum x'Qx + u'Ru, the units the DARE Pf is in
        P *= 2.0
        self.w_l1 = w_l1

        Bu = u_max * Bd
        Aeq = np.zeros((NX, nz))
        for k in range(N):
            r = slice(k * nx, (k + 1) * nx)
            Aeq[r, k * nx:(k + 1) * nx] = -np.eye(nx)
            if k > 0:
                Aeq[r, (k - 1) * nx:k * nx] = Ad
            Aeq[r, NX + k * nu:NX + (k + 1) * nu] = Bu
        Abox = np.zeros((NV, nz)); Abox[:, NX:NX + NV] = np.eye(NV)
        Ast = np.zeros((NS, nz))
        for k in range(N):
            Ast[k * nc:(k + 1) * nc, k * nx:(k + 1) * nx] = G
        Ast[:, NX + NV:] = -np.eye(NS)
        Asl = np.zeros((NS, nz)); Asl[:, NX + NV:] = np.eye(NS)
        A = np.vstack([Aeq, Abox, Ast, Asl])
        eq = np.zeros(A.shape[0], bool); eq[:NX] = True
        self.Pqp, self.Aqp, self.eq = P, A, eq
        self.qp = ADMMQP(P, A, eq=eq)

    def qp_data(self, x0):
        NX, NV, NS, N = self.NX, self.NV, self.NS, self.N
        q = np.zeros(NX + NV + NS)
        q[NX + NV:] = self.w_l1
        beq = np.zeros(NX)
        beq[:6] = -self.Ad @ x0
        g = np.tile(self.g0, N)
        l = np.concatenate([beq, -np.ones(NV), -np.inf * np.ones(NS), np.zeros(NS)])
        u = np.concatenate([beq, np.ones(NV), g, np.inf * np.ones(NS)])
        return q, l, u

    def solve(self, x0, **kw):
        q, l, u = self.qp_data(x0 - self.r)
        z = self.qp.solve(q, l, u, **kw)
        NX, NV = self.NX, self.NV
        self.last_X = z[:NX].reshape(self.N, 6) + self.r
        self.last_slack = z[NX + NV:]
        self.last_z = z
        return self.u_max * z[NX:NX + NV].reshape(self.N, 3)

    def control(self, x0, **kw):
        return self.solve(x0, **kw)[0]

    def condensed(self):
        """Phi, Gam with X = Phi x0 + Gam U, X = [x1 .. xN]; used for the
        unconstrained/LQR identity and the independent reference solver."""
        N, Ad, Bd = self.N, self.Ad, self.Bd
        Phi = np.zeros((6 * N, 6))
        Gam = np.zeros((6 * N, 3 * N))
        pw = [np.eye(6)]
        for _ in range(N):
            pw.append(Ad @ pw[-1])
        for k in range(N):
            Phi[6 * k:6 * k + 6] = pw[k + 1]
            for j in range(k + 1):
                Gam[6 * k:6 * k + 6, 3 * j:3 * j + 3] = pw[k - j] @ Bd
        return Phi, Gam

    def unconstrained_first_move(self, x0):
        Phi, Gam = self.condensed()
        Qb = np.kron(np.eye(self.N), self.Q)
        Qb[-6:, -6:] = self.Pf
        H = Gam.T @ Qb @ Gam + np.kron(np.eye(self.N), self.R)
        U = -np.linalg.solve(H, Gam.T @ Qb @ Phi @ (x0 - self.r))
        return U[:3]


def lqr_saturated(K, u_max, r=np.zeros(6)):
    def ctrl(x):
        return np.clip(-K @ (x - r), -u_max, u_max)
    return ctrl


def cone_violation(X, theta_deg=10.0, y_apex=2.0):
    """Largest lateral excursion outside the pyramid, metres (<= 0 inside)."""
    tn = np.tan(np.radians(theta_deg))
    lim = (X[:, 1] + y_apex) * tn
    return np.max(np.maximum(np.abs(X[:, 0]), np.abs(X[:, 2])) - lim)


def gate_violation(X, v0=0.02, k_gate=0.002):
    return np.max(-X[:, 4] - (v0 + k_gate * X[:, 1]))
