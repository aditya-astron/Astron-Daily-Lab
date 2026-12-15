# Astron Built this AP
# Project 108 | Electronics and circuit analysis | FPGA core-rail PDN: target impedance, anti-resonance and worst-case droop
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
"""
Lumped power distribution network for one FPGA core rail, seen from the die.

Two nodes. At the board (BGA) node, between rail and ground:

    VRM            series R-L (closed-loop output impedance above DC)
    capacitor bank series R-L-C, N identical parts lumped as R/N, L/N, N C
    plane          pure Cb

The package (Rpkg, Lpkg) joins the board node to the die node, where the
on-die/in-package capacitance Cdie sits and the load draws i(t). The output
is the droop d(t), the drop below the regulated voltage at the die, so
Z(0) = R_vrm + Rpkg > 0 and d = z * i (convolution with the impulse response).

States: one inductor current per branch, one capacitor voltage per R-L-C
branch, the package current, and the two node voltages:

    L_k di_k/dt   = vb - R_k i_k - vc_k
    C_k dvc_k/dt  = i_k
    Lpkg dip/dt   = vd - Rpkg ip - vb
    Cb  dvb/dt    = ip - sum_k i_k
    Cdie dvd/dt   = -i_load - ip
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve


@dataclass(frozen=True)
class Branch:
    name: str
    R: float               # ohm, ESR plus mounting/via resistance
    L: float               # H, ESL plus mounting loop
    C: float = np.inf      # F; inf means an R-L branch (the VRM)
    n: int = 1             # identical parts in parallel

    def lumped(self):
        C = self.C * self.n if np.isfinite(self.C) else np.inf
        return self.R / self.n, self.L / self.n, C

    def impedance(self, w):
        R, L, C = self.lumped()
        z = R + 1j * w * L
        if np.isfinite(C):
            z = z + 1.0 / (1j * w * C)
        return z


@dataclass(frozen=True)
class PDN:
    branches: tuple        # board-level branches (VRM and capacitor banks)
    Cb: float              # F, plane capacitance at the board (BGA) node
    Rpkg: float            # ohm, package + BGA path from board node to die
    Lpkg: float            # H
    Cdie: float            # F, on-die + in-package capacitance at the die node

    def active(self):
        return tuple(b for b in self.branches if b.n > 0)

    def with_counts(self, **counts):
        br = tuple(Branch(b.name, b.R, b.L, b.C, counts.get(b.name, b.n))
                   for b in self.branches)
        return PDN(br, self.Cb, self.Rpkg, self.Lpkg, self.Cdie)

    def board_impedance(self, f):
        """Z at the board node with the package and die removed."""
        w = 2 * np.pi * np.asarray(f, dtype=float)
        Y = 1j * w * self.Cb
        for b in self.active():
            Y = Y + 1.0 / b.impedance(w)
        return 1.0 / Y

    def impedance(self, f):
        """Z(f) seen by the die: Cdie || (Rpkg + j w Lpkg + Z_board)."""
        w = 2 * np.pi * np.asarray(f, dtype=float)
        zpath = self.Rpkg + 1j * w * self.Lpkg + self.board_impedance(f)
        return 1.0 / (1j * w * self.Cdie + 1.0 / zpath)

    def state_space(self):
        """A, B, C with input i_load (drawn at the die) and output droop
        d = -v_die. State order: branch states, i_pkg, v_board, v_die."""
        br = self.active()
        idx, k = [], 0
        for b in br:
            has_c = np.isfinite(b.lumped()[2])
            idx.append((k, k + 1 if has_c else None))
            k += 2 if has_c else 1
        ip, vb, vd = k, k + 1, k + 2
        n = k + 3
        A = np.zeros((n, n))
        for b, (ii, ic) in zip(br, idx):
            R, L, C = b.lumped()
            A[ii, ii] = -R / L
            A[ii, vb] = 1.0 / L
            A[vb, ii] = -1.0 / self.Cb
            if ic is not None:
                A[ii, ic] = -1.0 / L
                A[ic, ii] = 1.0 / C
        # package: Lpkg di/dt = v_die - Rpkg i - v_board, i flows die -> board
        A[ip, ip] = -self.Rpkg / self.Lpkg
        A[ip, vd] = 1.0 / self.Lpkg
        A[ip, vb] = -1.0 / self.Lpkg
        A[vb, ip] = 1.0 / self.Cb
        A[vd, ip] = -1.0 / self.Cdie
        B = np.zeros(n)
        B[vd] = -1.0 / self.Cdie
        Cout = np.zeros(n)
        Cout[vd] = -1.0
        return A, B, Cout

    def dc_resistance(self):
        """Z(0): the VRM resistance(s) plus the package."""
        g = sum(1.0 / b.lumped()[0] for b in self.active()
                if not np.isfinite(b.lumped()[2]))
        return 1.0 / g + self.Rpkg


class ImpulseResponse:
    """z(t) = C e^{At} B as a sum of modes, evaluated exactly at any t."""

    def __init__(self, pdn):
        A, B, C = pdn.state_space()
        lam, V = np.linalg.eig(A)
        self.lam = lam
        self.res = (C @ V) * solve(V, B)       # residues r_k, z = sum r_k e^{lam_k t}
        self.tau_slow = 1.0 / np.min(-lam.real)
        self.tau_fast = 1.0 / np.max(np.abs(lam))

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.empty(t.shape)
        for s in range(0, t.size, 200_000):
            tt = t[s:s + 200_000]
            out[s:s + 200_000] = (np.exp(np.outer(tt, self.lam)) @ self.res).real
        return out

    def integral(self, t):
        """int_0^t z = sum r_k (e^{lam t} - 1)/lam, i.e. the unit-step droop."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return ((np.expm1(np.outer(t, self.lam)) / self.lam) @ self.res).real

    def zero_crossings(self, t_end, pts_per_fast=8):
        """Sign changes of z on [0, t_end], each refined by bisection to 1e-15 s.

        The grid is geometric in two pieces: fine (tau_fast / pts) out to
        2000 tau_fast, then log-spaced, which resolves every lobe because the
        oscillatory modes that survive past the fine region are the slow ones.
        """
        h = self.tau_fast / pts_per_fast
        t1 = min(t_end, 4000 * self.tau_fast)
        grid = np.arange(0.0, t1, h)
        if t_end > t1:
            grid = np.concatenate([grid, np.geomspace(t1, t_end, 20000)])
        zv = self(grid)
        roots = []
        for i in np.nonzero(np.signbit(zv[:-1]) != np.signbit(zv[1:]))[0]:
            a, b = grid[i], grid[i + 1]
            fa = zv[i]
            for _ in range(80):
                m = 0.5 * (a + b)
                fm = self(m)[0]
                if np.signbit(fm) == np.signbit(fa):
                    a, fa = m, fm
                else:
                    b = m
                if b - a < 1e-15:
                    break
            roots.append(0.5 * (a + b))
        return np.array(roots)

    def lobe_areas(self, t_end):
        """Signed areas of z between consecutive zero crossings, exactly
        from the closed-form integral, plus the tail after the last root."""
        edges = np.concatenate([[0.0], self.zero_crossings(t_end), [t_end]])
        S = self.integral(edges)
        return np.diff(S), edges


def worst_case_droop(pdn, dI, t_end=None):
    """Reverse pulse technique: over all loads with 0 <= i(t) <= dI that start
    from idle, the largest droop is dI int max(z, 0), reached by drawing dI
    exactly while z(T - t) > 0. The largest overshoot is dI int max(-z, 0)
    and the largest peak-to-peak swing is dI int |z|.
    """
    h = ImpulseResponse(pdn)
    if t_end is None:
        t_end = 40.0 * h.tau_slow
    areas, edges = h.lobe_areas(t_end)
    pos = areas[areas > 0].sum()
    neg = -areas[areas < 0].sum()
    return dict(droop=dI * pos, overshoot=dI * neg, p2p=dI * (pos + neg),
                areas=areas, edges=edges, h=h)


def fast_worst_case(pdn, dI, pts_per_fast=6, n_log=6000):
    """Screening version of worst_case_droop: trapezoid of max(z, 0) on a
    fine uniform grid followed by a geometric one. Crossings cost O(h^2)."""
    h = ImpulseResponse(pdn)
    hf = h.tau_fast / pts_per_fast
    t1 = 2000 * h.tau_fast
    t = np.concatenate([np.arange(0.0, t1, hf),
                        np.geomspace(t1, 40.0 * h.tau_slow, n_log)])
    z = h(t)
    return dI * np.trapezoid(np.maximum(z, 0.0), t)


def step_droop(pdn, dI, t_end=None, n=200_000):
    """Peak droop for a single 0 -> dI step: dI max_t int_0^t z."""
    h = ImpulseResponse(pdn)
    if t_end is None:
        t_end = 20.0 * h.tau_slow
    t = np.concatenate([np.linspace(0, 2000 * h.tau_fast, n),
                        np.geomspace(2000 * h.tau_fast, t_end, n)])
    s = h.integral(t)
    k = np.argmax(s)
    return dI * s[k], t[k]


def simulate_piecewise(pdn, switch_times, levels, t_end):
    """Droop at t_end for a piecewise-constant load, propagated exactly with
    matrix exponentials segment by segment (independent of the modal sums):

        x(t + h) = e^{Ah} x + A^{-1} (e^{Ah} - I) B u
    """
    A, B, C = pdn.state_space()
    n = A.shape[0]
    x = np.zeros(n)
    times = np.concatenate([[0.0], switch_times, [t_end]])
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = A
    M[:n, n] = B
    for k in range(len(times) - 1):
        hseg = times[k + 1] - times[k]
        E = expm(M * hseg)                 # [[e^{Ah}, int_0^h e^{As} ds B], [0, 1]]
        x = E[:n, :n] @ x + E[:n, n] * levels[k]
    return C @ x


def worst_case_pattern(res, dI):
    """Load that attains the reverse-pulse bound at T = t_end: i(t) = dI while
    z(T - t) > 0. Lobe k of z covers tau in [e_k, e_{k+1}], i.e. load time
    [T - e_{k+1}, T - e_k]."""
    edges, areas = res["edges"], res["areas"]
    T = edges[-1]
    seg_start = (T - edges[::-1])[:-1]          # increasing load times
    on = (areas > 0)[::-1]
    return seg_start[1:], np.where(on, dI, 0.0), T


def parallel_rlc_rpt(R, L, C):
    """Closed form for a parallel R || L || C tank (underdamped):
    z(t) = (1/C) e^{-a t} (cos wd t - (a/wd) sin wd t) = d/dt[e^{-a t} sin(wd t)]/(C wd).

    int |z| is the total variation of g = e^{-a t} sin(wd t)/(C wd). The
    extrema alternate in sign with ratio r = exp(-a pi / wd), giving
        int max(z, 0) = int max(-z, 0) = g1 / (1 - r),
        g1 = e^{-a t1} sin(wd t1) / (C wd),  t1 = atan(wd / a) / wd.
    """
    a = 1.0 / (2 * R * C)
    w0 = 1.0 / np.sqrt(L * C)
    wd = np.sqrt(w0**2 - a**2)
    t1 = np.arctan2(wd, a) / wd
    g1 = np.exp(-a * t1) * np.sin(wd * t1) / (C * wd)
    r = np.exp(-a * np.pi / wd)
    return g1 / (1 - r)


def antiresonance_estimate(L1, C2, Rsum):
    """Parallel tank formed by the inductive tail of one stage (L1) and the
    capacitance of the next (C2): f = 1/(2 pi sqrt(L1 C2)), |Z| ~ (L1/C2)/Rsum."""
    return 1.0 / (2 * np.pi * np.sqrt(L1 * C2)), (L1 / C2) / Rsum
