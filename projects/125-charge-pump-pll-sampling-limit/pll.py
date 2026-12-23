# Astron Built this AP
# Project 125 | Electronics and circuit analysis | Charge-pump PLL sampling limit for a frequency synthesizer
# Author: Aditya (aditya-astron)
# Date: 2026-12-23 IST
"""
Charge-pump PLL: continuous-time loop design against the exact sampled loop.

A phase-frequency detector (PFD) with a charge pump only acts once per
reference period: it puts a charge q_n = Icp T e_n / (2 pi) into the loop
filter, where e_n is the phase error at reference edge n. The usual design
treats this as a continuous gain Icp / (2 pi), which is fine while the
crossover wc is small against the reference w_ref = 2 pi / T. This module
builds both models and an event-driven simulation of the real tri-state PFD
so the gap can be measured rather than guessed.

Loop filters (Kv in rad/s/V acting on the VCO, divider N):

  2nd order:  series R + C              Z(s) = (1 + s tau2) / (s C)
  3rd order:  C1 shunt, R + C2 series   Z(s) = (1 + s tau2) / (s Ct (1 + s tau1))
              tau2 = R C2, tau1 = R C1 C2 / Ct, Ct = C1 + C2

  L(s) = Icp Kv Z(s) / (2 pi N s)

State space, y' = A y + b i, theta = c y, where theta is the divided VCO
phase deviation (rad at the reference rate):

  2nd order:  y = [vC, theta],     vC' = i / C,  theta' = Kv (vC + R i) / N
  3rd order:  y = [v, u, theta],   C1 v' = i - (v - u)/R,  C2 u' = (v - u)/R,
                                   theta' = Kv v / N

Exact sampled loop (charge pulse shorter than T, so an impulse in the limit
of small error):

  x_{n+1} = Phi (x_n + b q_n),  Phi = exp(A T),  q_n = K1 e_n,  K1 = Icp T / (2 pi)
  L_d(z)  = K1 c (zI - Phi)^-1 Phi b

and by Poisson summation  L_d(e^{jwT}) = sum_k L(j(w + k w_ref)) - K1 c b / 2,
the last term non-zero only for the 2nd-order filter, whose impulse response
jumps at t = 0.

For the 2nd-order loop the characteristic polynomial is
  z^2 + (a + b - 2) z + (1 - a),  a = K tau2 T,  b = K T^2,  K = wn^2,
and Jury's test gives Gardner's (1980) limit  wn^2 < w_ref^2 / (pi (pi + w_ref tau2)).
"""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq


class Loop:
    """Linear charge-pump PLL: state matrices plus the design constants."""

    def __init__(self, A, b, c, Icp, T, Kv, N, parts):
        self.A = np.asarray(A, float)
        self.b = np.asarray(b, float)
        self.c = np.asarray(c, float)
        self.Icp, self.T, self.Kv, self.N = Icp, T, Kv, N
        self.parts = parts
        self.K1 = Icp * T / (2 * np.pi)

    # continuous approximation -------------------------------------------
    def L(self, w):
        """Continuous open-loop gain at s = j w: Kpd c (sI - A)^-1 b, Kpd = Icp/2pi."""
        s = 1j * np.atleast_1d(np.asarray(w, float))
        n = len(self.b)
        out = np.empty(s.shape, complex)
        for k, sk in enumerate(s):
            out[k] = self.c @ np.linalg.solve(sk * np.eye(n) - self.A, self.b)
        return out * self.Icp / (2 * np.pi)

    def A_cont_cl(self):
        return self.A - np.outer(self.b, self.c) * self.Icp / (2 * np.pi)

    # exact sampled loop -------------------------------------------------
    def Phi(self):
        return expm(self.A * self.T)

    def M(self):
        """Closed-loop sample-to-sample matrix x_{n+1} = M x_n (+ input)."""
        n = len(self.b)
        return self.Phi() @ (np.eye(n) - self.K1 * np.outer(self.b, self.c))

    def spectral_radius(self):
        return max(abs(np.linalg.eigvals(self.M())))

    def Ld(self, w):
        """Sampled open-loop gain at z = exp(j w T)."""
        w = np.atleast_1d(np.asarray(w, float))
        Phi = self.Phi()
        n = len(self.b)
        out = np.empty(w.shape, complex)
        for k, wk in enumerate(w):
            z = np.exp(1j * wk * self.T)
            out[k] = self.c @ np.linalg.solve(z * np.eye(n) - Phi, Phi @ self.b)
        return out * self.K1


def design_second(wc, pm_deg, Icp, Kv, N, T):
    """R-C filter with crossover wc and phase margin pm (continuous model)."""
    pm = np.radians(pm_deg)
    tau2 = np.tan(pm) / wc
    C = Icp * Kv / (2 * np.pi * N * wc**2) * np.sqrt(1 + (wc * tau2) ** 2)
    R = tau2 / C
    A = [[0, 0], [Kv / N, 0]]
    b = [1 / C, Kv * R / N]
    c = [0, 1]
    return Loop(A, b, c, Icp, T, Kv, N, dict(R=R, C=C, tau2=tau2))


def design_third(wc, pm_deg, Icp, Kv, N, T):
    """C1 || (R + C2) filter with phase peak pm placed at wc."""
    pm = np.radians(pm_deg)
    tau1 = (1 / np.cos(pm) - np.tan(pm)) / wc
    tau2 = 1 / (wc**2 * tau1)
    Ct = (Icp * Kv / (2 * np.pi * N * wc**2)
          * np.sqrt((1 + (wc * tau2) ** 2) / (1 + (wc * tau1) ** 2)))
    C1 = Ct * tau1 / tau2
    C2 = Ct - C1
    R = tau2 / C2
    A = [[-1 / (R * C1), 1 / (R * C1), 0],
         [1 / (R * C2), -1 / (R * C2), 0],
         [Kv / N, 0, 0]]
    b = [1 / C1, 0, 0]
    c = [0, 0, 1]
    return Loop(A, b, c, Icp, T, Kv, N,
                dict(R=R, C1=C1, C2=C2, tau1=tau1, tau2=tau2))


def gardner_limit_wn(T, tau2):
    """Largest stable natural frequency of the 2nd-order CP-PLL (Gardner 1980)."""
    wi = 2 * np.pi / T
    return np.sqrt(wi**2 / (np.pi * (np.pi + wi * tau2)))


def margin(Lfun, w_lo, w_hi):
    """Crossover frequency and phase margin (deg) of a loop gain function."""
    f = lambda w: np.log(abs(Lfun(w)[0]))
    wc = brentq(f, w_lo, w_hi, xtol=1e-14 * w_hi)
    ph = np.degrees(np.angle(Lfun(wc)[0]))
    return wc, 180.0 + ph


def phase_step_linear(loop, theta_r, n):
    """Exact sampled response: e_1..e_n after a reference phase step theta_r."""
    Phi = loop.Phi()
    x = np.zeros(len(loop.b))
    e = np.empty(n)
    for k in range(n):
        e[k] = theta_r - loop.c @ x
        x = Phi @ (x + loop.b * loop.K1 * e[k])
    return e


def phase_step_continuous(loop, theta_r, n):
    """Continuous-model error sampled at the same instants (step at edge 1)."""
    Acl = loop.A_cont_cl()
    m = len(loop.b)
    # augmented system: x' = Acl x + bk theta_r, theta_r constant state
    Aa = np.zeros((m + 1, m + 1))
    Aa[:m, :m] = Acl
    Aa[:m, m] = loop.b * loop.Icp / (2 * np.pi)
    F = expm(Aa * loop.T)
    xa = np.zeros(m + 1)
    xa[m] = theta_r
    e = np.empty(n)
    for k in range(n):
        e[k] = theta_r - loop.c @ xa[:m]
        xa = F @ xa
    return e


class PFDSim:
    """Event-driven tri-state PFD + charge pump + linear filter + VCO/divider.

    Between events the circuit is linear with constant pump current, so the
    state is advanced exactly with a matrix exponential; divider edges are
    found by root-finding the divided phase. The PFD resets instantly when
    both UP and DN are set (no dead zone, ideal pump).
    """

    def __init__(self, loop):
        self.loop = loop
        n = len(loop.b)
        self.n = n
        self._Aa = np.zeros((n + 1, n + 1))
        self._Aa[:n, :n] = loop.A

    def _prop(self, y, h, i):
        """Advance state y by time h with pump current i."""
        if h <= 0:
            return y.copy()
        self._Aa[:self.n, self.n] = self.loop.b * i
        F = expm(self._Aa * h)
        return F[:self.n, :self.n] @ y + F[:self.n, self.n]

    def run(self, theta_r, ncycles, ref_offset=None):
        """Phase errors e_k = 2 pi (t_div_k - t_ref_k)/T for k = 1..ncycles.

        Reference edges sit at k T - theta_r T / (2 pi) for k >= 1 (a phase
        lead of theta_r), or k T - ref_offset(k) T / (2 pi) if a function is
        given. Starts locked at t = 0 with both edges just consumed.
        """
        L = self.loop
        T = L.T
        off = ref_offset if ref_offset is not None else (lambda k: theta_r)
        y = np.zeros(self.n)
        t = 0.0
        up = dn = 0
        kr = kd = 1
        t_ref, t_div = {}, {}
        tr_next = kr * T - off(kr) * T / (2 * np.pi)
        while kr <= ncycles or kd <= ncycles:
            i = L.Icp * (up - dn)
            g = lambda h: ((t + h) / T + (L.c @ self._prop(y, h, i)) / (2 * np.pi)
                           - kd)
            h_ref = tr_next - t
            if g(h_ref) >= 0:
                # divider edge first; g is increasing (VCO frequency > 0)
                h = brentq(g, 0.0, h_ref, xtol=1e-12 * T, rtol=1e-15)
                y = self._prop(y, h, i)
                t += h
                t_div[kd] = t
                kd += 1
                if up:
                    up = 0
                else:
                    dn = 1
            else:
                y = self._prop(y, h_ref, i)
                t = tr_next
                t_ref[kr] = t
                kr += 1
                tr_next = kr * T - off(kr) * T / (2 * np.pi)
                if dn:
                    dn = 0
                else:
                    up = 1
        k = np.arange(1, ncycles + 1)
        return np.array([2 * np.pi * (t_div[j] - t_ref[j]) / T for j in k])


def stability_boundary(make, lo, hi):
    """Smallest wc/w_ref at which the sampled loop's spectral radius hits 1."""
    f = lambda r: make(r).spectral_radius() - 1.0
    return brentq(f, lo, hi, xtol=1e-12)
