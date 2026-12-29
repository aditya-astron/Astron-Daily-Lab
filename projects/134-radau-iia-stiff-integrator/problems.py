# Astron Built this AP
# Project 134 | Numerical methods | Radau IIA stiff integrator for chemical kinetics and spacecraft thermal networks
# Author: Aditya (aditya-astron)
# Date: 2026-12-29 IST
#
# Test problems with analytic Jacobians.

import numpy as np

SIGMA = 5.670374419e-8


# Robertson (1966) autocatalytic kinetics: rate constants span 9 decades,
# the standard stiff benchmark. y1 + y2 + y3 = 1 is a linear invariant that
# every Runge-Kutta method preserves exactly.
def rober_f(t, y):
    y1, y2, y3 = y
    return np.array([-0.04 * y1 + 1e4 * y2 * y3,
                     0.04 * y1 - 1e4 * y2 * y3 - 3e7 * y2 * y2,
                     3e7 * y2 * y2])


def rober_jac(t, y):
    y1, y2, y3 = y
    return np.array([[-0.04, 1e4 * y3, 1e4 * y2],
                     [0.04, -1e4 * y3 - 6e7 * y2, -1e4 * y2],
                     [0.0, 6e7 * y2, 0.0]])


ROBER_Y0 = np.array([1.0, 0.0, 0.0])
# IVPtestset (Mazzia & Magherini, Bari) reference at t = 1e11.
ROBER_REF_1E11 = np.array([0.2083340149701255e-07,
                           0.8333360770334713e-13,
                           0.9999999791665050e+00])


# Prothero-Robinson: y' = lam (y - g) + g', exact y = g = sin t. With
# h*lam -> -inf the error is governed by the stage order, not the
# classical order.
def pr_problem(lam):
    f = lambda t, y: np.array([lam * (y[0] - np.sin(t)) + np.cos(t)])
    j = lambda t, y: np.array([[lam]])
    return f, j


# Spacecraft thermal network in a 5400 s LEO orbit. Two massive nodes
# (radiator panel, electronics box) and two tiny ones (a 0.2 g thermistor
# bead epoxied to the box, a Kapton film heater on the battery) that settle
# in fractions of a second. Explicit integrators are held to the bead time
# constant for the whole day; an L-stable implicit one is not.
class ThermalNetwork:
    names = ["radiator", "ebox", "bead", "heater", "battery"]

    def __init__(self):
        self.Cap = np.array([4500.0, 2200.0, 0.08, 0.6, 3500.0])     # J/K
        n = 5
        G = np.zeros((n, n))                                         # W/K
        def link(i, j, g):
            G[i, j] = G[j, i] = g
        link(0, 1, 1.8)     # box to radiator via doubler
        link(1, 2, 0.9)     # bead epoxy bond
        link(3, 4, 6.0)     # film heater bonded to battery case
        link(1, 4, 0.35)    # battery bracket
        link(0, 4, 0.25)
        self.G = G
        self.area = 0.9                                              # m^2
        self.eps, self.alpha = 0.84, 0.18
        self.period = 5400.0
        self.ecl_start = 3300.0                                      # s, eclipse from here to period end
        self.q_ebox = 35.0                                           # W
        self.T_set, self.k_heater, self.P_max = 278.15, 12.0, 15.0   # proportional heater

    def lit(self, t):
        # Smooth, periodic sunlit indicator: s > 0 on the sunlit arc. The
        # tanh width gives ~10 s edges, close to a real LEO penumbra, and
        # keeps f smooth so step control sees no discontinuity.
        P, D = self.period, self.ecl_start
        s = np.cos(2 * np.pi * (t - D / 2) / P) - np.cos(np.pi * D / P)
        return 0.5 * (1 + np.tanh(s / 5.5e-3))

    def q_ext(self, t):
        # Sun on the radiator at 60 deg incidence plus orbit-averaged Earth IR.
        return self.lit(t) * self.alpha * self.area * 1361.0 * 0.5 \
            + self.eps * self.area * 60.0

    def heater_power(self, T_batt):
        # Smooth saturated controller: P = Pmax/2 (1 + tanh(2k (Tset - T)/Pmax)),
        # slope -k at the set point. Returns (P, dP/dT).
        x = self.k_heater * (self.T_set - T_batt) / self.P_max
        sp = 0.5 * (1 + np.tanh(2 * x))           # smooth gate 0..1
        return self.P_max * sp, -self.k_heater * (1 - np.tanh(2 * x) ** 2)

    def f(self, t, T):
        G = self.G
        q = G @ T - G.sum(axis=1) * T              # sum_j G_ij (T_j - T_i)
        q[0] += self.q_ext(t) - self.eps * SIGMA * self.area * T[0] ** 4
        q[1] += self.q_ebox
        P, _ = self.heater_power(T[4])
        q[3] += P
        return q / self.Cap

    def jac(self, t, T):
        G = self.G
        Jm = G - np.diag(G.sum(axis=1))
        Jm[0, 0] -= 4 * self.eps * SIGMA * self.area * T[0] ** 3
        _, dP = self.heater_power(T[4])
        Jm[3, 4] += dP
        return Jm / self.Cap[:, None]

    def f_reduced(self, t, T3):
        # The two fast nodes treated as arithmetic (zero-capacitance) nodes,
        # as SINDA-style thermal codes do. The bead carries no load, so it sits
        # at the box temperature; the heater film passes P straight into the
        # battery. States: radiator, ebox, battery.
        T = np.array([T3[0], T3[1], T3[1], 0.0, T3[2]])
        P, _ = self.heater_power(T3[2])
        T[3] = T3[2] + P / self.G[3, 4]
        return self.f(t, T)[[0, 1, 4]]
