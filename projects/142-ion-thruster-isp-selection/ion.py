# Astron Built this AP
# Project 142 | Rocket propulsion and staging | Gridded ion thruster Isp selection for a power-limited cargo tug
# Author: Aditya (aditya-astron)
# Date: 2027-01-02 IST
#
# Thruster model (Goebel and Katz, ch. 2) and the mission sizing that picks the
# beam voltage. All SI units except where a name says otherwise.

import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar

E = 1.602176634e-19            # C
AMU = 1.66053906660e-27        # kg
M_XE = 131.293 * AMU           # kg
G0 = 9.80665                   # m/s^2
KB = 1.380649e-23              # J/K
# 1 sccm is a molar flow at 273.15 K and 101325 Pa.
SCCM = 101325.0 * 1e-6 / 60.0 / (KB * 273.15)   # particles/s per sccm


def sccm_to_kgs(sccm):
    return sccm * SCCM * M_XE


def sccm_to_amps(sccm):
    """Flow expressed as the equivalent singly charged current."""
    return sccm * SCCM * E


def doubles_thrust_factor(r):
    """alpha = (I+ + I++/sqrt2)/(I+ + I++), r = I++/I+.

    A doubly charged ion carries twice the charge through the same voltage, so it
    gets sqrt2 times the velocity of a single but counts twice in the beam current."""
    return (1.0 + r / math.sqrt(2.0)) / (1.0 + r)


def doubles_mass_factor(r):
    """alpha_m = (1 + r/2)/(1 + r): fraction of beam-current-equivalent atoms
    actually present, since each double is one atom for two charges."""
    return (1.0 + 0.5 * r) / (1.0 + r)


class Thruster:
    """A 30 cm class xenon gridded thruster.

    eps_b    discharge loss, W per beam ampere
    p_fixed  cathode keeper, neutralizer and accel drain power, W
    r_dd     I++/I+ ratio
    f_t      beam divergence thrust factor (cosine loss)
    eta_m    total mass utilisation including both cathode flows (beam
             equivalent atoms / all atoms), used by the sizing model
    perveance  P in I_max = P V_T^1.5 for the whole grid set, A/V^1.5
    i_dis    beam current the discharge chamber can sustain, A
    r_min    smallest net-to-total voltage ratio Vb/V_T allowed (accel grid
             erosion and electron backstreaming set this)
    """

    def __init__(self, eps_b=180.0, p_fixed=40.0, r_dd=0.10, f_t=0.98,
                 eta_m=0.80, perveance=None, i_dis=1.76, r_min=0.70,
                 mass=27.0):
        self.eps_b = eps_b
        self.p_fixed = p_fixed
        self.r_dd = r_dd
        self.f_t = f_t
        self.eta_m = eta_m
        # Calibrated so the NSTAR full-power point (1.76 A at 1100 + 180 V)
        # sits exactly on the perveance limit.
        self.perveance = perveance if perveance is not None else 1.76 / 1280.0 ** 1.5
        self.i_dis = i_dis
        self.r_min = r_min
        self.mass = mass        # thruster + PPU + gimbal string, kg

    @property
    def gamma(self):
        return doubles_thrust_factor(self.r_dd) * self.f_t

    def beam_velocity(self, vb):
        return math.sqrt(2.0 * E * vb / M_XE)

    def max_beam_current(self, vb):
        """Perveance limit at the lowest allowed Vb/V_T, capped by the chamber."""
        vt = vb / self.r_min
        return min(self.perveance * vt ** 1.5, self.i_dis)

    def operate(self, ib, vb, mdot=None):
        """Operating point at beam current ib and beam voltage vb.

        mdot: total xenon flow, kg/s; if None it follows from eta_m."""
        ions_kgs = ib * M_XE / E * doubles_mass_factor(self.r_dd)
        if mdot is None:
            mdot = ions_kgs / self.eta_m
        thrust = self.gamma * ib * M_XE / E * self.beam_velocity(vb)
        p_in = ib * (vb + self.eps_b) + self.p_fixed
        isp = thrust / (mdot * G0)
        eta = thrust ** 2 / (2.0 * mdot * p_in)
        return dict(ib=ib, vb=vb, mdot=mdot, thrust=thrust, p_in=p_in,
                    isp=isp, c=isp * G0, eta=eta)

    def full(self, vb):
        return self.operate(self.max_beam_current(vb), vb)

    @property
    def k_c(self):
        """c = k_c v_b with k_c = gamma eta_m / alpha_m."""
        return self.gamma * self.eta_m / doubles_mass_factor(self.r_dd)

    def eta_max(self):
        """Efficiency as Vb -> infinity: gamma k_c."""
        return self.gamma * self.k_c

    def loss_velocity(self):
        """v_L in eta = eta_max / (1 + v_L^2/c^2).

        With p_fixed = 0, eta = eta_max Vb/(Vb + eps_b) and eps_b/Vb =
        (2 e eps_b / M) k_c^2 / c^2, so v_L = k_c sqrt(2 e eps_b / M)."""
        return self.k_c * math.sqrt(2.0 * E * self.eps_b / M_XE)


# ---------------------------------------------------------------- mission --

def stuhlinger_payload(c, dv, vc):
    """Payload fraction with constant efficiency and power-plant mass alpha P:
    f = e^-x - (c/vc)^2 (1 - e^-x), x = dv/c, vc = sqrt(2 eta t / alpha)."""
    x = dv / c
    return math.exp(-x) - (c / vc) ** 2 * (1.0 - math.exp(-x))


def stuhlinger_limit():
    """Largest dv/vc any c can reach (payload -> 0) and the c/vc that reaches it.

    f = 0 gives dv/vc = u ln(1 + 1/u^2) with u = c/vc; maximise over u."""
    g = lambda u: u * math.log1p(1.0 / u ** 2)
    dg = lambda u: math.log1p(1.0 / u ** 2) - 2.0 / (u ** 2 + 1.0)
    u = brentq(dg, 0.1, 2.0, xtol=1e-14)
    return g(u), u


class Mission:
    """Fixed initial mass, delta-v and thrust time; the power level follows
    from the propellant flow the chosen Isp needs."""

    def __init__(self, m0, dv, t_burn, alpha_kg_per_w, k_tank=0.05):
        self.m0 = m0
        self.dv = dv
        self.t = t_burn
        self.alpha = alpha_kg_per_w
        self.k_tank = k_tank

    def size_const_eta(self, c, eta):
        """Classical sizing: any c, fixed efficiency, power plant only."""
        mp = self.m0 * (1.0 - math.exp(-self.dv / c))
        power = (mp / self.t) * c ** 2 / (2.0 * eta)
        return dict(c=c, isp=c / G0, mp=mp, power=power,
                    mpl=self.m0 - mp * (1.0 + self.k_tank) - self.alpha * power)

    def best_const_eta(self, eta):
        res = minimize_scalar(lambda c: -self.size_const_eta(c, eta)["mpl"],
                              bounds=(2e3, 2e5), method="bounded",
                              options=dict(xatol=1e-6))
        return self.size_const_eta(res.x, eta)

    def size(self, thr, vb, integer=True, thruster_mass=True):
        op = thr.full(vb)
        mp = self.m0 * (1.0 - math.exp(-self.dv / op["c"]))
        mdot = mp / self.t
        n_cont = mdot / op["mdot"]
        if integer:
            n = max(1, math.ceil(n_cont - 1e-12))
            # Spread the flow over n thrusters at the same Vb (current throttled).
            ib = op["ib"] * n_cont / n
            op_n = thr.operate(ib, vb)
            power = n * op_n["p_in"]
        else:
            n = n_cont
            power = n_cont * op["p_in"]
        m_str = n * thr.mass if thruster_mass else 0.0
        mpl = self.m0 - mp * (1.0 + self.k_tank) - self.alpha * power - m_str
        return dict(vb=vb, isp=op["isp"], eta=op["eta"], ib_max=op["ib"],
                    mp=mp, n=n, n_cont=n_cont, power=power, m_strings=m_str,
                    m_power=self.alpha * power, mpl=mpl)

    def best(self, thr, vb_lo=200.0, vb_hi=6000.0, **kw):
        """Grid scan then bounded refinement; the integer model is piecewise so
        the refinement runs inside the best grid cell."""
        vbs = np.geomspace(vb_lo, vb_hi, 1200)
        pl = np.array([self.size(thr, v, **kw)["mpl"] for v in vbs])
        i = int(np.argmax(pl))
        lo, hi = vbs[max(i - 1, 0)], vbs[min(i + 1, len(vbs) - 1)]
        res = minimize_scalar(lambda v: -self.size(thr, v, **kw)["mpl"],
                              bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-6))
        v = res.x if -res.fun >= pl[i] else vbs[i]
        return self.size(thr, v, **kw)
