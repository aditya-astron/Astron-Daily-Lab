# Astron Built this AP
# Project 091 | Rocket propulsion | LOX/LH2 equilibrium combustion and shifting vs frozen nozzle expansion
# Author: Aditya (aditya-astron)
# Date: 2026-12-10 IST
"""Ideal rocket performance from an equilibrium chamber.

Infinite-area combustor (chamber velocity zero), adiabatic, isentropic,
one-dimensional flow. Along the nozzle

    h(P) + u^2/2 = h0,   s(P) = s0,   G(P) = rho u = mdot / A

and the throat is where G peaks, which is also where u equals the sound
speed of the process being followed:

    shifting:  a^2 = (dP/drho)_s with composition re-equilibrated
    frozen:    a^2 = gamma_f R T / M with gamma_f = cp_f / (cp_f - R/M)

The code finds the throat from u = a and the tests confirm G is maximal
there, which checks the sound speed and the state solver against each other.

Exit for area ratio eps: G(Pe) = G_t / eps on the supersonic branch.

    c*     = Pc / G_t
    Isp_v  = (u_e + Pe / (rho_e u_e)) / g0      (vacuum)
    CF_v   = Isp_v g0 / c*
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from equilibrium import (HO, R, State, equilibrate_HP, equilibrate_SP, frozen_SP,
                         propellant)

G0 = 9.80665
MODES = ("shifting", "frozen", "frozen_throat")


@dataclass
class Station:
    state: State
    u: float

    @property
    def P(self):
        return self.state.P

    @property
    def T(self):
        return self.state.T

    @property
    def G(self):
        return self.state.rho * self.u


class Nozzle:
    """Isentropic expansion from an HP-equilibrium chamber.

    mode = "shifting":      equilibrium all the way
           "frozen":        composition fixed at the chamber value
           "frozen_throat": equilibrium to the throat, frozen after it
    """

    def __init__(self, of, Pc, mode="shifting", sp=HO, h_fuel=None, h_ox=None, b=None, h0=None):
        if mode not in MODES:
            raise ValueError(mode)
        if b is None:
            kw = {}
            if h_fuel is not None:
                kw["h_fuel"] = h_fuel
            if h_ox is not None:
                kw["h_ox"] = h_ox
            b, h0 = propellant(of, sp, **kw)
        self.sp, self.b, self.h0, self.of, self.Pc, self.mode = sp, b, h0, of, Pc, mode
        self.chamber = equilibrate_HP(sp, h0, Pc, b)
        self.s0 = self.chamber.s
        self._frozen_from = self.chamber if mode == "frozen" else None
        self.throat = self._find_throat()
        if mode == "frozen_throat":
            self._frozen_from = self.throat.state

    # -- states along the expansion --------------------------------------
    def _equilibrium(self, P):
        return equilibrate_SP(self.sp, self.s0, P, self.b)

    def state(self, P):
        if self._frozen_from is not None and P <= self._frozen_from.P:
            return frozen_SP(self._frozen_from, self.s0, P)
        return self._equilibrium(P)

    def station(self, P):
        st = self.state(P)
        dh = self.h0 - st.h
        return Station(st, np.sqrt(2.0 * max(dh, 0.0)))

    def sound_speed(self, P):
        """Sound speed of the process in force at P."""
        frozen = self._frozen_from is not None and P <= self._frozen_from.P
        if frozen:
            return self.state(P).a_frozen
        d = 1e-4
        r_hi = self._equilibrium(P * (1 + d)).rho
        r_lo = self._equilibrium(P * (1 - d)).rho
        return np.sqrt(2 * d * P / (r_hi - r_lo))

    def _find_throat(self):
        # Before the throat is known, frozen_throat behaves as shifting.
        def f(P):
            return self.station(P).u - self.sound_speed(P)
        Pt = brentq(f, 0.40 * self.Pc, 0.80 * self.Pc, xtol=1e-12 * self.Pc, rtol=1e-14)
        return self.station(Pt)

    # -- performance ------------------------------------------------------
    @property
    def cstar(self):
        return self.Pc / self.throat.G

    def exit_for_area_ratio(self, eps):
        target = self.throat.G / eps
        # Walk down from the throat until the flux drops below the target so
        # the bracket never reaches temperatures outside the property fits.
        hi = np.log(self.throat.P * (1 - 1e-9))
        lo = hi
        while self.station(np.exp(lo)).G > target:
            hi, lo = lo, lo - np.log(4.0)
        lnP = brentq(lambda q: self.station(np.exp(q)).G - target, lo, hi, xtol=1e-14, rtol=1e-15)
        return self.station(np.exp(lnP))

    def isp_vac(self, eps):
        e = self.exit_for_area_ratio(eps)
        return (e.u + e.P / (e.state.rho * e.u)) / G0

    def isp_matched(self, Pe):
        """Isp with the nozzle expanded exactly to ambient Pe (no pressure term)."""
        return self.station(Pe).u / G0

    def area_ratio(self, Pe):
        return self.throat.G / self.station(Pe).G


def no_dissociation_temperature(of, Pc, sp=HO):
    """Adiabatic temperature if the products were only H2O plus the excess
    H2 or O2: the upper bound dissociation pulls down from."""
    b, h0 = propellant(of, sp)
    iH, iO = sp.elements.index("H"), sp.elements.index("O")
    n = np.zeros(len(sp.names))
    n_w = min(b[iH] / 2, b[iO])
    n[sp.index("H2O")] = n_w
    n[sp.index("H2")] = b[iH] / 2 - n_w
    n[sp.index("O2")] = (b[iO] - n_w) / 2
    return brentq(lambda T: State(sp, T, Pc, n).h - h0, 300.0, 9000.0, xtol=1e-10)
