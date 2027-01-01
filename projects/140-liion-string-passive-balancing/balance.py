# Astron Built this AP
# Project 140 | Spacecraft power systems | Passive cell balancing of a LEO Li-ion string
# Author: Aditya (aditya-astron)
# Date: 2027-01-01 IST
#
# An 8S Li-ion string cycles once per 95 min orbit: CC-CV charge in sunlight,
# constant-power discharge in eclipse. Every cell carries the same series
# current, so only two things move cells apart: self-discharge (a different
# leakage current per cell) and the balancer itself (a bleed resistor Rb
# switched across a cell whose terminal voltage sits more than delta above the
# lowest cell). The cell model is OCV(SOC) plus an ohmic R0; with a bleed
# resistor across the terminals
#
#     V = OCV + R0 (I - V/Rb)   ->   V = g (OCV + R0 I),   g = 1 / (1 + R0/Rb)
#
# which keeps the string equations linear in the series current I (charge > 0):
#
#     CV:  sum g_i (OCV_i + R0_i I) = V_lim
#     CP:  P = I_d (E - Rs I_d),  E = sum g OCV,  Rs = sum g R0,  I_d = -I
#
# Charge is integrated per cell as dq_i/dt = I - V_i b_i / Rb - I_leak,i with
# the currents held over each BMS update dt, so the charge ledger closes
# exactly and the balance decision (made from the previous update's voltages)
# is sampled the way a real BMS samples it.

from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator

# NMC-type open-circuit voltage at 20 C (typical datasheet shape: steep near
# empty, a shallow shelf, steepening again toward 4.2 V)
SOC_PTS = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00])
OCV_PTS = np.array([3.00, 3.35, 3.47, 3.58, 3.64, 3.69, 3.75, 3.83, 3.92, 4.00, 4.08, 4.13, 4.20])
_PCHIP = PchipInterpolator(SOC_PTS, OCV_PTS)
_BRK = np.ascontiguousarray(_PCHIP.x)
_COEF = np.ascontiguousarray(_PCHIP.c)          # (4, m): c0 (x-xk)^3 + ... + c3
_SLOPE0 = float(_PCHIP.derivative()(0.0))
_SLOPE1 = float(_PCHIP.derivative()(1.0))

# none    no balancing
# cv      terminal voltage vs lowest cell, only in the CV taper
# charge  terminal voltage vs lowest cell, whenever charging in sunlight
# ocv     IR-compensated V - R0_est I_cell, whenever charging in sunlight
# ocv-cv  IR-compensated, only in the CV taper
POLICIES = {"none": 0, "cv": 1, "charge": 2, "ocv": 3, "ocv-cv": 4}


def ocv(s):
    """Open-circuit voltage [V] of a cell at state of charge s (linear outside 0..1)."""
    s = np.asarray(s, dtype=float)
    v = _PCHIP(np.clip(s, 0.0, 1.0))
    return np.where(s < 0, OCV_PTS[0] + _SLOPE0 * s,
                    np.where(s > 1, OCV_PTS[-1] + _SLOPE1 * (s - 1), v))


def docv(s):
    """dOCV/dSOC [V per unit SOC]."""
    return _PCHIP.derivative()(np.clip(s, 0.0, 1.0))


def soc_from_ocv(v):
    """Inverse of ocv() on 0..1 (PCHIP keeps the table monotone)."""
    lo, hi = np.zeros_like(np.asarray(v, float)), np.ones_like(np.asarray(v, float))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        up = ocv(mid) < v
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


@njit(cache=True)
def _ocv_nb(s, brk, coef, s0, s1):
    if s <= 0.0:
        return coef[3, 0] + s0 * s
    if s >= 1.0:
        m = brk.shape[0] - 2
        h = brk[m + 1] - brk[m]
        v1 = ((coef[0, m] * h + coef[1, m]) * h + coef[2, m]) * h + coef[3, m]
        return v1 + s1 * (s - 1.0)
    k = np.searchsorted(brk, s, side="right") - 1
    if k > brk.shape[0] - 2:
        k = brk.shape[0] - 2
    x = s - brk[k]
    return ((coef[0, k] * x + coef[1, k]) * x + coef[2, k]) * x + coef[3, k]


@dataclass
class String:
    """Cell parameters for one series string (arrays of length n)."""
    cap_ah: np.ndarray
    r0: np.ndarray
    i_leak: np.ndarray
    n: int = field(init=False)

    def __post_init__(self):
        self.cap_ah = np.asarray(self.cap_ah, float)
        self.r0 = np.asarray(self.r0, float)
        self.i_leak = np.asarray(self.i_leak, float)
        self.n = self.cap_ah.size


@dataclass
class Orbit:
    period_s: float = 95 * 60.0
    sun_s: float = 60 * 60.0
    i_charge: float = 2.0          # CC charge current [A]
    v_cell_lim: float = 4.10       # EOC voltage per cell (reduced for cycle life)
    p_eclipse: float = 80.0        # eclipse bus load [W]


@dataclass
class Balancer:
    policy: str = "cv"             # see POLICY_NOTES
    r_bleed: float = 100.0         # [ohm]
    delta: float = 0.005           # [V] above the lowest cell before bleeding
    r0_est: np.ndarray = None      # R0 the "ocv" policy subtracts; None = the true values


def reference_string():
    """8S1P of nominal 5 Ah cells with a realistic lot spread.

    Capacity +-2 %, R0 +-15 % about 40 mohm, self-discharge 0.08-0.30 mA
    (1.2-4.3 % per month at 5 Ah). Fixed values so every run is reproducible.
    """
    cap = 5.0 * np.array([1.012, 0.985, 1.004, 0.992, 1.018, 0.981, 0.997, 1.009])
    r0 = 0.040 * np.array([1.05, 0.88, 1.15, 0.97, 0.90, 1.12, 1.01, 0.93])
    leak = 1e-3 * np.array([0.12, 0.30, 0.08, 0.19, 0.15, 0.26, 0.10, 0.22])
    return String(cap, r0, leak)


@njit(cache=True)
def _simulate(q0, cap, r0, leak, n_orbits, dt, n_orb, n_sun, i_c, v_lim_cell, p_ecl,
              policy, rb, delta, r0_est, brk, coef, s0, s1):
    n = q0.shape[0]
    q = q0.copy()
    mprev = np.zeros(n)                   # what the BMS compares: V, or V - R0_est I_cell
    ocv_ = np.zeros(n)
    g = np.ones(n)
    b = np.zeros(n)
    v = np.zeros(n)
    q_top = np.zeros((n_orbits, n))       # end of sunlight
    v_eod = np.zeros((n_orbits, n))       # end of eclipse, under load
    q_bleed = np.zeros((n_orbits, n))     # Ah bled per orbit
    q_leak = np.zeros((n_orbits, n))
    q_in = np.zeros(n_orbits)             # net series charge per orbit (Ah)
    t_cv = np.zeros(n_orbits)
    t_bal = np.zeros((n_orbits, n))       # s with bleed switched on
    i_tr = np.zeros(n_orb)                # last orbit: series current
    cv_tr = np.zeros(n_orb)               # last orbit: 1 while in CV
    v_lim = v_lim_cell * n
    have_prev = False
    for k in range(n_orbits):
        in_cv = False
        for j in range(n_orb):
            sun = j < n_sun
            for i in range(n):
                ocv_[i] = _ocv_nb(q[i] / cap[i], brk, coef, s0, s1)
            allow = sun and (policy == 2 or policy == 3 or ((policy == 1 or policy == 4) and in_cv))
            mmin = 1e9
            for i in range(n):
                if mprev[i] < mmin:
                    mmin = mprev[i]
            for i in range(n):
                b[i] = 1.0 if (allow and have_prev and mprev[i] - mmin > delta) else 0.0
                g[i] = 1.0 / (1.0 + r0[i] * b[i] / rb)
            e = 0.0
            rs = 0.0
            for i in range(n):
                e += g[i] * ocv_[i]
                rs += g[i] * r0[i]
            if sun:
                cur = i_c
                if in_cv or e + rs * i_c > v_lim:
                    cur = min(i_c, (v_lim - e) / rs)
                    in_cv = True
            else:
                cur = -(e - np.sqrt(e * e - 4.0 * rs * p_ecl)) / (2.0 * rs)
            for i in range(n):
                v[i] = g[i] * (ocv_[i] + r0[i] * cur)
                ib = b[i] * v[i] / rb
                q[i] += dt / 3600.0 * (cur - ib - leak[i])
                q_bleed[k, i] += dt / 3600.0 * ib
                q_leak[k, i] += dt / 3600.0 * leak[i]
                t_bal[k, i] += dt * b[i]
                mprev[i] = v[i] - r0_est[i] * (cur - ib) if policy >= 3 else v[i]
            have_prev = True
            q_in[k] += dt / 3600.0 * cur
            if k == n_orbits - 1:
                i_tr[j] = cur
                cv_tr[j] = 1.0 if (sun and in_cv) else 0.0
            if sun and in_cv:
                t_cv[k] += dt
            if j == n_sun - 1:
                q_top[k, :] = q
        v_eod[k, :] = v
    return q, q_top, v_eod, q_bleed, q_leak, q_in, t_cv, t_bal, i_tr, cv_tr


def simulate(string, q0, days, orbit=Orbit(), bal=Balancer(), dt=10.0):
    """Run whole orbits from the start of sunlight. Returns a dict of per-orbit records."""
    n_orb = int(round(orbit.period_s / dt))
    n_sun = int(round(orbit.sun_s / dt))
    if abs(n_orb * dt - orbit.period_s) > 1e-9 or abs(n_sun * dt - orbit.sun_s) > 1e-9:
        raise ValueError("dt must divide the orbit and sunlit durations")
    n_orbits = int(round(days * 86400.0 / orbit.period_s))
    out = _simulate(np.asarray(q0, float), string.cap_ah, string.r0, string.i_leak,
                    n_orbits, dt, n_orb, n_sun, orbit.i_charge, orbit.v_cell_lim,
                    orbit.p_eclipse, POLICIES[bal.policy], bal.r_bleed, bal.delta,
                    string.r0 if bal.r0_est is None else np.asarray(bal.r0_est, float),
                    _BRK, _COEF, _SLOPE0, _SLOPE1)
    keys = ("q", "q_top", "v_eod", "q_bleed", "q_leak", "q_in", "t_cv", "t_bal", "i_trace", "cv_trace")
    r = dict(zip(keys, out))
    r["q0"] = np.asarray(q0, float)
    r["days"] = np.arange(1, n_orbits + 1) * orbit.period_s / 86400.0
    return r


def usable_capacity(q, cap):
    """Series-string capacity from state q [Ah].

    Charge stops when the first cell is full and discharge when the first cell
    is empty, and every cell sees the same series charge, so

        Q_use = min_i q_i + min_j (C_j - q_j).

    Cells aligned at any common SOC give min C, the capacity of the weakest cell.
    """
    q, cap = np.asarray(q, float), np.asarray(cap, float)
    return q.min(axis=-1) + (cap - q).min(axis=-1)


def usable_capacity_bruteforce(q, cap, step=1e-5):
    """Coulomb-count a full charge then a full discharge in small series steps."""
    q, cap = np.array(q, float), np.asarray(cap, float)
    while np.all(q + step <= cap):
        q += step
    n_steps = 0
    while np.all(q - step >= 0):
        q -= step
        n_steps += 1
    return n_steps * step


def recovery_orbits(dq_ah, r_bleed, v_cell, t_window_s):
    """Orbits for the bleed to remove dq_ah if it runs for the whole taper window."""
    return dq_ah / (v_cell / r_bleed * t_window_s / 3600.0)


def ideal_bleed(string):
    """Mean bleed [A] each cell needs so all cells lose charge at the same rate."""
    return string.i_leak.max() - string.i_leak


def steady_bleed(r, n_last, period_s):
    """Mean bleed current [A] per cell over the last n_last orbits."""
    return r["q_bleed"][-n_last:].sum(axis=0) * 3600.0 / (n_last * period_s)


def capacity_fight_threshold(string, s_top, i_trace, window, dt):
    """Smallest deadband that lets capacity spread alone go unbalanced.

    With cells aligned at the top of charge, cell i sits at
    s_i(t) = s_top - Q_rem(t) / C_i, where Q_rem is the series charge still
    to come before the end of sunlight. The OCV difference of a pair then
    swings by W_ij over the balancing window; no offset keeps that pair
    inside +-delta unless delta >= W_ij / 2, so below max W / 2 the balancer
    keeps bleeding cells in turn.
    """
    n_sun = int(np.max(np.nonzero(np.asarray(i_trace) > 0)[0])) + 1
    i_sun = np.asarray(i_trace[:n_sun], float)
    q_rem = (i_sun.sum() - np.cumsum(i_sun)) * dt / 3600.0
    w = np.asarray(window[:n_sun], bool)
    s = s_top - q_rem[w, None] / string.cap_ah[None, :]
    v = ocv(s)
    d = v[:, :, None] - v[:, None, :]
    return 0.5 * (d.max(axis=0) - d.min(axis=0)).max()
