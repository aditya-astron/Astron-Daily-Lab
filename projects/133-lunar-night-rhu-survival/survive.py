# Astron Built this AP
# Project 133 | Thermal analysis | Lunar-night survival: RHU count vs heater battery with a thermal switch
# Author: Aditya (aditya-astron)
# Date: 2026-12-28 IST
#
# Two-node thermal model of a small lunar lander's warm electronics box (WEB)
# and its radiator, joined by a paraffin thermal switch.
#
#   C1 dT1/dt = Q_int + N q_rhu + P_heat - G_sw (T1 - T2) - L_env(T1)
#   C2 dT2/dt = G_sw (T1 - T2) - eps_r sigma A_r (T2^4 - Ts^4)
#   L_env(T1) = eps_mli sigma A_box (T1^4 - Te^4) + G_leg (T1 - Te)
#
# Every RHU watt helps at night but must also be rejected at noon through the
# closed switch, so the radiator area sets how many RHUs the lander can carry
# and the battery has to cover whatever night deficit is left.

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

SIGMA = 5.670374419e-8                # W m^-2 K^-4
NIGHT_S = 29.530589 * 86400.0 / 2.0   # half a synodic month, 354.4 h


@dataclass(frozen=True)
class Lander:
    C1: float = 20.0 * 900.0     # J/K, battery + avionics + box structure
    C2: float = 3.0 * 900.0      # J/K, radiator panel and heat-pipe saddle
    A_box: float = 1.5           # m^2, MLI-wrapped WEB surface
    eps_mli: float = 0.025       # effective emittance of the MLI blanket
    G_leg: float = 0.05          # W/K, mounts and harness to the deck
    A_r: float = 0.28            # m^2, radiator area
    eps_r: float = 0.85
    G_on: float = 6.0            # W/K, switch closed
    G_off: float = 0.02          # W/K, switch open (residual conduction)
    T_open: float = 278.0        # K, switch opens below this ...
    T_close: float = 288.0       # K, ... and closes above this
    q_rhu: float = 1.0           # W per radioisotope heater unit
    m_rhu: float = 0.040         # kg per RHU including its holder
    # day design case: radiator sees part sun / hot regolith
    Q_day: float = 60.0
    Ts_day: float = 220.0
    Te_day: float = 320.0
    T_max: float = 313.0
    # night survival case
    Q_night: float = 5.0         # hibernation keep-alive load
    Ts_night: float = 85.0       # half view to 100 K regolith, half to sky
    Te_night: float = 100.0
    T_min: float = 263.0         # battery survival limit
    # battery and radiator mass
    batt_wh_per_kg: float = 120.0  # usable at survival temperature
    rad_kg_per_m2: float = 6.0


def L_env(p, T1, Te):
    return p.eps_mli * SIGMA * p.A_box * (T1**4 - Te**4) + p.G_leg * (T1 - Te)


def rad_temp(p, T1, G, Ts):
    """Radiator temperature in steady state for a fixed WEB temperature:
    G (T1 - T2) = eps sigma A (T2^4 - Ts^4), monotone in T2 so one root."""
    f = lambda T2: G * (T1 - T2) - p.eps_r * SIGMA * p.A_r * (T2**4 - Ts**4)
    lo, hi = min(T1, Ts), max(T1, Ts)
    if hi - lo < 1e-12:
        return T1
    return brentq(f, lo, hi, xtol=1e-13, rtol=1e-15)


def web_loss(p, T1, G, Ts, Te):
    """Steady heat leaving the WEB at temperature T1 (switch conductance G)."""
    T2 = rad_temp(p, T1, G, Ts)
    return G * (T1 - T2) + L_env(p, T1, Te)


def day_rhu_limit(p):
    """Largest RHU power (W) the WEB can carry at noon without passing T_max."""
    return web_loss(p, p.T_max, p.G_on, p.Ts_day, p.Te_day) - p.Q_day


def night_hold_power(p, n_rhu):
    """Heater power needed to hold T_min at night once the radiator settles."""
    loss = web_loss(p, p.T_min, p.G_off, p.Ts_night, p.Te_night)
    return max(0.0, loss - p.Q_night - n_rhu * p.q_rhu)


def steady_T1(p, Q_in, G, Ts, Te):
    """WEB equilibrium for a total internal dissipation Q_in."""
    f = lambda T1: web_loss(p, T1, G, Ts, Te) - Q_in
    return brentq(f, 20.0, 600.0, xtol=1e-12)


# ---------------------------------------------------------------------------
# Closed form for a single radiating node, C dT/dt = Q - a T^4
#   with Te = (Q/a)^(1/4):  1/(Te^4 - T^4) = [1/(Te^2-T^2) + 1/(Te^2+T^2)]/(2 Te^2)
#   t(T) = C/(4 a Te^3) [ln|(Te+T)/(Te-T)| + 2 atan(T/Te)]  + const
# and for Q = 0:  t = C/(3a) (1/T^3 - 1/T0^3)
# ---------------------------------------------------------------------------
def radiative_cool_time(C, a, Q, T0, T1):
    if Q == 0.0:
        return C / (3.0 * a) * (1.0 / T1**3 - 1.0 / T0**3)
    Te = (Q / a) ** 0.25
    F = lambda T: (np.log(abs((Te + T) / (Te - T))) + 2.0 * np.arctan(T / Te))
    return C / (4.0 * a * Te**3) * (F(T1) - F(T0))


# ---------------------------------------------------------------------------
# Night simulation: sunset from day equilibrium, switch with hysteresis, then
# an ideal heater that holds T1 = T_min (the WEB is then a fixed-temperature
# node and only the radiator stays dynamic). State carries the integrated
# heater, radiated and leaked energies so the ledger can be closed.
# ---------------------------------------------------------------------------
def simulate_night(p, n_rhu, T1_0=None, T2_0=None, rtol=1e-10, atol=1e-8):
    q_rhu = n_rhu * p.q_rhu
    if T1_0 is None:
        T1_0 = steady_T1(p, p.Q_day + q_rhu, p.G_on, p.Ts_day, p.Te_day)
        T2_0 = rad_temp(p, T1_0, p.G_on, p.Ts_day)
    Ts, Te = p.Ts_night, p.Te_night
    q_in = p.Q_night + q_rhu

    def rhs(t, y, G, hold):
        T1, T2 = y[0], y[1]
        sw = G * (T1 - T2)
        rad = p.eps_r * SIGMA * p.A_r * (T2**4 - Ts**4)
        env = L_env(p, T1, Te)
        heat = max(0.0, sw + env - q_in) if hold else 0.0
        dT1 = 0.0 if hold else (q_in - sw - env) / p.C1
        return [dT1, (sw - rad) / p.C2, heat, rad, env]

    t, y = 0.0, np.array([T1_0, T2_0, 0.0, 0.0, 0.0])
    closed = T1_0 >= p.T_open
    hold = False
    t_open = t_hold = None
    ts, ys = [t], [y.copy()]
    while t < NIGHT_S:
        G = p.G_on if closed else p.G_off
        ev_open = lambda t, y, G, h: y[0] - p.T_open
        ev_min = lambda t, y, G, h: y[0] - p.T_min
        ev_open.terminal = ev_min.terminal = True
        ev_open.direction = ev_min.direction = -1
        events = []
        if closed:
            events.append(ev_open)
        if not hold:
            events.append(ev_min)
        sol = solve_ivp(rhs, (t, NIGHT_S), y, method="DOP853", args=(G, hold),
                        events=events or None, rtol=rtol, atol=atol,
                        dense_output=False, max_step=3600.0)
        ts.extend(sol.t[1:]); ys.extend(sol.y[:, 1:].T)
        t, y = sol.t[-1], sol.y[:, -1].copy()
        if sol.status != 1:
            break
        if closed and abs(y[0] - p.T_open) < 1e-6:
            closed, t_open = False, t
        elif abs(y[0] - p.T_min) < 1e-6:
            hold, t_hold, y[0] = True, t, p.T_min
    return dict(t=np.array(ts), y=np.array(ys), t_open=t_open, t_hold=t_hold,
                E_heat=y[2], E_rad=y[3], E_env=y[4], T1_0=T1_0, T2_0=T2_0,
                q_in=q_in, final=y)


def simulate_thermostat(p, n_rhu, P_heater, band, T1_0, T2_0, t_end):
    """Bang-bang heater (on below T_min, off above T_min + band), switch open,
    stepped with fixed RK4 so switching follows a real controller sample rate.
    Returns heater energy (J)."""
    Ts, Te, G = p.Ts_night, p.Te_night, p.G_off
    q_in = p.Q_night + n_rhu * p.q_rhu
    dt = 2.0
    T1, T2, on, E = T1_0, T2_0, False, 0.0

    def f(T1, T2, P):
        sw = G * (T1 - T2)
        return ((q_in + P - sw - L_env(p, T1, Te)) / p.C1,
                (sw - p.eps_r * SIGMA * p.A_r * (T2**4 - Ts**4)) / p.C2)

    for _ in range(int(round(t_end / dt))):
        if T1 < p.T_min:
            on = True
        elif T1 > p.T_min + band:
            on = False
        P = P_heater if on else 0.0
        k1 = f(T1, T2, P)
        k2 = f(T1 + 0.5 * dt * k1[0], T2 + 0.5 * dt * k1[1], P)
        k3 = f(T1 + 0.5 * dt * k2[0], T2 + 0.5 * dt * k2[1], P)
        k4 = f(T1 + dt * k3[0], T2 + dt * k3[1], P)
        T1 += dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        T2 += dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        E += P * dt
    return E


def design_mass(p, n_rhu):
    """Survival-specific mass: RHUs + heater battery + radiator panel.
    Battery is sized from the simulated night (coast credit included)."""
    E_wh = simulate_night(p, n_rhu)["E_heat"] / 3600.0
    return dict(n=n_rhu, E_wh=E_wh,
                m_rhu=n_rhu * p.m_rhu,
                m_batt=E_wh / p.batt_wh_per_kg,
                m_rad=p.A_r * p.rad_kg_per_m2,
                total=n_rhu * p.m_rhu + E_wh / p.batt_wh_per_kg
                + p.A_r * p.rad_kg_per_m2)


def rhu_needed(p):
    """Fewest RHUs whose night equilibrium is at or above T_min (no heater)."""
    loss = web_loss(p, p.T_min, p.G_off, p.Ts_night, p.Te_night)
    return max(0, int(np.ceil((loss - p.Q_night) / p.q_rhu - 1e-12)))


def best_design(p):
    """For a given radiator, choose the RHU count that minimises survival mass.
    Noon caps the count; past rhu_needed an extra RHU buys nothing. Returns
    None when the radiator cannot reject Q_day at T_max even with no RHUs."""
    n_max = int(np.floor(day_rhu_limit(p) / p.q_rhu + 1e-9))
    if n_max < 0:
        return None
    cands = range(max(0, min(n_max, rhu_needed(p)) - 3), min(n_max, rhu_needed(p)) + 1)
    return min((design_mass(p, n) for n in cands), key=lambda d: d["total"])


def min_area_for(p, n_rhu):
    """Smallest radiator that rejects Q_day + n q_rhu at T_max."""
    f = lambda A: day_rhu_limit(replace(p, A_r=A)) - n_rhu * p.q_rhu
    return brentq(f, 1e-3, 20.0, xtol=1e-12)


def quasi_steady_coast(p, n_rhu, T_from, T_to):
    """Coast time if the radiator were massless (always in equilibrium):
    t = integral C1 dT / (loss(T) - q_in). Valid when C2 << C1."""
    from scipy.integrate import quad
    q_in = p.Q_night + n_rhu * p.q_rhu
    g = lambda T: p.C1 / (web_loss(p, T, p.G_off, p.Ts_night, p.Te_night) - q_in)
    return quad(g, T_to, T_from, epsabs=1e-6, epsrel=1e-11, limit=200)[0]
