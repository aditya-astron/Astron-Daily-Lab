# Astron Built this AP
# Project 126 | ECLSS | Two-gas atmosphere control for an 8.2 psia / 34 % O2 exploration cabin
# Author: Aditya (aditya-astron)
# Date: 2026-12-25 IST
"""
Cabin O2/N2 makeup control: exact event-driven model, hypoxia check and
the premixed single-gas alternative.

Gas balance (ideal gas, isothermal, well mixed, bulk leakage at cabin
composition):

    dnO/dt = vO qO - m - lam nO
    dnN/dt = vN qN     - lam nN
    P = k (nO + nN),  ppO2 = k nO,  k = R T / V

vO, vN are the makeup valves (0/1), qO, qN their molar flows, m the crew
O2 consumption and lam the leak fraction per unit time. Every species
decays at the same rate lam, so each mole count and their sum is

    n(t) = a + (n0 - a) exp(-lam t),   a = (inflow - sink) / lam

and every controller threshold crossing has a closed-form time
t = -ln((n* - a) / (n0 - a)) / lam. No numerical integration is needed.
"""

from dataclasses import dataclass, field
import math

R_GAS = 8.314462618          # J/(mol K)
M_O2 = 31.998e-3             # kg/mol
M_N2 = 28.014e-3             # kg/mol
DAY = 86400.0
PSI = 6894.757293168         # Pa
MMHG = 133.322387415         # Pa

# ISA troposphere (lapse 6.5 K/km). Exponent g0 M / (R L).
ISA_P0, ISA_T0, ISA_L = 101325.0, 288.15, 0.0065
ISA_EXP = 9.80665 * 0.0289644 / (8.3144598 * ISA_L)


# ---------------------------------------------------------------- hypoxia

def alveolar_po2(p_total, f_o2, paco2=40.0 * MMHG, rq=0.8, ph2o=47.0 * MMHG):
    """Simplified alveolar gas equation PAO2 = FiO2 (PB - PH2O) - PaCO2 / RQ.

    Inspired gas is saturated with water at 37 C (47 mmHg) whatever the
    cabin pressure, which is why low-pressure atmospheres need more than
    the sea-level ppO2 to give the same alveolar O2."""
    return f_o2 * (p_total - ph2o) - paco2 / rq


def isa_pressure(h):
    return ISA_P0 * (1.0 - ISA_L * h / ISA_T0) ** ISA_EXP


def isa_altitude(p):
    return ISA_T0 / ISA_L * (1.0 - (p / ISA_P0) ** (1.0 / ISA_EXP))


def equivalent_air_altitude(p_total, f_o2, f_air=0.2095):
    """Altitude in air (ISA) giving the same alveolar pO2 as (p_total, f_o2)."""
    pa = alveolar_po2(p_total, f_o2)
    ph2o, paco2_rq = 47.0 * MMHG, 40.0 * MMHG / 0.8
    pb_air = (pa + paco2_rq) / f_air + ph2o
    return isa_altitude(pb_air)


# --------------------------------------------------------- exact dynamics

def _relax(n0, a, lam, t):
    return a + (n0 - a) * math.exp(-lam * t)


def _leak_integral(n0, a, lam, t):
    """Integral of lam n(t) over [0, t]: moles lost to leakage."""
    return lam * a * t + (n0 - a) * (-math.expm1(-lam * t))


def time_to(target, n0, a, lam):
    """Time for n(t) = a + (n0 - a) e^{-lam t} to reach target (inf if never).

    The trajectory is monotone toward a, so target is reachable iff it lies
    between n0 and a (strictly short of a)."""
    if n0 == a:
        return math.inf
    r = (target - a) / (n0 - a)
    if r <= 0.0 or r > 1.0:
        return math.inf
    return -math.log(r) / lam


@dataclass
class Cabin:
    volume: float = 60.0                  # m^3 free volume
    temp: float = 295.15                  # K
    crew: int = 4
    o2_per_crew_day: float = 0.84         # kg O2 / crew-day metabolic
    leak_per_day: float = 1.0e-3          # fraction of gas inventory per day

    @property
    def k(self):
        return R_GAS * self.temp / self.volume

    @property
    def m(self):
        return self.crew * self.o2_per_crew_day / M_O2 / DAY   # mol/s

    @property
    def lam(self):
        return self.leak_per_day / DAY                          # 1/s

    def moles(self, p):
        return p / self.k


@dataclass
class TwoGasController:
    """Independent bang-bang loops: ppO2 band drives the O2 valve, total
    pressure band drives the N2 valve (N2 valve is never used for O2)."""
    ppo2_low: float
    ppo2_high: float
    p_low: float
    p_high: float
    q_o2: float = 0.25e-3 / M_O2          # mol/s (0.25 g/s)
    q_n2: float = 0.25e-3 / M_N2


@dataclass
class Ledger:
    """Cumulative moles; closes exactly: d(nO) = added - consumed - leaked."""
    o2_added: float = 0.0
    n2_added: float = 0.0
    o2_consumed: float = 0.0
    o2_leaked: float = 0.0
    n2_leaked: float = 0.0


@dataclass
class Result:
    t: list = field(default_factory=list)        # event times, s
    no: list = field(default_factory=list)       # mol O2 at events
    nn: list = field(default_factory=list)       # mol N2 at events
    vo: list = field(default_factory=list)       # valve state after event
    vn: list = field(default_factory=list)
    kind: list = field(default_factory=list)     # 'O2open', 'O2close', ...
    ledger: Ledger = field(default_factory=Ledger)
    p_min: float = math.inf
    p_max: float = -math.inf
    fo2_min: float = math.inf
    fo2_max: float = -math.inf


def _segment_extrema(cab, no0, nn0, ao, an, dt, res):
    """Track the P and FiO2 envelope over one segment.

    Each n(t) is monotone, so P = k(nO + nN) is too and its extremes are at
    the ends. FiO2 = nO / (nO + nN) is a ratio of two affine functions of
    s = e^{-lam t}, i.e. a Mobius map of s, hence also monotone."""
    no1 = _relax(no0, ao, cab.lam, dt)
    nn1 = _relax(nn0, an, cab.lam, dt)
    for o, n in ((no0, nn0), (no1, nn1)):
        p = cab.k * (o + n)
        f = o / (o + n)
        res.p_min, res.p_max = min(res.p_min, p), max(res.p_max, p)
        res.fo2_min, res.fo2_max = min(res.fo2_min, f), max(res.fo2_max, f)


def simulate_two_gas(cab, ctl, p0, f0, t_end):
    """Exact hybrid simulation of the two-gas controller up to t_end (s)."""
    k, lam, m = cab.k, cab.lam, cab.m
    nOL, nOH = ctl.ppo2_low / k, ctl.ppo2_high / k
    nTL, nTH = ctl.p_low / k, ctl.p_high / k
    no, nn = f0 * p0 / k, (1 - f0) * p0 / k
    vo = 1 if no <= nOL else 0
    vn = 1 if no + nn <= nTL else 0
    res = Result()
    led = res.ledger
    t = 0.0
    res.t.append(t); res.no.append(no); res.nn.append(nn)
    res.vo.append(vo); res.vn.append(vn); res.kind.append('start')

    while t < t_end:
        ao = (vo * ctl.q_o2 - m) / lam
        an = vn * ctl.q_n2 / lam
        at = ao + an
        # O2 loop watches nO only; N2 loop watches the total.
        t_o = time_to(nOH if vo else nOL, no, ao, lam)
        t_n = time_to(nTH if vn else nTL, no + nn, at, lam)
        dt = min(t_o, t_n, t_end - t)

        _segment_extrema(cab, no, nn, ao, an, dt, res)
        led.o2_added += vo * ctl.q_o2 * dt
        led.n2_added += vn * ctl.q_n2 * dt
        led.o2_consumed += m * dt
        led.o2_leaked += _leak_integral(no, ao, lam, dt)
        led.n2_leaked += _leak_integral(nn, an, lam, dt)
        no_new = _relax(no, ao, lam, dt)
        nn_new = _relax(nn, an, lam, dt)
        t += dt

        if dt < min(t_o, t_n):               # reached t_end, no event
            no, nn = no_new, nn_new
            break
        kinds = []
        if dt == t_o:
            no_new = nOH if vo else nOL      # snap to the threshold exactly
            kinds.append('O2close' if vo else 'O2open')
            vo = 1 - vo
        if dt == t_n:
            # Put the rounding residue on N2 so the total sits on the band
            nn_new = (nTH if vn else nTL) - no_new
            kinds.append('N2close' if vn else 'N2open')
            vn = 1 - vn
        no, nn = no_new, nn_new
        res.t.append(t); res.no.append(no); res.nn.append(nn)
        res.vo.append(vo); res.vn.append(vn); res.kind.append('+'.join(kinds))

    res.t.append(t); res.no.append(no); res.nn.append(nn)
    res.vo.append(vo); res.vn.append(vn); res.kind.append('end')
    return res


def o2_cycle_period(cab, ctl):
    """Steady O2 limit cycle. nO evolves independently of N2, so the period
    is exactly decay(high->low) + injection(low->high)."""
    k, lam, m = cab.k, cab.lam, cab.m
    nOL, nOH = ctl.ppo2_low / k, ctl.ppo2_high / k
    t_dec = time_to(nOL, nOH, -m / lam, lam)
    t_inj = time_to(nOH, nOL, (ctl.q_o2 - m) / lam, lam)
    return t_dec, t_inj


# ------------------------------------------------------ premixed makeup

def premix_equilibrium_fraction(cab, p, f_mix):
    """Steady cabin O2 fraction when one premixed gas (O2 fraction f_mix)
    holds total pressure p:  F = lam n + m,  f F = lam x n + m  =>

        x* = f - (1 - f) m / (lam n)

    A negative value means the premix cannot sustain the crew at all."""
    n = cab.moles(p)
    return f_mix - (1.0 - f_mix) * cab.m / (cab.lam * n)


def premix_required_fraction(cab, p, x_target):
    n = cab.moles(p)
    return (cab.lam * n * x_target + cab.m) / (cab.lam * n + cab.m)


def premix_fraction_history(cab, p, f_mix, x0, t):
    """Cabin O2 fraction with ideal continuous total-pressure control.

    n is constant, so d(x)/dt = [f (lam n + m) - m] / n - lam x, a first-order
    lag toward x* with time constant 1 / lam. Clipped at zero (crew would
    have depleted the O2; the linear model no longer applies there)."""
    xs = premix_equilibrium_fraction(cab, p, f_mix)
    x = xs + (x0 - xs) * math.exp(-cab.lam * t)
    return max(x, 0.0)


def simulate_premix(cab, f_mix, p_low, p_high, p0, x0, t_end, q=0.25e-3 / M_O2):
    """Exact bang-bang total-pressure control with a single premixed gas.
    Returns (t, nO, nN) at the end."""
    k, lam, m = cab.k, cab.lam, cab.m
    nTL, nTH = p_low / k, p_high / k
    no, nn = x0 * p0 / k, (1 - x0) * p0 / k
    v = 1 if no + nn <= nTL else 0
    t = 0.0
    while t < t_end:
        ao = (v * f_mix * q - m) / lam
        an = v * (1 - f_mix) * q / lam
        tn = time_to(nTH if v else nTL, no + nn, ao + an, lam)
        dt = min(tn, t_end - t)
        no, nn = _relax(no, ao, lam, dt), _relax(nn, an, lam, dt)
        if no <= 0.0:
            raise RuntimeError("cabin O2 exhausted")
        t += dt
        if dt == tn:
            v = 1 - v
    return t, no, nn
