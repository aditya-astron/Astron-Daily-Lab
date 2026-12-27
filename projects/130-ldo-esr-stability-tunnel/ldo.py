# Astron Built this AP
# Project 130 | Electronics and circuit analysis | LDO output-capacitor ESR stability tunnel
# Author: Aditya (aditya-astron)
# Date: 2026-12-27 IST
#
# Small-signal and large-signal model of a PMOS low-dropout regulator that
# relies on the output capacitor's ESR zero for phase margin, the classic
# "ESR tunnel" every LDO datasheet plots.
#
# Loop (broken at the error-amplifier feedback input):
#
#   T(s) = gm_ea * Hm(s) * Ze(s) * Hb(s) * gm_p * Zo(s) * beta
#
#   Hm = 1 / (1 + s Cm/gm_m)          error-amp mirror pole
#   Ze = Ro / (1 + s Ro Ce)           error-amp output (dominant-ish) pole
#   Hb = 1 / (1 + s Cg/gm_b)          gate buffer driving the pass-device gate
#   Zo = Rp || (ESR + 1/(s Cout))     Rp = ro || RL || (R1 + R2)
#   beta = R2 / (R1 + R2)
#
# The load pole 1/(Rp Cout) moves with load current, so the ESR zero must
# land low enough to rescue the phase before crossover (ESR_min) but not so
# low that crossover is pushed out into the mirror and buffer poles (ESR_max).
#
# The same circuit is also built as a modified nodal analysis (MNA) netlist,
# which gives an independent loop gain and closed-loop poles, and as a
# nonlinear ODE (square-law PMOS, slew-limited amplifier) for load steps.

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# ---------------------------------------------------------------------------
# Design (3.3 V in, 1.8 V out, 300 mA)
# ---------------------------------------------------------------------------
DESIGN = dict(
    vin=3.3, vref=1.2, vout=1.8,
    R1=50e3, R2=100e3,            # divider: 1.8 V * 100k/150k = 1.2 V
    kp=2.0, vt=0.7, lam=0.05,     # PMOS: I = kp/2 (Vsg - Vt)^2 (1 + lam Vsd)
    gm_ea=200e-6, Ro=1e6, Ce=10e-12,   # EA: A0 = 200, pole 15.9 kHz
    gm_m=100e-6, Cm=4e-12,        # mirror pole 3.98 MHz
    gm_b=1e-3, Cg=100e-12,        # gate buffer pole 1.59 MHz
    i_ea=20e-6, i_b=2e-3,         # output current limits (slew)
    Cout=2.2e-6,
)


def op_point(iload, d=DESIGN):
    """Small-signal parameters of the pass device at a resistive load drawing
    iload at the nominal output (feedback holds Vout = vref/beta in DC up to
    the finite loop gain, which shifts gm by < 0.1 %)."""
    vsd = d["vin"] - d["vout"]
    ip = iload + d["vout"] / (d["R1"] + d["R2"])
    vov = np.sqrt(2 * ip / (d["kp"] * (1 + d["lam"] * vsd)))
    gm_p = d["kp"] * vov * (1 + d["lam"] * vsd)
    ro = 1.0 / (0.5 * d["kp"] * vov**2 * d["lam"])
    RL = d["vout"] / iload
    Rp = 1.0 / (1 / ro + 1 / RL + 1 / (d["R1"] + d["R2"]))
    return dict(gm_p=gm_p, ro=ro, RL=RL, Rp=Rp, vov=vov, ip=ip)


# ---------------------------------------------------------------------------
# Analytic loop gain as a rational function N(s)/D(s) (ascending powers)
# ---------------------------------------------------------------------------
def loop_poly(iload, esr, d=DESIGN, cout=None, op=None):
    C = d["Cout"] if cout is None else cout
    op = op_point(iload, d) if op is None else op
    beta = d["R2"] / (d["R1"] + d["R2"])
    Rp = op["Rp"]
    # Zo = Rp (1 + s ESR C) / (1 + s (Rp + ESR) C)
    num = np.array([1.0, esr * C]) * (d["gm_ea"] * d["Ro"] * op["gm_p"] * Rp * beta)
    den = np.array([1.0, (Rp + esr) * C])
    for tau in (d["Cm"] / d["gm_m"], d["Ro"] * d["Ce"], d["Cg"] / d["gm_b"]):
        den = P.polymul(den, [1.0, tau])
    return num, den


def loop_gain(f, iload, esr, d=DESIGN, cout=None):
    num, den = loop_poly(iload, esr, d, cout)
    s = 2j * np.pi * np.asarray(f, float)
    return P.polyval(s, num) / P.polyval(s, den)


def zout_closed_poly(iload, esr, d=DESIGN, cout=None, op=None):
    """Closed-loop output impedance Zo / (1 + T) as N(s)/D(s), ascending.
    The open-loop Zo denominator cancels against the same factor in T's."""
    C = d["Cout"] if cout is None else cout
    op = op_point(iload, d) if op is None else op
    num, den = loop_poly(iload, esr, d, cout, op)
    zn = np.array([1.0, esr * C]) * op["Rp"]
    for tau in (d["Cm"] / d["gm_m"], d["Ro"] * d["Ce"], d["Cg"] / d["gm_b"]):
        zn = P.polymul(zn, [1.0, tau])
    return zn, P.polyadd(den, num)


def linearize(iload, d):
    """Small-signal parameters at the nonlinear DC operating point (used to
    compare the nonlinear simulator with the linear model)."""
    x = dc_state(iload, d)
    vg, vo = x[2], x[3]
    h = 1e-6
    gm_p = -(_ipass(vg + h, vo, d) - _ipass(vg - h, vo, d)) / (2 * h)
    gds = -(_ipass(vg, vo + h, d) - _ipass(vg, vo - h, d)) / (2 * h)
    RL = d["vout"] / iload
    Rp = 1.0 / (gds + 1 / RL + 1 / (d["R1"] + d["R2"]))
    return dict(gm_p=gm_p, ro=1 / gds, RL=RL, Rp=Rp, vo=vo)


def closed_loop_poles(iload, esr, d=DESIGN, cout=None):
    num, den = loop_poly(iload, esr, d, cout)
    return P.polyroots(P.polyadd(den, num))


def is_stable(iload, esr, d=DESIGN, cout=None):
    return bool(np.all(closed_loop_poles(iload, esr, d, cout).real < 0))


def crossovers(iload, esr, d=DESIGN, cout=None, n=1200):
    """All unity-gain crossover frequencies, from a log grid refined by brentq."""
    f = np.logspace(0, 9, n)
    mag = np.log(np.abs(loop_gain(f, iload, esr, d, cout)))
    idx = np.where(np.sign(mag[:-1]) != np.sign(mag[1:]))[0]
    g = lambda lf: np.log(abs(loop_gain(10**lf, iload, esr, d, cout)))
    return [10 ** brentq(g, np.log10(f[i]), np.log10(f[i + 1]), xtol=1e-14) for i in idx]


def margins(iload, esr, d=DESIGN, cout=None):
    """Crossovers, phase margin at each, and gain margin at the first -180 deg
    crossing above the last crossover."""
    fc = crossovers(iload, esr, d, cout)
    pm = [180.0 + np.degrees(_unwrapped_phase(fx, iload, esr, d, cout)) for fx in fc]
    ph = lambda lf: _unwrapped_phase(10**lf, iload, esr, d, cout) + np.pi
    gm_db = np.inf
    grid = np.linspace(np.log10(fc[-1]) if fc else 0.0, 9.0, 600)
    v = ph(grid)
    j = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    if len(j):
        f180 = 10 ** brentq(ph, grid[j[0]], grid[j[0] + 1], xtol=1e-14)
        gm_db = -20 * np.log10(abs(loop_gain(f180, iload, esr, d, cout)))
    return dict(fc=fc, pm=pm, gm_db=gm_db)


def _unwrapped_phase(f, iload, esr, d, cout):
    # sum of factor phases: no wrap ambiguity
    C = d["Cout"] if cout is None else cout
    Rp = op_point(iload, d)["Rp"]
    w = 2 * np.pi * f
    ph = np.arctan(w * esr * C) - np.arctan(w * (Rp + esr) * C)
    for tau in (d["Cm"] / d["gm_m"], d["Ro"] * d["Ce"], d["Cg"] / d["gm_b"]):
        ph -= np.arctan(w * tau)
    return ph


def phase_margin(iload, esr, d=DESIGN, cout=None):
    """Phase margin at the highest crossover (the one that sets stability
    here: the loop phase only falls with frequency above the ESR zero)."""
    fc = crossovers(iload, esr, d, cout)
    return 180.0 + np.degrees(_unwrapped_phase(fc[-1], iload, esr, d, cout)) if fc else 180.0


def esr_window(iload, pm_req=0.0, d=DESIGN, cout=None, lo=1e-4, hi=1e3):
    """Lowest and highest ESR giving phase margin >= pm_req (pm_req = 0 gives
    the stability boundary). Scans a log grid, then bisects each edge."""
    e = np.logspace(np.log10(lo), np.log10(hi), 141)
    ok = np.array([phase_margin(iload, x, d, cout) - pm_req for x in e])
    good = np.where(ok > 0)[0]
    if not len(good):
        return None
    f = lambda le: phase_margin(iload, 10**le, d, cout) - pm_req
    i0, i1 = good[0], good[-1]
    emin = e[0] if i0 == 0 else 10 ** brentq(f, np.log10(e[i0 - 1]), np.log10(e[i0]), xtol=1e-12)
    emax = e[-1] if i1 == len(e) - 1 else 10 ** brentq(f, np.log10(e[i1]), np.log10(e[i1 + 1]), xtol=1e-12)
    return emin, emax


def stability_edges(iload, d=DESIGN, cout=None, lo=1e-4, hi=1e3):
    """ESR range with all closed-loop poles in the left half plane, found
    from the pole real parts alone (independent of the margin calculation)."""
    def worst(le):
        return np.max(closed_loop_poles(iload, 10**le, d, cout).real)
    e = np.linspace(np.log10(lo), np.log10(hi), 141)
    v = np.array([worst(x) for x in e])
    good = np.where(v < 0)[0]
    if not len(good):
        return None
    i0, i1 = good[0], good[-1]
    emin = 10 ** e[0] if i0 == 0 else 10 ** brentq(worst, e[i0 - 1], e[i0], xtol=1e-13)
    emax = 10 ** e[-1] if i1 == len(e) - 1 else 10 ** brentq(worst, e[i1], e[i1 + 1], xtol=1e-13)
    return emin, emax


# ---------------------------------------------------------------------------
# Hand approximations for the tunnel edges
# ---------------------------------------------------------------------------
def approx_edges(iload, d=DESIGN, cout=None):
    """Asymptotic estimate. Well above the load pole, the EA pole and the ESR
    zero (and with ESR << Rp) the output impedance is just ESR, so
        |T| ~ A0 gm_p beta ESR (f_e / f) / sqrt((1 + (f/fb)^2)(1 + (f/fm)^2))
    which is independent of Cout. Its unity crossing fc gives
        PM = atan(fc/fz) - atan(fc/fb) - atan(fc/fm)
    with the load and EA poles counted as -90 deg each. Solving PM = 0 for
    ESR gives both edges."""
    C = d["Cout"] if cout is None else cout
    op = op_point(iload, d)
    beta = d["R2"] / (d["R1"] + d["R2"])
    A0 = d["gm_ea"] * d["Ro"]
    fe = 1 / (2 * np.pi * d["Ro"] * d["Ce"])
    fb = d["gm_b"] / (2 * np.pi * d["Cg"])
    fm = d["gm_m"] / (2 * np.pi * d["Cm"])

    def pm(le):
        esr = 10**le
        k = A0 * op["gm_p"] * beta * esr * fe
        mag = lambda lf: np.log(k / 10**lf) - 0.5 * np.log(
            (1 + (10**lf / fb) ** 2) * (1 + (10**lf / fm) ** 2))
        fc = 10 ** brentq(mag, -3, 12, xtol=1e-14)
        fz = 1 / (2 * np.pi * esr * C)
        return np.arctan(fc / fz) - np.arctan(fc / fb) - np.arctan(fc / fm)

    e = np.linspace(-4, 3, 701)
    v = np.array([pm(x) for x in e])
    good = np.where(v > 0)[0]
    if not len(good):
        return None
    i0, i1 = good[0], good[-1]
    return (10 ** brentq(pm, e[i0 - 1], e[i0]), 10 ** brentq(pm, e[i1], e[i1 + 1]))


# ---------------------------------------------------------------------------
# Independent MNA netlist (small signal)
# ---------------------------------------------------------------------------
# Nodes: 0 x (EA input, driven by test source when the loop is broken)
#        1 m (mirror)  2 e (EA out)  3 g (gate)  4 out  5 c (cap internal)  6 fb
def mna(iload, esr, d=DESIGN, cout=None, closed=True):
    """Return (G, Cm) with G x + s C x = b. Open loop: node x is driven by a
    1 V source and the loop is broken at fb. Closed loop: x is tied to fb."""
    C = d["Cout"] if cout is None else cout
    op = op_point(iload, d)
    n = 7
    G = np.zeros((n + 1, n + 1))   # extra row/col: voltage-source current
    Cc = np.zeros((n + 1, n + 1))

    def cond(a, b, g, M):
        M[a, a] += g
        if b is not None:
            M[b, b] += g
            M[a, b] -= g
            M[b, a] -= g

    def vccs(out, ctrl_p, ctrl_n, g):
        # current g (v_p - v_n) injected INTO node `out`
        G[out, ctrl_p] -= g
        if ctrl_n is not None:
            G[out, ctrl_n] += g

    x, m, e, gt, o, c, fb = range(7)
    # EA: input pair drives the mirror node (sign chosen so the loop is negative)
    cond(m, None, d["gm_m"], G); cond(m, None, d["Cm"], Cc)
    vccs(m, x, None, d["gm_m"])
    cond(e, None, 1 / d["Ro"], G); cond(e, None, d["Ce"], Cc)
    vccs(e, m, None, d["gm_ea"])
    # unity-gain buffer to the gate: current gm_b (v_e - v_g) into g
    vccs(gt, e, gt, d["gm_b"]); cond(gt, None, d["Cg"], Cc)
    # pass device: drain current into out decreases when v_g rises
    vccs(o, gt, None, -op["gm_p"])
    cond(o, None, 1 / op["ro"], G); cond(o, None, 1 / op["RL"], G)
    cond(o, c, 1 / esr, G); cond(c, None, C, Cc)
    cond(o, fb, 1 / d["R1"], G); cond(fb, None, 1 / d["R2"], G)
    # EA input: open loop -> test source on x; closed loop -> x = fb
    k = n
    if closed:
        G[k, x], G[k, fb] = 1.0, -1.0
    else:
        G[k, x] = 1.0
    G[x, k] = 1.0
    return G, Cc


def mna_loop_gain(f, iload, esr, d=DESIGN, cout=None):
    """Loop gain -v_fb / v_x with the loop broken at the EA input."""
    G, Cc = mna(iload, esr, d, cout, closed=False)
    b = np.zeros(G.shape[0]); b[-1] = 1.0
    out = []
    for fx in np.atleast_1d(f):
        v = np.linalg.solve(G + 2j * np.pi * fx * Cc, b)
        out.append(-v[6] / v[0])
    return np.array(out)


def mna_poles(iload, esr, d=DESIGN, cout=None):
    """Finite generalized eigenvalues of -G v = s C v for the closed loop."""
    from scipy.linalg import eig
    G, Cc = mna(iload, esr, d, cout, closed=True)
    w = eig(-G, Cc, right=False)
    return np.sort_complex(w[np.isfinite(w) & (np.abs(w) < 1e12)])


# ---------------------------------------------------------------------------
# Nonlinear transient
# ---------------------------------------------------------------------------
def _ipass(vg, vo, d):
    vsg, vsd = d["vin"] - vg, d["vin"] - vo
    vov = max(vsg - d["vt"], 0.0)
    vsd = max(vsd, 0.0)
    vdsat = vov
    if vsd >= vdsat:
        return 0.5 * d["kp"] * vov**2 * (1 + d["lam"] * vsd)
    return d["kp"] * (vov * vsd - 0.5 * vsd**2) * (1 + d["lam"] * vsd)


def dc_state(iload, d=DESIGN):
    """Nonlinear DC operating point with a resistive load RL = vout/iload."""
    RL = d["vout"] / iload
    beta = d["R2"] / (d["R1"] + d["R2"])
    # gate voltage closes the loop: vg = vb = ve = Ro gm_ea vm, vm = vfb - vref
    def res(vo):
        ip = vo / RL + vo / (d["R1"] + d["R2"])
        vfb = beta * vo
        ve = d["Ro"] * d["gm_ea"] * (vfb - d["vref"]) + d["vg_bias"]
        return _ipass(ve, vo, d) - ip
    vo = brentq(res, 1.0, 2.5, xtol=1e-15)
    vm = beta * vo - d["vref"]
    ve = d["Ro"] * d["gm_ea"] * vm + d["vg_bias"]
    return np.array([vm, ve, ve, vo, vo])


def with_bias(d=DESIGN, iref=0.15):
    """The EA output sits on a bias level so that zero error corresponds to
    the gate voltage needed at a mid-range load (iref)."""
    d = dict(d)
    vsd = d["vin"] - d["vout"]
    ip = iref + d["vout"] / (d["R1"] + d["R2"])
    vov = np.sqrt(2 * ip / (d["kp"] * (1 + d["lam"] * vsd)))
    d["vg_bias"] = d["vin"] - d["vt"] - vov
    return d


def simulate(load, esr, t_end, d=None, cout=None, x0=None, max_step=2e-8):
    """Integrate the nonlinear regulator. load(t) returns the load current
    drawn at the nominal output (converted to a conductance so the load is
    resistive). States: vm, ve, vg, vc; vo is solved from KCL."""
    d = with_bias() if d is None else d
    C = d["Cout"] if cout is None else cout
    beta = d["R2"] / (d["R1"] + d["R2"])

    def solve_vo(vg, vc, t, guess):
        # the output node has no capacitance of its own (Cout sits behind its
        # ESR), so vo is algebraic: Newton on KCL at the output node
        gl = load(t) / d["vout"]
        gdiv = 1 / (d["R1"] + d["R2"])
        vo = guess
        for _ in range(50):
            f = _ipass(vg, vo, d) - vo * (gl + gdiv) - (vo - vc) / esr
            h = 1e-7
            df = (_ipass(vg, vo + h, d) - _ipass(vg, vo - h, d)) / (2 * h) - gl - gdiv - 1 / esr
            step = f / df
            vo -= step
            if abs(step) < 1e-14:
                break
        return vo

    state = {"vo": d["vout"]}

    def rhs4(t, y):
        vm, ve, vg, vc = y
        vo = solve_vo(vg, vc, t, state["vo"])
        state["vo"] = vo
        dvm = d["gm_m"] * (beta * vo - d["vref"] - vm) / d["Cm"]
        iea = np.clip(d["gm_ea"] * vm, -d["i_ea"], d["i_ea"])
        dve = (iea - (ve - d["vg_bias"]) / d["Ro"]) / d["Ce"]
        dvg = np.clip(d["gm_b"] * (ve - vg), -d["i_b"], d["i_b"]) / d["Cg"]
        return [dvm, dve, dvg, (vo - vc) / esr / C]

    if x0 is None:
        x0 = dc_state(load(0.0), d)
    y0 = [x0[0], x0[1], x0[2], x0[4]]
    state["vo"] = x0[3]
    sol = solve_ivp(rhs4, (0, t_end), y0, method="LSODA", rtol=1e-9, atol=1e-12,
                    max_step=max_step, dense_output=False)
    vo = np.array([solve_vo(sol.y[2, k], sol.y[3, k], sol.t[k], d["vout"])
                   for k in range(sol.t.size)])
    return sol.t, vo, sol

