# Astron Built this AP
# Project 086 | Electronics and circuit analysis | Photodiode transimpedance amplifier: bandwidth, stability and noise
# Author: Aditya (aditya-astron)
# Date: 2026-12-07 IST
"""
Shunt-feedback photodiode TIA for a 1550 nm OOK optical receiver.

Circuit: photodiode (capacitance Cd) and op-amp input capacitance at the
inverting node, Rf || Cf from output to that node, + input grounded.
Total input capacitance Cin = Cd + Ccm + Cdiff + Cpcb.

Op-amp model A(s) = wt / s (one dominant pole, infinite DC gain). Then the
closed-loop transimpedance is exactly second order:

    Zt(s) = -Rf wt / (s^2 Rf CT + s (1 + wt Rf Cf) + wt),   CT = Cin + Cf

    w0^2      = wt / (Rf CT)
    2 zeta w0 = (1 + wt Rf Cf) / (Rf CT)

Noise. Every current source at the inverting node (op-amp in, Rf thermal,
dark shot) reaches the output through Zt. The op-amp voltage noise en goes
through the noise gain, and since NG(s) / Zt(s) = 1/Zf + 1/Zin exactly, it
is equivalent to an input current en (1/Rf + s CT): the familiar en*w*CT
term that rises with frequency. Using

    int_0^inf df / ((1-x^2)^2 + 4 zeta^2 x^2) = int_0^inf x^2 df / (...) = pi / (4 zeta)
    (x = f / f0, the two integrals are equal by x -> 1/x)

the output noise is closed form:

    sigma_out^2 = Rf^2 (pi f0 / 4 zeta) [ S_white + en^2 (2 pi f0 CT)^2 ]
    S_white     = in^2 + 4kT/Rf + 2 q Id + en^2 / Rf^2

Receiver sensitivity (thermal-noise limited OOK, NRZ, infinite extinction):
I1 - I0 = 2 Q sigma_in, so P_avg = Q sigma_in / R with R the responsivity.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy import linalg, optimize, signal, special

K_B = 1.380649e-23
Q_E = 1.602176634e-19
T_K = 300.0


@dataclass(frozen=True)
class OpAmp:
    name: str
    gbw: float       # Hz, unity-gain crossover of the dominant-pole model
    en: float        # V/sqrt(Hz), flat band
    i_n: float       # A/sqrt(Hz)
    cin: float       # F, common-mode + differential, inverting input to ground
    a0: float = 1e5  # DC open-loop gain (used only by the nodal model)
    f2: float = 0.0  # Hz, second open-loop pole (0 = none)

    @property
    def wt(self):
        return 2 * np.pi * self.gbw


@dataclass(frozen=True)
class Photodiode:
    cd: float = 4.0e-12       # F at operating reverse bias
    resp: float = 0.95        # A/W at 1550 nm
    i_dark: float = 1.0e-9    # A
    c_pcb: float = 0.5e-12    # F, pad and trace at the summing node


# Three representative input stages. Numbers are typical of their class,
# not a specific part.
AMPS = (
    OpAmp("bipolar low-en", gbw=400e6, en=1.1e-9, i_n=2.5e-12, cin=4.0e-12, f2=900e6),
    OpAmp("JFET wideband", gbw=1.6e9, en=4.5e-9, i_n=2.0e-15, cin=6.5e-12, f2=3.5e9),
    OpAmp("CMOS general", gbw=100e6, en=7.0e-9, i_n=4.0e-15, cin=5.0e-12, f2=250e6),
)


def c_in(amp, pd):
    return pd.cd + pd.c_pcb + amp.cin


# ---------------------------------------------------------------- response

def second_order(rf, cf, cin, wt):
    """(w0, zeta) of the closed loop with A = wt/s."""
    ct = cin + cf
    w0 = np.sqrt(wt / (rf * ct))
    zeta = (1 + wt * rf * cf) / (rf * ct) / (2 * w0)
    return w0, zeta


def f3db(w0, zeta):
    """-3 dB frequency in Hz of w0^2 / (s^2 + 2 zeta w0 s + w0^2)."""
    a = 1 - 2 * zeta**2
    return w0 * np.sqrt(a + np.sqrt(a * a + 1)) / (2 * np.pi)


def zt(f, rf, cf, cin, wt):
    """Closed-form transimpedance (V/A, inverting) at frequencies f in Hz."""
    s = 2j * np.pi * np.asarray(f, float)
    return -rf * wt / (s**2 * rf * (cin + cf) + s * (1 + wt * rf * cf) + wt)


def butterworth_design(f3, wt, cin, zeta=1 / np.sqrt(2)):
    """Exact Rf, Cf placing the poles at w0 = 2 pi f3 / f3-factor with given zeta.

    From w0^2 = wt/(Rf CT) and 2 zeta w0 = (1 + wt Rf Cf)/(Rf CT):
        Rf CT = wt / w0^2,   Rf Cf = 2 zeta / w0 - 1/wt,
        Rf = (wt/w0^2 - 2 zeta/w0 + 1/wt) / Cin.
    """
    w0 = 2 * np.pi * f3 / (f3db(1.0, zeta) * 2 * np.pi)
    rf = (wt / w0**2 - 2 * zeta / w0 + 1 / wt) / cin
    cf = (2 * zeta / w0 - 1 / wt) / rf
    return rf, cf


def design(f3, amp, pd, cf_min=0.0):
    """Largest Rf meeting f3 with a Butterworth response; if that needs
    Cf < cf_min (a resistor's own shunt capacitance), fix Cf = cf_min and
    lower Rf until f3 is met again (response then over-damped)."""
    cin = c_in(amp, pd)
    rf, cf = butterworth_design(f3, amp.wt, cin)
    if cf >= cf_min:
        return rf, cf, False

    def err(r):
        return f3db(*second_order(r, cf_min, cin, amp.wt)) - f3
    rf = optimize.brentq(err, 1.0, rf, xtol=1e-9, rtol=1e-14)
    return rf, cf_min, True


def overshoot(zeta):
    return np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2)) if zeta < 1 else 0.0


# ------------------------------------------------------------------- noise

def noise_terms(rf, cf, amp, pd, T=T_K):
    """Input-referred noise (A rms) by source, plus total, closed form."""
    cin = c_in(amp, pd)
    w0, zeta = second_order(rf, cf, cin, amp.wt)
    f0 = w0 / (2 * np.pi)
    bw = np.pi * f0 / (4 * zeta)     # noise bandwidth, Hz
    ct = cin + cf
    parts = {
        "op-amp in": amp.i_n**2 * bw,
        "Rf thermal": 4 * K_B * T / rf * bw,
        "dark shot": 2 * Q_E * pd.i_dark * bw,
        "en / Rf": (amp.en / rf) ** 2 * bw,
        "en w CT": amp.en**2 * (2 * np.pi * f0 * ct) ** 2 * bw,
    }
    rms = {k: np.sqrt(v) for k, v in parts.items()}
    rms["total"] = np.sqrt(sum(parts.values()))
    return rms


def _white_psd(rf, amp, pd, T):
    return amp.i_n**2 + 4 * K_B * T / rf + 2 * Q_E * pd.i_dark


def noise_lyapunov(rf, cf, amp, pd, T=T_K):
    """Same total, as an H2 norm: sigma^2 = (S/2) C P C' with A P + P A' + B B' = 0.
    One-sided PSD S in A^2/Hz; (1/2pi) int |H(jw)|^2 dw = C P C'.
    Frequency is normalised by w0 first (s = w0 x) so the Lyapunov solve is
    well conditioned; the H2 norm then scales by w0."""
    cin = c_in(amp, pd)
    ct = cin + cf
    w0, zeta = second_order(rf, cf, cin, amp.wt)
    den = [1.0, 2 * zeta, 1.0]
    out = 0.0
    for num, S in (([1.0], _white_psd(rf, amp, pd, T)),
                   ([amp.en * ct * w0, amp.en / rf], 1.0)):
        A, B, C, D = signal.tf2ss(num, den)
        P = linalg.solve_continuous_lyapunov(A, -B @ B.T)
        out += S / 2 * w0 * (C @ P @ C.T).item()
    return np.sqrt(out)


def noise_quadrature(rf, cf, amp, pd, T=T_K, fmax_factor=1e4, n=400001):
    """Same total by brute-force integration on a log grid."""
    cin = c_in(amp, pd)
    ct = cin + cf
    f0 = second_order(rf, cf, cin, amp.wt)[0] / (2 * np.pi)
    f = np.logspace(np.log10(f0) - 8, np.log10(f0 * fmax_factor), n)
    g2 = np.abs(zt(f, rf, cf, cin, amp.wt) / rf) ** 2
    S = _white_psd(rf, amp, pd, T) + amp.en**2 * (1 / rf**2 + (2 * np.pi * f * ct) ** 2)
    var = np.trapezoid(S * g2, f)
    # tail beyond fmax: S g2 ~ en^2 CT^2 wt^2 / (Rf CT)^2 ... falls as 1/f^2
    var += S[-1] * g2[-1] * f[-1]
    return np.sqrt(var)


# ------------------------------------------------------------- sensitivity

def q_for_ber(ber):
    """Q with BER = 0.5 erfc(Q / sqrt 2)."""
    return np.sqrt(2) * special.erfcinv(2 * ber)


def sensitivity_dbm(sigma_in, pd, ber=1e-9):
    p = q_for_ber(ber) * sigma_in / pd.resp
    return 10 * np.log10(p / 1e-3)


def receiver(bitrate, amp, pd, cf_min=0.0, ber=1e-9, f3_ratio=0.7):
    f3 = f3_ratio * bitrate
    rf, cf, floored = design(f3, amp, pd, cf_min)
    nz = noise_terms(rf, cf, amp, pd)
    w0, zeta = second_order(rf, cf, c_in(amp, pd), amp.wt)
    return dict(rf=rf, cf=cf, floored=floored, zeta=zeta, f3=f3,
                f0=w0 / (2 * np.pi), noise=nz,
                sens=sensitivity_dbm(nz["total"], pd, ber))


# ---------------------------------------------------------- nodal analysis

class Nodal:
    """Small modified-nodal-analysis solver for linear AC circuits.

    Node 0 is ground. Elements: R, C, current source, independent voltage
    source, and a VCVS whose gain may depend on s (the op-amp). Solved
    independently of the closed forms above, so it checks them."""

    def __init__(self, n_nodes):
        self.n = n_nodes
        self.passive = []   # (a, b, y(s))
        self.isrc = []      # (a, b, amps): current a -> b through source, injected into b
        self.vsrc = []      # (p, m, volts)
        self.vcvs = []      # (p, m, cp, cm, gain(s))

    def R(self, a, b, r):
        self.passive.append((a, b, lambda s, r=r: 1 / r))

    def C(self, a, b, c):
        self.passive.append((a, b, lambda s, c=c: s * c))

    def I(self, a, b, i):
        self.isrc.append((a, b, i))

    def V(self, p, m, v):
        self.vsrc.append((p, m, v))

    def E(self, p, m, cp, cm, gain):
        self.vcvs.append((p, m, cp, cm, gain))

    def solve(self, s):
        n = self.n
        m = len(self.vsrc) + len(self.vcvs)
        M = np.zeros((n + m, n + m), complex)
        z = np.zeros(n + m, complex)

        def stamp(i, j, v):
            if i > 0 and j > 0:
                M[i - 1, j - 1] += v

        for a, b, y in self.passive:
            g = y(s)
            stamp(a, a, g); stamp(b, b, g); stamp(a, b, -g); stamp(b, a, -g)
        for a, b, i in self.isrc:
            if a > 0:
                z[a - 1] -= i
            if b > 0:
                z[b - 1] += i
        k = n
        for p, mm, v in self.vsrc:
            for node, sgn in ((p, 1), (mm, -1)):
                if node > 0:
                    M[node - 1, k] += sgn
                    M[k, node - 1] += sgn
            z[k] = v
            k += 1
        for p, mm, cp, cm, gain in self.vcvs:
            A = gain(s)
            for node, sgn in ((p, 1), (mm, -1)):
                if node > 0:
                    M[node - 1, k] += sgn
                    M[k, node - 1] += sgn
            for node, sgn in ((cp, 1), (cm, -1)):
                if node > 0:
                    M[k, node - 1] -= sgn * A
            k += 1
        return np.linalg.solve(M, z)


def opamp_gain(amp, ideal=False):
    """A(s) = A0 / ((1 + s/p1)(1 + s/p2)) with A0 p1 = wt; ideal -> wt / s."""
    if ideal:
        return lambda s: amp.wt / s
    p1 = amp.wt / amp.a0
    p2 = 2 * np.pi * amp.f2 if amp.f2 > 0 else np.inf
    return lambda s: amp.a0 / ((1 + s / p1) * (1 + s / p2))


def nodal_tia(f, rf, cf, amp, pd, ideal=False, source="current"):
    """Transimpedance (source='current', 1 A into the summing node) or the
    output per volt of en in series with the + input (source='en')."""
    # nodes: 1 summing (-in), 2 output, 3 + input
    gain = opamp_gain(amp, ideal)
    out = []
    for fk in np.atleast_1d(f):
        s = 2j * np.pi * fk
        ck = Nodal(3)
        ck.R(1, 2, rf)
        ck.C(1, 2, cf)
        ck.C(1, 0, pd.cd + pd.c_pcb + amp.cin)   # Cdiff lumped to ground (+ is at AC ground)
        ck.E(2, 0, 3, 1, gain)
        if source == "current":
            ck.V(3, 0, 0.0)
            ck.I(0, 1, 1.0)
        else:
            ck.V(3, 0, 1.0)
        out.append(ck.solve(s)[1])
    return np.array(out)


def nodal_f3(rf, cf, amp, pd, ideal=False):
    """-3 dB point of the nodal transimpedance relative to its DC value."""
    h0 = abs(nodal_tia([1.0], rf, cf, amp, pd, ideal)[0])
    w0, _ = second_order(rf, cf, c_in(amp, pd), amp.wt)
    lo, hi = w0 / (2 * np.pi) / 20, w0 / (2 * np.pi) * 20

    def g(f):
        return abs(nodal_tia([f], rf, cf, amp, pd, ideal)[0]) / h0 - 1 / np.sqrt(2)
    return optimize.brentq(g, lo, hi, xtol=1e-3)


def nodal_peaking_db(rf, cf, amp, pd, ideal=False):
    w0, _ = second_order(rf, cf, c_in(amp, pd), amp.wt)
    f = np.logspace(np.log10(w0 / 2 / np.pi) - 2, np.log10(w0 / 2 / np.pi) + 1, 3000)
    h = np.abs(nodal_tia(f, rf, cf, amp, pd, ideal))
    return 20 * np.log10(h.max() / h[0])


def step_overshoot(rf, cf, amp, pd):
    cin = c_in(amp, pd)
    sys = signal.lti([amp.wt], [rf * (cin + cf), 1 + amp.wt * rf * cf, amp.wt])
    w0, _ = second_order(rf, cf, cin, amp.wt)
    t = np.linspace(0, 40 / w0, 40001)
    _, y = signal.step(sys, T=t)
    return y.max() - 1.0


__all__ = [n for n in dir() if not n.startswith("_")] + ["replace"]
