# Astron Built this AP
# Project 089 | Embedded firmware / Signal processing | Fixed-point elliptic IIR cascade for a 16-bit MCU
# Author: Aditya (aditya-astron)
# Date: 2026-12-08 IST
"""Fixed-point design tools for a cascade of direct-form-I biquads.

Word conventions (what a 16-bit MCU with a wide MAC accumulator does):
  * samples are Q15 int16, |x| < 1, one LSB q = 2^-15
  * coefficients are signed ints with F fractional bits
  * each section accumulates b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2 exactly
    (wide accumulator), then quantizes once back to Q15 and saturates.

So each section injects exactly one roundoff source e_k at its output. That
error is fed back through the section's own poles and then filtered by every
later section, giving the noise transfer function

    G_k(z) = 1/A_k(z) * prod_{j>k} H_j(z)

and the classic white-noise prediction  var(out) = q^2/12 * sum_k ||G_k||_2^2.
"""
import itertools

import numpy as np
from scipy import linalg, signal

FS = 1000.0            # gyro channel sample rate, Hz
F_PASS = 40.0          # passband edge, Hz
F_STOP = 50.0          # stopband edge, Hz
RP_DB = 0.1            # passband ripple, dB
RS_DB = 60.0           # stopband attenuation, dB
Q15 = 2.0 ** -15
INT16_MIN, INT16_MAX = -32768, 32767

# Dense grids for frequency-domain measures. The sharpest pole has a 3 dB
# width of (1 - r) fs / pi ~ 2.4 Hz, so a 4 mHz grid resolves its peak.
GRID = np.linspace(0.0, FS / 2, 2 ** 17 + 1)
PASS_GRID = np.linspace(0.0, F_PASS, 4001)
STOP_GRID = np.linspace(F_STOP, FS / 2, 45001)


def design():
    """Minimum-order elliptic low-pass meeting the spec, as biquads."""
    n, wn = signal.ellipord(F_PASS, F_STOP, RP_DB, RS_DB, fs=FS)
    sos = signal.ellip(n, RP_DB, RS_DB, wn, output="sos", fs=FS)
    return sos


def pole_table(sos):
    """Pole radius, frequency (Hz) and Q for each section.

    Q = theta / (2 (1 - r)): pole angle over the 3 dB width 2(1 - r) of a
    resonance whose pole sits close to the unit circle.
    """
    rows = []
    for s in sos:
        p = np.roots(s[3:])[0]
        r, th = abs(p), abs(np.angle(p))
        rows.append((r, th * FS / (2 * np.pi), th / (2 * (1 - r))))
    return rows


# ---------------------------------------------------------------- norms

def _section_ss(b, a):
    A, B, C, D = signal.tf2ss(b, a)
    return A, B, C, D


def cascade_ss(sections):
    """Series connection of (b, a) sections, block lower-triangular A.

    Building the state space section by section avoids multiplying out an
    8th-order polynomial, whose companion form is badly conditioned here.
    """
    A, B, C, D = _section_ss(*sections[0])
    for b, a in sections[1:]:
        A2, B2, C2, D2 = _section_ss(b, a)
        n1, n2 = A.shape[0], A2.shape[0]
        A = np.block([[A, np.zeros((n1, n2))], [B2 @ C, A2]])
        B = np.vstack([B, B2 @ D])
        C = np.hstack([D2 @ C, C2])
        D = D2 @ D
    return A, B, C, D


def l2sq(sections):
    """||h||_2^2 of a cascade from the discrete Lyapunov equation."""
    A, B, C, D = cascade_ss(sections)
    P = linalg.solve_discrete_lyapunov(A, B @ B.T)
    return float((C @ P @ C.T + D @ D.T)[0, 0])


def l2sq_allpole_closed_form(a1, a2):
    """||1/(1 + a1 z^-1 + a2 z^-2)||_2^2 (Oppenheim and Schafer)."""
    return (1 + a2) / ((1 - a2) * ((1 + a2) ** 2 - a1 ** 2))


def impulse(sections, n):
    sos = np.array([np.r_[b, a] for b, a in sections])
    x = np.zeros(n)
    x[0] = 1.0
    return signal.sosfilt(sos, x)


def impulse_length(sections, tol=1e-17):
    rmax = max(abs(np.roots(a)).max() for _, a in sections)
    return int(np.ceil(np.log(tol) / np.log(rmax))) + 64


def l1(sections):
    return float(np.abs(impulse(sections, impulse_length(sections))).sum())


def linf(sections):
    sos = np.array([np.r_[b, a] for b, a in sections])
    _, h = signal.sosfreqz(sos, worN=GRID, fs=FS)
    return float(np.abs(h).max())


def as_sections(sos):
    return [(s[:3].copy(), s[3:].copy()) for s in sos]


# ---------------------------------------------------------------- scaling

HEADROOM = 0.98        # target section-output norm, leaves room for coefficient
                       # quantization gain error and accumulated roundoff


def scale(sos, norm="linf", target=HEADROOM):
    """Scale numerators so every section output has norm `target` from the input.

    m_k is the norm of the unscaled cascade up to section k; multiplying
    section k's numerator by m_{k-1}/m_k (with m_0 = target) makes the
    scaled cumulative norm equal to target at every section output.
    With 'linf' a full-scale sinusoid never overflows; with 'l1' no input
    bounded by 1 can overflow (the cost is a smaller signal, hence lower SNR).
    """
    secs = as_sections(sos)
    meas = linf if norm == "linf" else l1
    m_prev, out = target, []
    for k in range(len(secs)):
        m_k = meas(secs[:k + 1])
        b, a = secs[k]
        out.append(np.r_[b * m_prev / m_k, a])
        m_prev = m_k
    return np.array(out)


# ---------------------------------------------------------------- quantization

def coef_frac_bits(sos, word=16):
    """Largest F such that every coefficient fits a signed `word`-bit int."""
    mx = np.abs(sos).max()
    int_bits = max(0, int(np.floor(np.log2(mx))) + 1)
    return word - 1 - int_bits


def quantize(coefs, frac):
    ints = np.round(np.asarray(coefs) * 2.0 ** frac).astype(np.int64)
    return ints, ints / 2.0 ** frac


def predicted_noise_var(sos_q, q=Q15):
    """Output roundoff variance of the DF1 cascade, one source per section."""
    secs = as_sections(sos_q)
    total = 0.0
    for k in range(len(secs)):
        g = [(np.array([1.0, 0.0, 0.0]), secs[k][1])] + secs[k + 1:]
        total += l2sq(g)
    return q * q / 12.0 * total


def quant_shift(acc, frac, mode):
    """Drop `frac` fractional bits from an integer accumulator."""
    if mode == "round":                 # round half up, what a MAC + add-half does
        return (acc + (1 << (frac - 1))) >> frac
    if mode == "floor":                 # plain arithmetic shift (two's complement truncation)
        return acc >> frac
    if mode == "magnitude":             # truncate toward zero
        return acc >> frac if acc >= 0 else -((-acc) >> frac)
    raise ValueError(mode)


def df1_cascade_fixed(x_int, sos_int, frac, mode="round"):
    """Bit-exact DF1 biquad cascade. Returns (y_int, saturation_count)."""
    sig = [int(v) for v in x_int]
    sat = 0
    half = 1 << (frac - 1)
    for b0, b1, b2, _, a1, a2 in (tuple(int(c) for c in s) for s in sos_int):
        x1 = x2 = y1 = y2 = 0
        out = [0] * len(sig)
        for n, x in enumerate(sig):
            acc = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            if mode == "round":
                y = (acc + half) >> frac
            else:
                y = quant_shift(acc, frac, mode)
            if y > INT16_MAX:
                y, sat = INT16_MAX, sat + 1
            elif y < INT16_MIN:
                y, sat = INT16_MIN, sat + 1
            out[n] = y
            x2, x1 = x1, x
            y2, y1 = y1, y
        sig = out
    return np.array(sig, dtype=np.int64), sat


def to_q15(x):
    return np.clip(np.round(np.asarray(x) / Q15), INT16_MIN, INT16_MAX).astype(np.int64)


# ---------------------------------------------------------------- ordering

def ordering_study(sos, frac=None, norm="linf"):
    """Predicted output noise for every section order (pairing fixed)."""
    rows = []
    for perm in itertools.permutations(range(len(sos))):
        s = scale(sos[list(perm)], norm)
        f = coef_frac_bits(s) if frac is None else frac
        _, sq = quantize(s, f)
        rows.append((perm, predicted_noise_var(sq), f))
    return rows


# ---------------------------------------------------------------- coefficient sensitivity

def spec_metrics(sos):
    """(passband ripple dB, worst stopband attenuation dB rel. passband max, max pole radius)."""
    _, hp = signal.sosfreqz(sos, worN=PASS_GRID, fs=FS)
    _, hs = signal.sosfreqz(sos, worN=STOP_GRID, fs=FS)
    gp = 20 * np.log10(np.abs(hp))
    gs = 20 * np.log10(np.abs(hs).max())
    rmax = max(abs(np.roots(s[3:])).max() for s in sos)
    return gp.max() - gp.min(), gp.max() - gs, rmax


def direct_form_metrics(b, a):
    """Spec metrics of a quantized high-order direct form.

    The response is evaluated through the roots of the quantized polynomials
    (tf2sos), which is the same transfer function but avoids evaluating an
    8th-order polynomial near its clustered roots.
    """
    rmax = abs(np.roots(a)).max()
    if rmax >= 1.0:
        return np.inf, -np.inf, rmax
    ripple, atten, _ = spec_metrics(signal.tf2sos(b, a))
    return ripple, atten, rmax


def meets_spec(m, rp_tol=0.15, rs_min=59.5):
    ripple, atten, rmax = m
    return rmax < 1.0 and ripple <= rp_tol and atten >= rs_min


def int_bits_needed(coefs):
    mx = np.abs(coefs).max()
    return max(0, int(np.floor(np.log2(mx))) + 1)


def min_frac_bits_sos(sos, lo=6, hi=32):
    for f in range(lo, hi + 1):
        _, sq = quantize(sos, f)
        if meets_spec(spec_metrics(sq)):
            return f
    return None


def min_frac_bits_direct(b, a, lo=6, hi=40):
    for f in range(lo, hi + 1):
        _, bq = quantize(b, f)
        _, aq = quantize(a, f)
        if meets_spec(direct_form_metrics(bq, aq)):
            return f
    return None


def pole_sensitivity(a):
    """dp_i/da_k for A(z) = z^N + a_1 z^(N-1) + ... + a_N.

    From A(p_i) = 0: dp_i = -p_i^(N-k) / prod_{j != i}(p_i - p_j) da_k. Close
    poles make the denominator tiny, which is the whole case against
    high-order direct forms.
    """
    p = np.roots(a)
    n = len(p)
    S = np.empty((n, n), dtype=complex)
    for i in range(n):
        den = np.prod([p[i] - p[j] for j in range(n) if j != i])
        for k in range(1, n + 1):
            S[i, k - 1] = -p[i] ** (n - k) / den
    return p, S


# ---------------------------------------------------------------- limit cycles

def limit_cycle_bound(a1, a2, emax_lsb):
    """Rigorous amplitude bound for any zero-input cycle, in LSB.

    On a periodic zero-input orbit y = (1/A) * e exactly, with |e| <= emax,
    so |y| <= emax ||1/A||_1.
    """
    return emax_lsb * l1([(np.array([1.0, 0, 0]), np.array([1.0, a1, a2]))])


def zero_input_cycles(a1_int, a2_int, frac, mode, B):
    """All zero-input periodic orbits of a quantized 2nd-order recursion.

    Enumerates every state (y1, y2) in [-B, B]^2 as a node of the
    deterministic successor map; states that leave the box go to a sink.
    Repeated squaring of the map (idx <- idx[idx]) lands every state on its
    terminal cycle after 2^40 steps, and the image is the union of cycles.
    Returns (max |y| over nonzero cycles, list of distinct cycles).
    """
    w = 2 * B + 1
    y1, y2 = np.meshgrid(np.arange(-B, B + 1), np.arange(-B, B + 1), indexing="ij")
    y1, y2 = y1.ravel(), y2.ravel()
    acc = -a1_int * y1 - a2_int * y2
    if mode == "round":
        y = (acc + (1 << (frac - 1))) >> frac
    elif mode == "floor":
        y = acc >> frac
    else:
        y = np.where(acc >= 0, acc >> frac, -((-acc) >> frac))
    sink = w * w
    inside = np.abs(y) <= B
    nxt = np.where(inside, (y + B) * w + (y1 + B), sink)
    idx = np.r_[nxt, sink]
    for _ in range(40):
        idx = idx[idx]
    on_cycle = np.unique(idx)
    on_cycle = on_cycle[on_cycle != sink]
    if on_cycle.size and np.any(nxt[on_cycle] == sink):
        raise RuntimeError("cycle state leaves the box; enlarge B")
    succ = np.r_[nxt, sink]
    seen, cycles = set(), []
    for s in on_cycle:
        if s in seen:
            continue
        cyc, t = [], s
        while t not in seen:
            seen.add(t)
            cyc.append(t)
            t = succ[t]
        cycles.append(np.array(cyc))
    amp = 0
    nonzero = []
    for c in cycles:
        ys = c // w - B
        if np.any(ys != 0):
            nonzero.append(ys)
            amp = max(amp, int(np.abs(ys).max()))
    return amp, nonzero
