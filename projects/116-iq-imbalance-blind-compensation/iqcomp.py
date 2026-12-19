# Astron Built this AP
# Project 116 | Signal processing | Blind IQ imbalance compensation for a low-IF receiver
# Author: Aditya (aditya-astron)
# Date: 2026-12-19 IST
"""
Quadrature imbalance model, blind compensation and its estimation-noise floor.

A downconverter with Q-branch gain g and phase error phi produces

    y_I = x_I,   y_Q = g (x_Q cos phi - x_I sin phi)
    y   = mu x + nu conj(x),  mu = (1 + g e^{-j phi})/2,  nu = (1 - g e^{j phi})/2

so every component at +f leaks a mirror copy to -f, scaled by
IRR = |mu|^2 / |nu|^2 = (1 + 2 g cos phi + g^2) / (1 - 2 g cos phi + g^2).

The compensator z = y + w conj(y) removes the image when w = -nu / conj(mu).
For a proper (circular) input, E[x^2] = 0, so w is the root of E[z^2] = 0:

    conj(m2) w^2 + 2 P w + m2 = 0,  m2 = E[y^2],  P = E|y|^2
    w = -m2 / (P + sqrt(P^2 - |m2|^2))        (small root)

which reduces to -nu/conj(mu) exactly with population moments. With N samples
the residual image coefficient is r = mu* (w_hat - w) ~= -c m2x_hat / (2 P),
c = (|mu|^2 - |nu|^2)/conj(mu), so the residual IRR is |c|^2 / E|r|^2 =
4 P^2 / E|m2x_hat|^2. For Gaussian x (Isserlis),
E|m2x_hat|^2 = (1/N^2) sum_ij 2 R(i-j)^2 -> (2/N) int S(f) S(-f) df, so

    IRR_res ~= 2 N / gamma,   gamma = int S(f) S(-f) df / (int S)^2

The estimation noise comes only from the spectrum overlapping its own mirror.
A flat band symmetric about DC filling a fraction beta of fs gives 2 N beta;
a low-IF signal whose mirror lands on empty spectrum converges far faster.

The LMS form w <- w - mu_s z^2 has, linearised about w with independent
circular samples (kurtosis kappa = E|x|^4/P^2),

    E|delta|^2 = mu_s |c|^4 kappa P / (2a - mu_s a^2 kappa P),  a = 2(|mu|^2 - |nu|^2)

and time constant tau = 1/(mu_s a P), i.e. the same floor as a block of 2 tau.
"""
import numpy as np


# ---------------------------------------------------------------- model

def imbalance_coeffs(gain_db, phase_deg):
    g = 10.0 ** (gain_db / 20.0)
    p = np.radians(phase_deg)
    mu = 0.5 * (1.0 + g * np.exp(-1j * p))
    nu = 0.5 * (1.0 - g * np.exp(1j * p))
    return mu, nu


def irr_closed_form(gain_db, phase_deg):
    g = 10.0 ** (gain_db / 20.0)
    cp = np.cos(np.radians(phase_deg))
    return (1 + 2 * g * cp + g * g) / (1 - 2 * g * cp + g * g)


def apply_imbalance(x, gain_db, phase_deg):
    """Branch-level model (not the mu/nu shortcut) so the two can be cross-checked."""
    g = 10.0 ** (gain_db / 20.0)
    p = np.radians(phase_deg)
    yi = x.real
    yq = g * (x.imag * np.cos(p) - x.real * np.sin(p))
    return yi + 1j * yq


def db(x):
    return 10.0 * np.log10(x)


# ---------------------------------------------------------- compensation

def blind_w(y):
    """Small root of the sample circularity condition mean(z^2) = 0."""
    m2 = np.mean(y * y)
    p = np.mean(np.abs(y) ** 2)
    return -m2 / (p + np.sqrt(max(p * p - abs(m2) ** 2, 0.0)))


def compensate(y, w):
    return y + w * np.conj(y)


def residual_coeffs(mu, nu, w):
    """z = c x + r conj(x) after compensation with w."""
    return mu + w * np.conj(nu), nu + w * np.conj(mu)


def residual_irr(mu, nu, w):
    c, r = residual_coeffs(mu, nu, w)
    return abs(c) ** 2 / abs(r) ** 2


def lms_w(y, step, w0=0.0):
    """Sample-by-sample w <- w - step * z^2; returns the trajectory.

    y may be (N,) or (N, runs) to adapt independent records in parallel.
    """
    y = np.asarray(y, dtype=complex)
    w = np.full(y.shape[1:], w0, dtype=complex)
    out = np.empty(y.shape, dtype=complex)
    for n in range(y.shape[0]):
        z = y[n] + w * np.conj(y[n])
        w = w - step * z * z
        out[n] = w
    return out


# ---------------------------------------------------- estimation theory

def block_m2_var_gaussian(R, N):
    """E|mean(x^2)|^2 over N samples of circular Gaussian x, R[k] = E[x_{n+k} conj(x_n)], k >= 0.

    Isserlis gives E[x_i^2 conj(x_j)^2] = 2 R(i-j)^2 -- the square, not |R|^2,
    so the phase of R matters: a spectrum offset from DC averages out faster.
    """
    k = np.arange(len(R))
    wts = np.where(k == 0, 1.0, 2.0) * np.clip(N - k, 0, None)
    return 2.0 * np.sum(wts * (R * R).real) / N ** 2


def block_residual_irr_pred(R, N, mu, nu, var_m2=None):
    """Predicted |c|^2/E|r|^2 for the block estimator (linearised)."""
    c, _ = residual_coeffs(mu, nu, -nu / np.conj(mu))
    P = R[0].real
    v = block_m2_var_gaussian(R, N) if var_m2 is None else var_m2
    Er2 = abs(c) ** 2 * v / (4 * P * P)
    return abs(c) ** 2 / Er2


def mirror_overlap(S):
    """gamma = int S(f) S(-f) df / (int S)^2 on a uniform FFT grid over one sample rate.

    Large-N block floor: IRR_res ~= 2 N / gamma. A flat spectrum symmetric about
    DC filling a fraction beta of the band has gamma = 1/beta.
    """
    Sm = np.roll(S[::-1], 1)          # S(-f) on the FFT grid
    return np.mean(S * Sm) / np.mean(S) ** 2


def lms_residual_irr_pred(mu, nu, step, P, kappa):
    a = 2 * (abs(mu) ** 2 - abs(nu) ** 2)
    c, _ = residual_coeffs(mu, nu, -nu / np.conj(mu))
    Ed2 = step * abs(c) ** 4 * kappa * P / (2 * a - step * a * a * kappa * P)
    return abs(c) ** 2 / (abs(mu) ** 2 * Ed2), 1.0 / (step * a * P)


# ------------------------------------------------------------- signals

def rrc_taps(beta, sps, span):
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1 - beta + 4 * beta / np.pi
        elif abs(abs(4 * beta * ti) - 1) < 1e-9:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                       + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) \
                   / (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h * h))


def qpsk_symbols(rng, n):
    b = rng.integers(0, 4, n)
    return np.exp(1j * (np.pi / 4 + np.pi / 2 * b))


def shaped_qpsk(rng, nsym, sps, h):
    up = np.zeros(nsym * sps, dtype=complex)
    s = qpsk_symbols(rng, nsym)
    up[::sps] = s
    return np.convolve(up, h)[: nsym * sps] * np.sqrt(sps), s


def tone_irr(gain_db, phase_deg, n=4096, k=301):
    """Measured image rejection of a bin-centred test tone."""
    x = np.exp(2j * np.pi * k * np.arange(n) / n)
    Y = np.fft.fft(apply_imbalance(x, gain_db, phase_deg))
    return abs(Y[k]) ** 2 / abs(Y[n - k]) ** 2


# ------------------------------------------------------ low-IF scenario

def low_if_link(rng, N_sym, gain_db, phase_deg, blocker_db, snr_db, method, sps=8, f_if=0.25,
                beta=0.35, lms_step=None):
    """Desired QPSK at +f_if, blocker at -f_if; returns post-matched-filter SINR (dB) and w."""
    h = rrc_taps(beta, sps, 16)
    d, sd = shaped_qpsk(rng, N_sym, sps, h)
    b, _ = shaped_qpsk(rng, N_sym, sps, h)
    n = np.arange(len(d))
    x = d * np.exp(2j * np.pi * f_if * n) + 10 ** (blocker_db / 20) * b * np.exp(-2j * np.pi * f_if * n)
    # Unit power per sample, so Es = sps and N0 = sigma2 at fs = 1.
    sigma2 = sps * 10 ** (-snr_db / 10)
    x = x + np.sqrt(sigma2 / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    y = apply_imbalance(x, gain_db, phase_deg)
    if method == "none":
        w = 0.0
        z = y
    elif method == "block":
        w = blind_w(y)
        z = compensate(y, w)
    elif method == "lms":
        wt = lms_w(y, lms_step)
        w = wt[-1]
        z = y + wt * np.conj(y)   # causal: each sample uses the current estimate
    elif method == "ideal":
        mu, nu = imbalance_coeffs(gain_db, phase_deg)
        w = -nu / np.conj(mu)
        z = compensate(y, w)
    else:
        raise ValueError(method)
    bb = z * np.exp(-2j * np.pi * f_if * n)
    mf = np.convolve(bb, h)[len(h) - 1:]
    r = mf[: N_sym * sps: sps] / np.sqrt(sps)
    keep = slice(len(r) // 4 if method == "lms" else 20, len(r) - 20)
    r, s = r[keep], sd[keep]
    gain = np.vdot(s, r) / np.vdot(s, s)   # LS complex gain absorbs c and filter scaling
    e = r - gain * s
    return db(abs(gain) ** 2 / np.mean(abs(e) ** 2)), w


# ----------------------------------------------------------------- main

def gaussian_case(rng, mu, nu, gdb, pdeg, width, fc, floor, N, trials):
    """Band-limited circular Gaussian (+ white floor) through the block estimator."""
    L = 401
    n = np.arange(L) - L // 2
    h = (np.ones(1) if width >= 1.0 else width * np.sinc(width * n) * np.hanning(L)).astype(complex)
    if width < 1.0:
        h *= np.exp(2j * np.pi * fc * n)
    h /= np.sqrt(np.sum(abs(h) ** 2))
    R = np.array([np.sum(h[k:] * np.conj(h[: len(h) - k])) for k in range(len(h))])
    R[0] += floor
    S = np.abs(np.fft.fft(h, 1 << 14)) ** 2 + floor
    gamma = mirror_overlap(S)
    pred = block_residual_irr_pred(R, N, mu, nu)
    c = residual_coeffs(mu, nu, -nu / np.conj(mu))[0]
    er2 = np.empty(trials)
    for t in range(trials):
        wn = (rng.standard_normal(N + len(h)) + 1j * rng.standard_normal(N + len(h))) / np.sqrt(2)
        x = np.convolve(wn, h, mode="valid")[:N]
        if floor > 0:
            x = x + np.sqrt(floor / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
        w = blind_w(apply_imbalance(x, gdb, pdeg))
        er2[t] = abs(residual_coeffs(mu, nu, w)[1]) ** 2
    return gamma, pred, abs(c) ** 2 / np.mean(er2), er2


def low_if_composite(rng, N, sps=8, f_if=0.25, beta=0.35, blocker_db=40.0, snr_db=20.0):
    """Received low-IF composite before the IQ mixer: desired, image blocker, noise."""
    h = rrc_taps(beta, sps, 16)
    nsym = N // sps + 2 * 16 + 1
    d, _ = shaped_qpsk(rng, nsym, sps, h)
    b, _ = shaped_qpsk(rng, nsym, sps, h)
    n = np.arange(N)
    d, b = d[16 * sps: 16 * sps + N], b[16 * sps: 16 * sps + N]
    s2 = sps * 10 ** (-snr_db / 10)
    return (d * np.exp(2j * np.pi * f_if * n) + 10 ** (blocker_db / 20) * b * np.exp(-2j * np.pi * f_if * n)
            + np.sqrt(s2 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N)))


def low_if_spectrum(sps=8, f_if=0.25, beta=0.35, blocker_db=40.0, snr_db=20.0, nfft=1 << 16):
    """Composite PSD on the FFT grid, its autocorrelation, and gamma for it and one channel."""
    h = rrc_taps(beta, sps, 16)
    H = np.abs(np.fft.fft(h, nfft)) ** 2      # mean over the band = 1: unit power per sample
    sh = int(round(f_if * nfft))
    S = np.roll(H, sh) + 10 ** (blocker_db / 10) * np.roll(H, -sh) + sps * 10 ** (-snr_db / 10)
    R = np.fft.ifft(S)                         # R[k] = E[x_{n+k} conj(x_n)]
    return S, R, mirror_overlap(S), mirror_overlap(H)


def main():
    rng = np.random.default_rng(116)
    gdb, pdeg = 0.5, 3.0
    mu, nu = imbalance_coeffs(gdb, pdeg)
    print("Front end: gain 0.5 dB, phase 3.0 deg")
    print(f"  IRR closed form {db(irr_closed_form(gdb, pdeg)):.3f} dB, tone test {db(tone_irr(gdb, pdeg)):.3f} dB")
    print(f"  w = -nu/conj(mu) = {(-nu/np.conj(mu)):.6f}")

    print("\nBlock estimator residual IRR, Gaussian input (2000 trials each)")
    print("  width  centre  floor     N     2N/gamma   finite-N pred   Monte Carlo")
    for width, fc, floor, N in [(1.0, 0.0, 0.0, 1000), (0.25, 0.0, 0.0, 4000), (0.25, 0.0, 0.0, 16000),
                                (0.25, 0.1, 0.0, 4000), (0.25, 0.2, 1e-3, 4000)]:
        gamma, pred, mc, _ = gaussian_case(rng, mu, nu, gdb, pdeg, width, fc, floor, N, 2000)
        print(f"  {width:5.2f}  {fc:5.2f}  {floor:6.0e} {N:6d}   {db(2*N/gamma):7.2f} dB   {db(pred):7.2f} dB"
              f"      {db(mc):7.2f} dB")

    s = 2.0 * rng.integers(0, 2, 20000) - 1.0
    for f0 in (0.0, 0.01234):
        x = s * np.exp(2j * np.pi * f0 * np.arange(len(s)))
        x = x + 0.1 * (rng.standard_normal(len(s)) + 1j * rng.standard_normal(len(s))) / np.sqrt(2)
        w = blind_w(apply_imbalance(x, gdb, pdeg))
        print(f"\nBPSK + noise, CFO {f0:.5f} cyc/sample: |w| = {abs(w):.4f}, "
              f"residual IRR {db(residual_irr(mu, nu, w)):.1f} dB")

    print("\nLMS steady state, white input, P = 1 (linearised floor vs block of 2 tau)")
    for name, kappa in (("QPSK", 1.0), ("Gaussian", 2.0)):
        for step in (1e-3, 1e-4):
            pred, tau = lms_residual_irr_pred(mu, nu, step, 1.0, kappa)
            print(f"  {name:8s} step {step:.0e}: tau {tau:6.0f}, floor {db(pred):.2f} dB, "
                  f"block 2*tau {db(4*2*tau/kappa):.2f} dB")

    print("\nLow-IF QPSK RRC 0.35, 8 sps, IF = 2 Rs, blocker at the image +40 dB, Es/N0 20 dB")
    _, R_link, g_link, g_one = low_if_spectrum()
    print(f"  analog SIR {db(irr_closed_form(gdb, pdeg)) - 40:.1f} dB, so 15 dB SIR needs 55 dB of image rejection")
    print(f"  symmetric-spectrum law (one channel at DC, 1/gamma = {1/g_one:.4f}): N = {10**5.5*g_one/2:.3g} samples")
    print(f"  actual composite spectrum: gamma = {g_link:.3g}, N = {10**5.5*g_link/2:.3g} samples")
    c = residual_coeffs(mu, nu, -nu / np.conj(mu))[0]
    print("  block estimator on the composite (QPSK + QPSK + noise), 500 records each:")
    print("         N   2N/gamma   Gaussian finite-N   Monte Carlo")
    for N in (256, 2048, 16384):
        er2 = [abs(residual_coeffs(mu, nu, blind_w(apply_imbalance(low_if_composite(rng, N), gdb, pdeg)))[1]) ** 2
               for _ in range(500)]
        print(f"    {N:6d}   {db(2*N/g_link):5.1f} dB      {db(block_residual_irr_pred(R_link[:N], N, mu, nu)):5.1f} dB"
              f"        {db(abs(c)**2/np.mean(er2)):5.1f} dB")
    step = 2e-8
    P = 1e4 + 1 + 8 * 0.01
    floor, tau = lms_residual_irr_pred(mu, nu, step, P, 2.0)
    print(f"  LMS step {step:.0e}: tau {tau:.0f} samples, block-equivalent floor 2(2 tau)/gamma "
          f"{db(4*tau/g_link):.1f} dB")
    print("  end-to-end, matched filter SINR (one record each):")
    for method, nsym, kw in (("none", 20000, {}), ("ideal", 20000, {}), ("block", 250, {}),
                             ("block", 2500, {}), ("block", 20000, {}), ("lms", 20000, {"lms_step": step})):
        sinr, w = low_if_link(rng, nsym, gdb, pdeg, 40.0, 20.0, method, **kw)
        extra = "" if method in ("none", "ideal") else f", residual IRR {db(residual_irr(mu, nu, w)):.1f} dB"
        print(f"    {method:5s} {nsym*8:7d} samples: SINR {sinr:6.2f} dB{extra}")


if __name__ == "__main__":
    main()
