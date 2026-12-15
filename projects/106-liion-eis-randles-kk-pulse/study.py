# Astron Built this AP
# Project 106 | Spacecraft power systems | Li-ion cell impedance spectroscopy: CNLS fit, Kramers-Kronig check and pulse resistance
# Author: Aditya (aditya-astron)
# Date: 2026-12-15 IST
"""
EIS of a 3 Ah 18650-class NMC cell at 50 % SOC, 20 C, as a battery health
check run by the power subsystem during a quiet orbit. Galvanostatic sweep
10 kHz -> 1 mHz, 10 points/decade, 0.2 % proportional noise per component.

1. Spectrum and sweep time.
2. CNLS recovery: Jacobian covariance vs Cramer-Rao vs Monte Carlo.
3. How low must the sweep go? Diffusion parameter uncertainty vs fmin.
4. Lin-KK: detecting drift during the 4 h sweep, and what undetected drift
   does to the fitted parameters.
5. From spectrum to pulse resistance: exact step response vs n-RC ECMs
   fitted to the same spectrum, and ACIR vs DCIR.
"""

import numpy as np
import eis

P_TRUE = np.array([0.4e-6, 0.020, 0.015, 1.5, 0.85, 0.030, 300.0])
REL_SIGMA = 0.002
F = eis.freq_grid(1e4, 1e-3, 10)
S = 2j * np.pi * F


def section(title):
    print()
    print(title)
    print("-" * len(title))


def fmt_params(p):
    L, R0, Rct, Q, n, Rd, tau = p
    return (f"L={L*1e6:.4f} uH R0={R0*1e3:.4f} Rct={Rct*1e3:.4f} mOhm "
            f"Q={Q:.4f} n={n:.4f} Rd={Rd*1e3:.4f} mOhm tau={tau:.2f} s")


def spectrum():
    section("1. Spectrum")
    z = eis.z_cell(S, P_TRUE)
    _, T = eis.sweep_times(F)
    print(f"points {len(F)}, sweep time {T/3600:.2f} h "
          f"(last decade {np.sum(3/F[F < 1e-2] + 1)/T*100:.0f} % of it)")
    for fq in (1e3, 100.0, 10.0, 1.0, 0.1, 0.01, 1e-3):
        zz = eis.z_cell(np.array([2j * np.pi * fq]), P_TRUE)[0]
        print(f"  f={fq:8.3f} Hz  Z = {zz.real*1e3:7.3f} {zz.imag*1e3:+8.3f}j mOhm")
    L, R0, Rct, Q, n, Rd, tau = P_TRUE
    f_dl = 1 / (2 * np.pi * (Rct * Q) ** (1 / n))
    print(f"double-layer arc apex {f_dl:.1f} Hz, diffusion corner 1/(2 pi tau) = "
          f"{1/(2*np.pi*tau)*1e3:.2f} mHz, C_int = tau/Rd = {tau/Rd:.0f} F")
    return z


def cnls_recovery(z):
    section("2. CNLS recovery from a poor start")
    rng = np.random.default_rng(7)
    zn = eis.add_noise(z, REL_SIGMA, rng)
    p0 = P_TRUE * np.array([3, 1.5, 0.5, 3, 1.1, 2, 0.3])
    p0[4] = 0.95
    p, cov, sr, _ = eis.fit_cnls(F, zn, p0)
    print("start :", fmt_params(p0))
    print("fit   :", fmt_params(p))
    print(f"residual rms {sr*100:.3f} % (noise {REL_SIGMA*100:.1f} %)")
    crb = eis.fisher_sigma(F, P_TRUE, REL_SIGMA)
    jac = np.sqrt(np.diag(cov)) / p

    n_mc = 300
    est = np.empty((n_mc, 7))
    for k in range(n_mc):
        zk = eis.add_noise(z, REL_SIGMA, rng)
        est[k] = eis.fit_cnls(F, zk, P_TRUE * 1.05)[0]
    mc = np.std(np.log(est), axis=0, ddof=1)
    bias = np.mean(est, axis=0) / P_TRUE - 1
    print(f"{'param':>5} {'err/sigma':>9} {'Jacobian %':>11} {'CRB %':>7} {'MC %':>7} {'MC bias %':>10}")
    for i, name in enumerate(eis.PARAM_NAMES):
        print(f"{name:>5} {(p[i]/P_TRUE[i]-1)/crb[i]:9.2f} {jac[i]*100:11.3f} "
              f"{crb[i]*100:7.3f} {mc[i]*100:7.3f} {bias[i]*100:10.3f}")
    return mc / crb


def fmin_trade():
    section("3. Sweep floor vs diffusion uncertainty (CRB, 1-sigma %)")
    print(f"{'fmin Hz':>8} {'sweep h':>8} {'Rct':>7} {'Rd':>10} {'tau':>10} {'sigma_W':>8}")
    v = np.zeros(7)
    v[5], v[6] = 1.0, -0.5       # sigma_W ~ Rd/sqrt(tau): what a short sweep sees
    rows = []
    for fmin in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4):
        ff = eis.freq_grid(1e4, fmin, 10)
        _, T = eis.sweep_times(ff)
        C = eis.fisher_cov_log(ff, P_TRUE, REL_SIGMA)
        sd = np.sqrt(np.diag(C)) * 100
        sw = np.sqrt(v @ C @ v) * 100
        rows.append((fmin, T, sd, sw))
        print(f"{fmin:8.4f} {T/3600:8.2f} {sd[2]:7.3f} {sd[5]:10.3g} {sd[6]:10.3g} {sw:8.3f}")
    return rows


def kk_drift(z):
    section("4. Lin-KK against drift during the sweep")
    zn = eis.add_noise(z, REL_SIGMA, np.random.default_rng(7))
    M, zf, Rk, mu, rr, ri = eis.lin_kk_auto(F, zn)
    M, c2, dof, pv = eis.kk_chi2(F, zn, REL_SIGMA)
    print(f"stationary: M={M}, mu={mu:.3f}, chi2/dof={c2/dof:.3f}, p={pv:.2f}")
    print(f"{'drift %':>8} {'flagged %':>9} {'mean chi2/dof':>14} "
          f"{'Rct bias %':>10} {'Rd bias %':>10} {'tau bias %':>10}")
    n_trials = 60
    out = {}
    for alpha in (0.0, 0.01, 0.02, 0.03, 0.05, 0.10):
        zd = eis.z_cell_drifting(F, P_TRUE, alpha)
        rng = np.random.default_rng(100)
        flags, chis = 0, []
        for _ in range(n_trials):
            _, c2, dof, pv = eis.kk_chi2(F, eis.add_noise(zd, REL_SIGMA, rng), REL_SIGMA)
            flags += pv < 0.01
            chis.append(c2 / dof)
        # noiseless fit isolates the systematic error the drift leaves behind
        pf = eis.fit_cnls(F, zd, P_TRUE)[0]
        b = (pf / P_TRUE - 1) * 100
        out[alpha] = flags / n_trials
        print(f"{alpha*100:8.0f} {flags/n_trials*100:9.0f} {np.mean(chis):14.3f} "
              f"{b[2]:10.2f} {b[5]:10.2f} {b[6]:10.2f}")
    crb = eis.fisher_sigma(F, P_TRUE, REL_SIGMA) * 100
    print(f"CRB 1-sigma for comparison: Rct {crb[2]:.2f} %, Rd {crb[5]:.2f} %, tau {crb[6]:.2f} %")
    return out


def pulse(z):
    section("5. Pulse resistance: exact step response vs n-RC ECMs")
    t = np.array([0.01, 0.1, 1.0, 10.0, 30.0, 60.0, 300.0])
    v_true = eis.step_response(lambda s: eis.z_cell(s, P_TRUE), t)
    acir = eis.z_cell(np.array([2j * np.pi * 1e3]), P_TRUE)[0].real
    print(f"ACIR (Re Z at 1 kHz) {acir*1e3:.2f} mOhm; DCIR 10 s {v_true[3]*1e3:.2f} mOhm "
          f"= {v_true[3]/acir:.2f} x ACIR")
    print("step response dV/I [mOhm]; ECM rows give the error vs exact")
    print(f"{'model':>10} " + " ".join(f"{x:>7g}s" for x in t) + f" {'Cs F':>8} {'fit rms %':>9}")
    print(f"{'exact':>10} " + " ".join(f"{x*1e3:8.3f}" for x in v_true))
    C_int = P_TRUE[6] / P_TRUE[5]
    res = {}
    for n in (1, 2, 3):
        taus = np.logspace(-3, 2.5, n)
        q0 = [0.4e-6, 0.02, C_int]
        for tk in taus:
            q0 += [0.045 / n, tk * n / 0.045]
        model = lambda s, q, n=n: eis.z_ecm(s, q, n)
        q, _, sr, _ = eis.fit_cnls(F, z, np.array(q0), model=model)
        v = eis.step_response(lambda s: model(s, q), t)
        err = (v - v_true) * 1e3
        res[n] = (q, err)
        print(f"{n:>8}RC " + " ".join(f"{e:+8.3f}" for e in err) + f" {q[2]:8.0f} {sr*100:9.3f}")
    print(f"true C_int {C_int:.0f} F (the ECM series C is what turns charge into SOC)")
    return v_true, acir, res


def main():
    z = spectrum()
    cnls_recovery(z)
    fmin_trade()
    kk_drift(z)
    pulse(z)


if __name__ == "__main__":
    main()
