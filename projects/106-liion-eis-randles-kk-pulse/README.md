# 106 - Li-ion Cell Impedance Spectroscopy: CNLS Fit, Kramers-Kronig Check and Pulse Resistance

**Domain:** Spacecraft power systems

## Problem

A battery health check on orbit: during a quiet period the power subsystem
injects a small sinusoidal current into one 3 Ah 18650-class NMC cell (50 %
SOC, 20 C) and sweeps 10 kHz down to 1 mHz. From the spectrum we want the
ohmic, charge-transfer and diffusion resistances, trended over the mission.

Questions:

1. Can a modulus-weighted complex least-squares (CNLS) fit recover the
   Randles parameters, and are its error bars honest?
2. How low must the sweep go? Every decade at the bottom costs 10x the time.
3. A 4 h sweep is long enough for the cell to drift (still cooling after a
   charge, eclipse thermal swing). Does a Kramers-Kronig test catch it, and
   what does missed drift do to the fit?
4. The BMS needs pulse resistance and an n-RC model, not a spectrum. How
   well do 1-3 RC models fitted to the spectrum reproduce the real step
   response, and how far is the 1 kHz ACIR from 10 s DC resistance?

## Approach

Modified Randles cell (`s = j w`):

    Z(s)  = s L + R0 + 1 / (Q s^n + 1/(Rct + Zw))
    Zw(s) = Rd coth(sqrt(s tau)) / sqrt(s tau)            reflective finite Warburg

Reflective because lithium cannot leave the particle: at low frequency
`Zw -> Rd/3 + 1/(s C_int)`, `C_int = tau/Rd`; at high frequency it is the
semi-infinite 45 deg line `Rd/sqrt(s tau)`.

- **CNLS**: Levenberg-Marquardt on `(Z_model - Z)/|Z|`, parameters in log
  space. Uncertainty from the Jacobian, the Cramer-Rao bound
  `(J^T J)^-1 sigma^2` at the truth, and 300 Monte Carlo fits.
- **Step response**: fixed Talbot inversion of `Z(s)/s` (Abate-Valko),
  M = 20. The CPE branch cut and Warburg poles sit on the negative real axis
  where the contour allows them.
- **Lin-KK** (Schoenleber 2014): M Voigt elements with log-spaced fixed
  time constants plus R0, L and a series C, fitted linearly. M chosen by the
  `mu < 0.85` criterion, then `chi^2` of the residuals against the known
  noise; `p < 0.01` flags the spectrum.
- **Drift**: R0, Rct, Rd scale by `1 + alpha t/T` through a descending sweep
  (3 cycles + 1 s per point).
- **ECM**: `R0 + L + n x (R||C) + series Cs`, fitted to the same spectrum.

Verification (`test_eis.py`, 12 tests):

- Talbot vs exact RC step and the reflective-Warburg pole series
  `Rd [t/tau + 1/3 - (2/pi^2) sum exp(-k^2 pi^2 t/tau)/k^2]`: 1e-13.
- Warburg short-time law `2 Rd sqrt(t/(pi tau))`, low/high-frequency limits.
- ZARC apex `-Im = (Rct/2) tan(n pi/4)` at `1/(2 pi (Rct Q)^(1/n))`; CPE with
  n = 1 equals an ideal R||C to 1e-12.
- Cell step response with n = 1 tends to `R0 + R C^2/(C+Q)^2 + t/(C+Q)`
  (double layer shares charge with C_int) to 1e-9.
- Noiseless CNLS from a start 0.3-3x off: recovered to 1e-8.
- Monte Carlo scatter within 30 % of the CRB (80 fits); full study: 1-9 %.
- Lin-KK accepts the causal spectrum (p > 0.01), rejects its complex
  conjugate (time-reversed) at 5 % rms.

## Results

| | |
|---|---|
| sweep 10 kHz-1 mHz | 71 points, 4.07 h, 90 % of it below 10 mHz |
| CNLS 1-sigma (0.2 % noise) | R0 0.05 %, Rct 0.14 %, Rd 0.50 %, tau 0.83 %; MC within 9 % of CRB, bias < 0.04 % |
| sweep stopped at 10 mHz (25 min) | Rd 31 %, tau 61 %; only `Rd/sqrt(tau)` known (0.7 %) |
| sweep stopped at 3 mHz (1.4 h) | Rd 1.9 %, tau 4.3 % |
| 2 % drift over the sweep | Lin-KK flags 10 % of spectra; fit biases Rd +5.1 %, tau +5.9 % (10 sigma, 7 sigma) |
| 5 % drift | flagged 100 %; Rd +13 %, tau +16 % |
| ACIR (1 kHz) vs DCIR 10 s | 20.1 vs 41.1 mOhm (2.05x) |
| 1RC / 2RC / 3RC error at 10 s | -2.71 / -0.09 / -0.22 mOhm; Cs 21 / 7 / 5 % low |

Takeaways: the diffusion parameters need the sweep to reach ~3x below the
diffusion corner, which is where nearly all the time goes; Rct is measured
early in a descending sweep and is barely touched by drift, but Rd and tau
pick up bias an order of magnitude above their noise before the KK test
reliably sees it, so trend Rd only from sweeps taken at thermal equilibrium.
An ACIR spec says little about pulse sag: the 10 s resistance is twice it.
A 2RC model holds pulse sag within 0.9 mOhm (2.4 %) out to 60 s and
3RC within 0.4 mOhm, but every ECM
fitted to this band underestimates the OCV-slope capacitance, which the BMS
uses as its SOC integrator.

## Run

    pip install numpy scipy pytest
    python3 study.py          # ~3 s
    python3 -m pytest -q      # 12 tests

Files: `eis.py` (models, Talbot, CNLS, Fisher, Lin-KK), `study.py`,
`test_eis.py`, `sample_output.txt`.

## Sample output (excerpt)

    4. Lin-KK against drift during the sweep
    stationary: M=22, mu=0.845, chi2/dof=0.819, p=0.92
     drift % flagged %  mean chi2/dof Rct bias %  Rd bias % tau bias %
           0         0          1.003      -0.00      -0.00      -0.00
           1         2          1.038      -0.03       2.51       2.88
           2        10          1.175      -0.06       5.08       5.88
           3        65          1.406      -0.08       7.72       9.04
           5       100          2.161      -0.13      13.20      15.89

    5. Pulse resistance: exact step response vs n-RC ECMs
    ACIR (Re Z at 1 kHz) 20.10 mOhm; DCIR 10 s 41.14 mOhm = 2.05 x ACIR
         model    0.01s     0.1s       1s      10s      30s      60s     300s     Cs F
         exact   28.713   34.973   36.837   41.141   45.677   50.131   74.970
           1RC   +0.173   +2.185   +0.452   -2.708   -4.703   -5.344   +0.319     7868
           2RC   +0.114   +0.259   -0.889   -0.092   +0.452   -0.181   +0.797     9314
           3RC   +0.169   +0.323   -0.192   -0.215   +0.392   +0.064   +0.627     9508

Assumptions: linear small-signal response, single-particle diffusion with
one time constant, drift modelled as a linear ramp in resistances; cell
parameters are representative, not from a datasheet. With n < 1 the CPE
admittance `Q s^(n-1)` grows without bound as `s -> 0`, a known artefact
that matters only far below the sweep.

References: B. A. Boukamp, J. Electrochem. Soc. 142 (1995) 1885;
M. Schoenleber et al., Electrochim. Acta 131 (2014) 20; J. Abate and
P. P. Valko, Int. J. Numer. Meth. Eng. 60 (2004) 979.
