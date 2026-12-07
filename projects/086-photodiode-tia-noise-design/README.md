# 086 - Photodiode Transimpedance Amplifier: Bandwidth, Stability and Noise

**Domain:** Electronics and circuit analysis  **Language:** Python (numpy, scipy)

## Problem

A 1550 nm OOK optical receiver (InGaAs PIN, Cd = 4 pF, 0.95 A/W, 1 nA dark,
0.5 pF of pad) needs a shunt-feedback TIA. Three classes of input stage are
on the table: a low-en bipolar amp (400 MHz GBW, 1.1 nV, 2.5 pA), a wideband
JFET amp (1.6 GHz, 4.5 nV, 2 fA, but 6.5 pF of input capacitance) and a
general CMOS amp (100 MHz, 7 nV, 4 fA). For a given bit rate:

- What Rf and Cf give a flat (Butterworth) response at f3 = 0.7 x bit rate?
- Which noise source dominates, and what sensitivity at BER 1e-9 results?
- What happens when the required Cf is smaller than a real resistor's own
  ~0.1 pF shunt capacitance?
- Which input stage wins, and where do the crossovers sit?

## Approach and equations

With A(s) = wt/s the closed loop is exactly second order (CT = Cin + Cf):

    Zt(s) = -Rf wt / (s^2 Rf CT + s (1 + wt Rf Cf) + wt)
    w0^2 = wt / (Rf CT),   2 zeta w0 = (1 + wt Rf Cf) / (Rf CT)

**Exact design.** Fixing w0 and zeta gives Rf CT = wt/w0^2 and
Rf Cf = 2 zeta/w0 - 1/wt, so

    Rf = (wt/w0^2 - 2 zeta/w0 + 1/wt) / Cin

No iteration, and the usual Cf ~ sqrt(2 Cin / (wt Rf)) falls out as the
large-wt limit. If that Cf is below the 0.1 pF floor, Cf is pinned at
0.1 pF and Rf is lowered (Brent) until the now over-damped response meets f3.

**Noise.** Current sources at the summing node (in, 4kT/Rf, 2qId) see Zt.
The voltage noise en sees the noise gain, and NG/Zt = 1/Zf + 1/Zin exactly,
so en is an input current en (1/Rf + jwCT). Both normalised integrals

    int_0^inf dx / ((1-x^2)^2 + 4 zeta^2 x^2) = int_0^inf x^2 dx / (...) = pi / (4 zeta)

are equal (x -> 1/x), which gives the input-referred noise in closed form:

    sigma_in^2 = (pi f0 / 4 zeta) [ in^2 + 4kT/Rf + 2 q Id + en^2/Rf^2 + en^2 (2 pi f0 CT)^2 ]

**Sensitivity.** Thermal-limited OOK with infinite extinction:
P_avg = Q sigma_in / R, Q = sqrt(2) erfcinv(2 BER) = 5.9978 at 1e-9.

**Independent checks.** A small modified-nodal-analysis solver (R, C,
sources, s-dependent VCVS) computes Zt and the en path with no use of the
closed forms; noise is also computed as an H2 norm through a Lyapunov
equation (frequency normalised by w0 for conditioning) and by brute
log-grid quadrature with an analytic 1/f^2 tail. The nodal model is then
re-run with A0 = 1e5 and a second open-loop pole to see where the
single-pole design stops being trustworthy.

## How to run

    pip install numpy scipy pytest
    python3 study.py        # about 2 s, output in sample_output.txt
    python3 -m pytest -q    # 9 tests, under 1 s

## Verification

- Both normalised integrals equal pi/(4 zeta) by adaptive quadrature to
  1e-8 for zeta = 0.3 to 2.5; Butterworth f3 factor exactly 1 and
  sqrt(sqrt2 - 1) for critical damping.
- Hand calculation of Rf for the JFET stage (74.43 kOhm) and the textbook
  Cf approximation within 5 %.
- Nodal solver vs closed-form Zt and the en-path identity: max error
  9e-16 from 1 kHz to 10 GHz. Nodal solver itself checked on a divider.
- Noise: closed form vs Lyapunov within 2e-16, vs quadrature within 3e-9.
  Rf thermal and dark shot terms match hand values with ENBW = 1.1107 f3.
- Step response overshoot 4.3214 %, equal to exp(-pi).
- With a Cf floor, the nodal f3 lands on the target to 1e-6.
- Signal shot noise at the computed sensitivities is at most 10 % of the
  circuit noise rms (0.02 dB), so the thermal-limited formula is valid.

## Results (25 Mbit/s, f3 = 17.5 MHz)

| Stage | Rf | Cf | Dominant noise | Total (nA rms) | Sensitivity |
|-------|----|----|----------------|----------------|-------------|
| bipolar low-en | 22.99 k | 542 fF | in (11.0 nA) | 12.60 | -40.99 dBm |
| JFET wideband | 74.43 k | 172 fF | en w CT (24.4 nA) | 24.46 | -38.11 dBm |
| CMOS general | 4.28 k | 2.63 pF | en w CT (41.2 nA) | 42.68 | -35.70 dBm |

- The JFET amp's 4x GBW buys a 3.2x larger Rf, but its 11 pF input node
  makes en w CT the whole budget; the bipolar amp's 2.5 pA current noise
  costs less. The CMOS amp is also marginal here: its 250 MHz second pole
  pushes the real f3 5.4 % past target.
- The 0.1 pF Cf floor matters at low rates, and hurts the fast amp most:
  the JFET stage wants 6.8 fF at 1 Mbit/s, and with 0.1 pF it must drop Rf
  from 47 MOhm to 2.4 MOhm, ending up over-damped (zeta 2.3) with poles far
  above f3 where en w CT grows as f0^3 - a 7.1 dB loss (4.4 dB at 3 Mbit/s,
  1.0 dB at 10 Mbit/s).
- Best stage by rate: CMOS below 7.8 Mbit/s (its low GBW needs a Cf above the
  floor), bipolar from there to about 50 Mbit/s, and the JFET above that,
  where the bipolar and CMOS designs fail the realisability check. The
  bipolar/JFET crossover from noise alone is 7.99 Mbit/s.

## Sample output (excerpt)

```
6. Sensitivity (dBm, BER 1e-9) vs bit rate, Cf >= 0.10 pF
  Mbit/s   bipolar low-en    JFET wideband     CMOS general   best (valid)
       1          -48.10           -51.99           -57.59    CMOS general
      10          -43.47           -43.16           -42.33    bipolar low-en
      25          -40.99           -38.11           -35.70*   bipolar low-en
     100          -34.11*          -28.88           -23.97*   JFET wideband
bipolar/JFET crossover: 7.99 Mbit/s
bipolar/CMOS crossover: 7.81 Mbit/s
```

Full output in `sample_output.txt`.
