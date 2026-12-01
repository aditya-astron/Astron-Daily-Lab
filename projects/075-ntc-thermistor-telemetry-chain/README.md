# 075 - NTC Thermistor Telemetry Chain: Curve Fit, Divider Choice, Error Budget and Flight Table

**Domain:** Electronics / Embedded firmware  **Language:** C11 (libm only)

## Problem

Most spacecraft temperatures come from 10 kOhm NTC thermistors read through a
resistor divider by a housekeeping ADC. The channel looks trivial, but the
numbers that matter are easy to get wrong:

- How much accuracy does the Beta model throw away against a 3-term
  Steinhart-Hart fit?
- Which series resistor should go in the divider? There are at least four
  textbook answers and they give different hardware.
- What is the real accuracy at -40 C and +125 C once ADC INL, part tolerances
  and self-heating are added?
- How large must an integer lookup table be so that firmware conversion is not
  the dominant error?

Channel assumed here: thermistor on the low side of a divider from the ADC
reference (ratiometric, so reference drift cancels), 12-bit SAR ADC, operating
range -40..+85 C, table range -40..+125 C.

## Approach and equations

**Reference law** (`ntc.c`). The part is described by the extended
Steinhart-Hart form with published coefficients for a 10 kOhm, B25/85 = 3977 K
NTC:

    1/T = a + b x + c x^2 + d x^3,   x = ln(R / R25)

R(T) is solved by Newton on the cubic. Recomputing B25/85 = ln(R25/R85) /
(1/T25 - 1/T85) from the coefficients gives 3976.95 K, matching the datasheet.

**Derivatives of the law.** Differentiating P(x(T)) = 1/T implicitly:

    x'  = -1 / (T^2 P'(x))                       (= alpha, the %/K coefficient)
    x'' = 2 / (T^3 P'(x)) - P''(x) x'^2 / P'(x)

**Divider.** ratio u = Rt / (Rs + Rt), du/dT = Rs Rt x' / (Rs + Rt)^2.
Candidate series resistors:

| criterion | result |
|---|---|
| max slope at Tm | Rs = R(Tm) for any law, since x' does not depend on Rs |
| inflection at Tm | d/dT ln\|u'\| = 0 gives Rs = Rt (1 + q)/(1 - q), q = -x''/x'^2. For a Beta part q = -2T/B and this reduces to the familiar Rs = R(T)(B - 2T)/(B + 2T) |
| 3-point linearising | u1 + u3 = 2 u2 gives Rs = (R1R2 + R2R3 - 2R1R3)/(R1 + R3 - 2R2) |
| minimax degC/LSB | \|u'(T)\| is unimodal in T, so the worst resolution over the range is at an end; bisect Rs until \|u'(T_lo)\| = \|u'(T_hi)\| |

Each is rounded to the nearest E96 value.

**Error budget.** Each term converted to degC through the local slope:
quantisation 0.5 LSB, INL 2 LSB, Rs 0.1 %, R25 1 % (dT = dR/R / |alpha|),
B 0.5 % (dT = T^2 |1/T - 1/T25| dB/B), table error from an exhaustive sweep,
and self-heating P/delta with P = Vref^2 Rt/(Rs + Rt)^2 at 3.3 V and a
1.5 mW/K dissipation constant. Self-heating is a bias and is added linearly
in the RSS column.

**Flight conversion** (`lut.c`). int16 centi-degC nodes on a uniform code grid
of h = 2^s codes, anchored on the cold-limit code so the last node is a real
code. Conversion is integer-only, no division:

    T = T_k + round((T_{k+1} - T_k) f / h)

with rounding on the magnitude to avoid right-shifting negatives. Codes outside
the table range return LUT_HOT or LUT_COLD with a clamped value, which also
flags a shorted or open sensor. Nodes are the ideal temperature at the centre
of each code bin, (code + 0.5)/4096.

## Verification (`test_ntc.c`, 39 465 checks)

- B25/85 from the coefficients within 1 K of the datasheet 3977 K; R(25 C) = 10 kOhm.
- R(T) / T(R) round trip to 1e-9 K from -55 to +150 C; alpha against a
  finite difference of ln R to 1e-7.
- 3-point fit passes its nodes to 1e-9 K; both fits recover the coefficients
  of data generated from an exact 3-term law.
- du/dT against finite differences; Rs = R(Tm) is a local slope maximum;
  u'' = 0 at the inflection design (1e-4 of the off-design value); the general
  inflection formula equals the Beta closed form to 1e-12 on a Beta part;
  linearising Rs gives equal steps to 1e-12; minimax ends balanced to 1e-10
  and its worst-case slope beats Rs +/- 3 %.
- R25 +1 % perturbation read back through the nominal law matches
  ln(1.01)/|alpha| within 1 %.
- E96 rounding against known values.
- Every in-range ADC code for h = 8..128: status OK, output monotone, error
  within h^2/8 max|T''| + 0.01 C (node and output rounding), nodes
  reproduced exactly, hot and cold limit codes exact to one code, code 0 and
  4095 flagged HOT and COLD.

## How to run

    make test     # verification
    make run      # design study, output as in sample_output.txt

## Sample output (abridged)

    B25/85 from the coefficients: 3976.95 K  (datasheet 3977 K)

    model                               -40..85 C -40..125 C
    Beta, B25/85                         2988.7 mK  2988.7 mK
    Steinhart-Hart, -40/25/125 C          121.1 mK   121.1 mK
    Steinhart-Hart, least squares 1/T      66.3 mK   133.0 mK

    criterion                          Rs exact      E96   C/LSB -40   C/LSB +85    worst C/LSB  codes
    max slope at mid, Rs = R(Tm)          11165    11300      0.1158      0.0976   0.1158 @ -40   3607
    inflection at mid (exact law)          8565     8660      0.1488      0.0788   0.1488 @ -40   3541
    inflection at mid (Beta formula)       8181     8250      0.1558      0.0759   0.1558 @ -40   3526
    3-point linearising                    9681     9760      0.1329      0.0866   0.1329 @ -40   3575
    minimax degC/LSB over range           12452    12400      0.1062      0.1054   0.1062 @ -40   3623

     T [C]   C/LSB   quant     INL      Rs     R25       B     LUT selfheat |     sum     RSS
       -40  0.1062   0.053   0.212   0.015   0.151   0.254   0.019    0.020 |   0.725   0.389
        25  0.0226   0.011   0.045   0.023   0.228   0.000   0.008    0.145 |   0.461   0.379
        85  0.1054   0.053   0.211   0.032   0.316   0.360   0.016    0.043 |   1.030   0.570
       125  0.3610   0.181   0.722   0.038   0.383   0.668   0.107    0.015 |   2.113   1.092

         h  nodes   bytes   max err [C]     at T [C]
        16    241     482         0.107        122.4
        32    121     242         0.368        119.8

## Findings

- The Beta model is 3 K off at -40 C; both 3-term Steinhart-Hart fits stay within
  0.13 K. Ground software should never use the Beta model outside its two
  calibration points.
- The linearising and inflection designs, common in application notes, optimise
  the middle of the range and give up resolution where it is scarce. The minimax
  resistor (12.4 kOhm) balances the two ends at 0.106 C/LSB, 20 % better at
  -40 C than the linearising 9.76 kOhm and 29 % better than the inflection design.
- Above 85 C the channel is dominated by B tolerance and INL, not by the ADC
  word length; a 1 % R25 part alone costs 0.15 to 0.38 C across the range.
- Self-heating with continuous excitation peaks near 25 C at 0.15 K. Pulsing the
  divider at 10 % duty brings it under 0.02 K.
- Interpolation error scales as h^2 and concentrates at the hot end, where codes
  are packed tightly. h = 16 (482 bytes) keeps the table under 0.11 C everywhere
  and under 0.02 C across -40..+85 C; h = 32 is acceptable if the hot end
  only needs survival-limit monitoring.
