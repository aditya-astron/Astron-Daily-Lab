# 089 - Fixed-Point Elliptic IIR Cascade for a 16-bit MCU

**Domain:** Embedded firmware / Signal processing  **Language:** Python (numpy, scipy)

## Problem

A rate-gyro channel sampled at 1 kHz needs an anti-alias low-pass before
decimation: flat to 40 Hz (0.1 dB ripple), at least 60 dB down from 50 Hz.
The minimum elliptic filter is 8th order with a pole at r = 0.9925 (Q = 17),
and it has to run in Q15 on a 16-bit MCU with a wide MAC accumulator.

Getting the float design right is the easy part. The firmware questions are:
in which order do the biquads go, how are they scaled, how many coefficient
bits are needed, which quantizer, and does the filter hum on its own when
the input goes quiet? Each answer here is a prediction checked against a
bit-exact integer simulation.

## Approach and equations

**Structure.** Direct-form-I biquads; each section accumulates
`b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2` exactly and quantizes once to Q15, so
each section contributes one roundoff source e_k with variance q^2/12
(q = 2^-15). That error is fed back through the section's own poles and then
through every later section:

    G_k(z) = 1/A_k(z) * prod_{j>k} H_j(z)
    var(out) = q^2/12 * sum_k ||G_k||_2^2

The H2 norms come from a discrete Lyapunov solve on a section-by-section
series state space (never the multiplied-out 8th-order polynomial), checked
against the closed form `||1/A||^2 = (1+a2) / ((1-a2)((1+a2)^2 - a1^2))` and
the impulse-response energy.

**Scaling.** Numerators are scaled so every section output has the same norm
from the input: m_k is the norm of the first k unscaled sections and section
k's numerator gets m_{k-1}/m_k. L-infinity (peak gain) protects against
full-scale sinusoids; L1 (sum |h|) is a hard guarantee for any |x| < 1. The
target is 0.98, not 1: without it, the 0.16 % gain error from Q14
coefficients was enough to saturate a full-scale tone.

**Ordering.** All 24 section orders are scaled and scored by predicted noise.

**Coefficient sensitivity.** For A(z) = z^N + a1 z^(N-1) + ... + aN,

    dp_i/da_k = -p_i^(N-k) / prod_{j!=i} (p_i - p_j)

Clustered poles make the denominator tiny, which is why a high-order direct
form is hopeless. The minimum fractional bits that keep the spec
(ripple <= 0.15 dB, attenuation >= 59.5 dB, stable) are searched for both
forms.

**Limit cycles.** On any zero-input periodic orbit y = (1/A) * e exactly, so
|y| <= max|e| * ||1/A||_1. That bound defines a finite box of states; every
state in it is a node of the deterministic successor map, and repeated
squaring of the map (`idx = idx[idx]`, 40 times) drops every state onto its
terminal cycle. The image is the exact set of limit cycles, checked against
brute-force simulation on a smaller section.

## Results

Shipped coefficients (order 1, 3, 0, 2; Q14; L-infinity scaling to 0.98):

    b0      b1      b2     a1      a2
    2305   -4178   2305  -30166  14384
    5667  -10832   5667  -31464  16139
     736    -735    736  -29341  13213
    8456  -16010   8456  -30951  15479

* Section order changes output noise by 4.67 dB (best +30.51 dB re q^2/12,
  scipy's order +33.34 dB, worst +35.18 dB). Best order: SNR 67.4 dB for a
  full-scale passband sine.
* Bit-exact simulation, 200k samples: measured roundoff variance is 0.997x
  the prediction. Floor truncation gives the same variance but a -80.9 LSB
  output bias (predicted -81.0 from the DC gains of G_k). Magnitude
  truncation's error tracks the signal's sign, sits in the passband where
  G_k peaks, and is 59x the rounding noise.
* Overflow: L-infinity scaling passes a 0.999 FS tone at the peak gain
  frequency whether it starts smoothly or abruptly, but sign-matched
  worst-case inputs (L1 gain 2.78) saturate it 839 times. L1 scaling: zero
  saturations on the same inputs, for 5.68 dB less SNR.
* Coefficients: the cascade meets spec with 12 fractional bits (14-bit
  words). The 8th-order direct form needs |a_k| up to 54.3, 6 integer bits
  and 29 fractional bits (36-bit words); in 16 bits (Q9) its largest pole
  lands at r = 1.367, unstable. Worst pole sensitivity is 1.4e5 for the
  direct form against 7.3 for any biquad.
* Limit cycles in the Q = 17 section: rounding allows 27 nonzero cycles up to
  58 LSB (periods 1 to 34), above Jackson's 0.5/(1-a2) = 33.4 LSB estimate
  and inside the 168 LSB L1 bound. Floor truncation: up to 66 LSB. Magnitude
  truncation: none at all for this section.

Firmware recommendation: this order, rounding in the data path, and either
L1 scaling or L-infinity with saturation if the sensor front end cannot
produce adversarial sequences. If an idle-tone of up to 58 LSB matters
(it would show up as a 40 Hz line on a quiet gyro), add magnitude truncation
in the sharp section only, or dither.

## How to run

    pip install numpy scipy pytest
    python3 study.py           # full study, ~3 s
    python3 -m pytest -q       # 21 tests, ~5 s

## Verification

`test_iir_fixed.py` checks: float design meets spec; ||1/A||^2 three ways to
1e-9; cascade state space vs `sosfilt` impulse response; every scaled node
at the target norm; quantizer modes on hand-worked values; a single FIR
section's roundoff equal to q^2/12; bit-exact noise within 8 % of the
prediction; floor bias equal to the DC noise-gain prediction within 5 %; the
ordering spread; the overflow behaviour of both norms; the shipped Q14
filter meeting spec; direct form unstable in 16 bits; first-order pole
sensitivity against exact roots within 2 %; the limit-cycle map search
against brute force for all three quantizers; and every reported cycle
reproduced by the integer recursion.

## Sample output

See `sample_output.txt`.
