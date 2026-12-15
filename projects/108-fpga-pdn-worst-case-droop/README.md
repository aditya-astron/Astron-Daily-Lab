# 108 - FPGA Core-Rail PDN: Target Impedance vs Worst-Case Droop

**Domain:** Electronics and circuit analysis

## Problem

A payload-processor FPGA core rail runs at 0.85 V with a +-3 % transient
budget (25.5 mV) and 5 A load steps. The usual rule sets a target impedance
Zt = 25.5 mV / 5 A = 5.1 mOhm and adds decoupling until |Z| seen by the die
stays under Zt at every frequency.

Questions:

1. What is the cheapest mix of bulk and ceramic capacitors that meets Zt
   from 1 kHz to 1 GHz?
2. Does that design actually hold 25.5 mV for every load the FPGA can draw
   (any waveform between 0 and 5 A), or only for a single step?
3. What does it cost to guarantee the budget against the worst case?

## Model

Lumped two-node network (`pdn.py`):

    board node:  VRM (0.8 mOhm + 12 nH), N x {470u polymer, 22u 0805,
                 4.7u 0603, 1u 0402} as series R-L-C with mounted ESL,
                 20 nF plane capacitance
    package:     0.5 mOhm + 4 pH from board node to die
    die node:    4 uF on-die/in-package capacitance; load drawn here

N identical parts lump exactly to R/N, L/N, NC. The board admittance is
linear in the part counts, so |Z| for all 1.4 million count combinations
is one broadcast sum.

## Worst-case droop (reverse pulse technique)

With droop d = z * i, z the impulse response of Z, and any load
0 <= i(t) <= dI starting from idle:

    max droop      = dI * int max(z, 0) dt
    max overshoot  = dI * int max(-z, 0) dt
    max p-p swing  = dI * int |z| dt,       droop - overshoot = dI Z(0)

The bound is attained by drawing dI exactly while z(T - t) > 0. z is a sum
of modes r_k exp(lam_k t) from the state-space eigendecomposition, so the
lobe areas between zero crossings are exact closed-form integrals.

The only single-frequency bound is a sinusoidal load between 0 and dI,
giving dI (Z(0) + max|Z|)/2. A square wave does no better: the first
Fourier coefficient of a signal with range M - m is at most (M - m)/pi.

## Verification (`test_pdn.py`)

- State-space transfer function equals the branch-admittance impedance to 1e-9.
- Impulse-response area equals Z(0) = R_vrm + R_pkg to 1e-9.
- N parts lumped vs N separate branches: identical Z and worst case.
- Parallel R||L||C closed form: z = d/dt[e^{-at} sin(wd t)]/(C wd), so
  int max(z,0) = g1/(1 - r), r = exp(-a pi/wd); matched to 1e-9, and to the
  high-Q limit 2R/pi.
- Worst-case load replayed through segment-exact matrix-exponential
  stepping reproduces the bound to 1e-9; 30 random loads never exceed it.
- Step droop and screening integral checked against the exact versions.

## Results

| design | parts | max \|Z\| | 5 A step | worst case |
|---|---|---|---|---|
| cheapest meeting Zt: 3 x 470u, 2 x 22u, 44 x 1u | 49 | 5.09 mOhm | 16.7 mV | 34.7 mV (1.36x budget) |
| best of 1100 Zt-passing designs with 49-57 parts | 57 | <= Zt | - | 28.4 mV |
| greedy + local search: 6 x 470u, 4 x 22u, 4 x 4.7u, 71 x 1u | 85 | 4.21 mOhm (0.82 Zt) | 11.5 mV | 25.4 mV |

- The screened design has three tanks, at 37 kHz (VRM L vs bulk),
  0.55 MHz (bulk ESL vs MLCC bank) and 22 MHz (board + package L vs Cdie).
  All have Q of 1.7-3, so the high-Q estimate (L/C)/R is only good to
  4-90 %. The frequency 1/(2 pi sqrt(LC)) is within 8 %.
- A single step uses only 65 % of the budget. The worst-case load, a
  42-edge pattern lining up the 22 MHz ringing with the 37 kHz VRM
  tank, reaches 136 %. Every design that passes Zt with up to 57 parts
  fails the budget (28.4-36.2 mV), and designs with the same part count
  differ by up to 7.7 mV.
- Guaranteeing 25.5 mV against every load pattern took 85 parts, 36 more
  than the Zt screen, and max |Z| of 0.82 Zt. The worst case scales with
  int |z|, which is set by how much the rail rings, not by the height of
  the highest impedance peak.
- Part 3b is greedy plus a local search, not a proven minimum. The only
  cheap necessary condition (max |Z| <= 8.9 mOhm) leaves too many
  combinations to search exhaustively.

## Run

    pip install numpy scipy pytest
    python3 study.py         # ~30 s
    python3 -m pytest -q     # 10 tests

Full output in `sample_output.txt`.
