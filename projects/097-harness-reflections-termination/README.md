# 097 - Harness Reflections and Termination: Bergeron, FDTD and Laplace-Domain Line Solvers

## Problem

A differential data link between two spacecraft boxes runs over a few metres
of 100 ohm twisted pair. With nanosecond edges the harness is a transmission
line, and the termination choice decides overshoot, ringing, static power
and eye opening. Goals:

- build three independent line solvers and verify them against closed forms
  and against each other
- compare no termination, series, parallel and AC (R-C) termination on a
  3 m harness, for a single edge and for a 20 Mbit/s PRBS7 pattern
- find the length at which an unterminated line starts to ring, and test
  the usual Td < tr/2 and Td < tr/6 rules
- size how far a 24 AWG pair can go at 20 Mbit/s once conductor skin effect
  is included

Odd-mode model: driver is a Thevenin source with 20 ohm differential output
resistance, receiver is 12 kohm in parallel with 5 pF, velocity 0.70 c
(PTFE), edges are 2 ns 10-90 %.

## Approach and equations

**Bergeron (method of characteristics), lossless line.** Forward and
backward waves reduce the line to two delayed relations between end voltages
and currents (I1 into the line, I2 into the load):

    V2(t) + Z0 I2(t) = V1(t - Td) + Z0 I1(t - Td)
    V1(t) - Z0 I1(t) = V2(t - Td) - Z0 I2(t - Td)

The load is a conductance plus series R-C branches (R = 0 is the receiver
capacitance, R > 0 an AC termination), each replaced by its trapezoidal
companion model, so the load equation stays scalar at every step. With
dt = Td/M the delay is exact: resistive cases are exact at the samples and
reactive ones converge at second order.

**FDTD** on the RLGC telegrapher equations (Yee leapfrog, half-cell end
nodes holding the source and load), second order in dz at fixed Courant
number. Used only as an independent check of the Laplace solver on lossy
lines.

**Laplace-domain reference.** For per-metre Z(s) = Zint(s) + sL and
Y(s) = G + sC, Z0 = sqrt(Z/Y), gamma = sqrt(ZY):

    V2/Vs = Z0/(Z0+Rs) (1+GL) e^{-gamma l} / (1 - Gs GL e^{-2 gamma l})

evaluated on s = sigma + j w_k and inverted by FFT with e^{sigma t}
re-weighting. Only the first half of a window of length T is kept and
sigma T = 2 ln(1e7), which pushes the periodisation error below 1e-7. The
source is an erf edge, Vs(s) = V e^{s^2 tau^2/2 - s t0}/s with
tr(10-90) = 2.5631 tau. Its Gaussian spectrum makes frequency truncation
negligible.

**Skin effect.** Per conductor the high-frequency internal impedance is
sqrt(s mu0/sigma)/(2 pi r). The loop model is Zint = sqrt(Rdc^2 + K^2 s),
which equals Rdc at DC, follows (1+j) sqrt(f) at high frequency and is
analytic in the right half plane, so it stays causal. On a matched line
with no DC resistance the step response is erfc(a / 2 sqrt t),
a = K l / (2 Z0). Proximity effect and dielectric loss (small for PTFE at
these rates) are left out.

## Verification (test_tline.py, 15 tests)

- Bergeron vs closed-form lattice bounce series (open, 150, 47, 100 ohm):
  1e-11.
- Laplace solver vs lattice: 3e-10.
- Matched source into a pure capacitor vs the closed-form erf-through-RC
  response: 2e-5.
- Bergeron vs Laplace with the 5 pF receiver: observed order 2.00, 6e-5 at
  M = 400.
- AC termination driven by a bit pattern from a DC initial state matches
  the Laplace solver.
- FDTD vs Laplace on a lossy RLGC line: observed order 2.00, 1e-4 at
  nz = 800.
- Damped-FFT inversion of e^{-a sqrt s}/s vs erfc: 2e-13.
- Skin-effect line (matched, negligible Rdc, 30 m) vs erfc: within 2e-3.
  The residual comes from the frequency dependence of Z0.
- 24 AWG: 84.2 mohm/m per conductor, 20.9 um skin depth at 10 MHz, model
  R(10 MHz) within 1 % of the skin-depth formula. PRBS7 has period 127 with
  64 ones.

## Results

**Terminations on 3 m (Td = 14.3 ns), single edge:**

| case | V_dc | overshoot | settle 5 % | static power (+-1 V drive) |
|---|---|---|---|---|
| none | 0.998 | 66.5 % | 220 ns | 0.08 mW |
| series 80 ohm | 0.992 | 0 | 16.4 ns | 0.08 mW |
| parallel 100 ohm | 0.833 | 7.8 % | 44 ns | 6.94 mW |
| AC 100 ohm + 470 pF | 0.998 | 11.3 % | 72 ns | 0.08 mW |

- Series termination is the clean single-receiver answer.
- With parallel termination the 20 ohm driver leaves Gs = -0.67, so the
  small reflection from the 5 pF receiver comes back inverted as a 7.8 %
  bump.

**20 Mbit/s PRBS7 eye.** Series and parallel termination both give 100 % of
their DC swing. For AC termination the capacitor sets the outcome:

- RC = 0.15 Td (22 pF) acts like no termination and gives a 0.80 eye.
- RC of about 3 Td, close to one bit (470 pF), gives the full 2.0 V eye
  with zero static power.
- Larger C (2.2 nF, 10 nF) turns the termination back into a DC-coupled
  100 ohm load on the bit time scale, adding pattern-dependent baseline
  wander: 0.85 and 0.77 of the open-circuit swing.

**Critical length.** Unterminated with this driver and receiver, overshoot
reaches 10 % at Td/tr = 0.146, about tr/6.8 (6 cm at 2 ns, 0.31 m at
10 ns edges). At the popular Td = tr/2 limit the overshoot is already 53 %.
The tr/6 rule is the one that matches a 10 % budget.

**Long 24 AWG harness, parallel terminated:**

- The rise time follows the erfc skin-effect estimate up to about 10 m:
  3.27 ns simulated vs 3.32 ns hand estimate.
- Beyond that, the DC resistance cuts the slow sqrt(f) tail short. The
  90 % point is also referenced to the lower DC level, so the rise time
  grows more slowly than l^2: 67 ns simulated vs 265 ns pure-skin estimate
  at 100 m.
- The 20 Mbit/s eye drops to 50 % of ideal at 149 m.

## How to run

    python study.py            # full study, ~20 s (sample_output.txt)
    python -m pytest -q        # verification

Needs numpy and scipy, plus pytest for the tests.

## Sample output (abridged)

    A. Solver cross-checks (2 ns edge, Z0 = 100, Rs = 20)
       Bergeron vs lattice, RL =   inf: max |dV| = 1.9e-11
       Bergeron vs Laplace, 5 pF rx, M = 400: 5.97e-05   order 2.00
       FDTD vs Laplace, lossy RLGC, nz = 800: 1.03e-04   order 2.00

    C. Unterminated line (Rs = 20, 12k || 5 pF): overshoot vs Td/tr, tr = 2 ns
       overshoot reaches   10 % at Td/tr = 0.146  (6.1 cm at 2 ns, 0.31 m at 10 ns)

    D. 24 AWG pair: loop R_dc = 168.1 mohm/m, R(10 MHz) = 1.035 ohm/m
       length[m]  rise10-90[ns]  erfc_hand[ns]  eye20M[V]  eye/ideal
            10          3.27          3.32        1.568     0.941
           100         66.84        264.65        1.085     0.651
       eye falls to 50 % of ideal at 149.1 m for 20 Mbit/s

## References

- H. W. Dommel, "Digital computer solution of electromagnetic transients in
  single- and multiphase networks", IEEE Trans. PAS-88 (1969), for the
  Bergeron line model.
- C. R. Paul, Analysis of Multiconductor Transmission Lines, 2nd ed., Wiley
  (2008), ch. 8 (FDTD terminations).
- H. Johnson and M. Graham, High-Speed Signal Propagation, Prentice Hall
  (2003), on skin-effect step response and termination.
