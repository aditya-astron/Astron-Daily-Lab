# 088 - Low-Thrust Maximum-Radius Orbit Raising: Direct Collocation vs Indirect Shooting

**Domain:** Numerical methods / Optimal control  **Language:** Python (numpy, scipy)

## Problem

Bryson and Ho's classic transfer: a 4536 kg spacecraft with a 3.78 N,
Isp 5700 s thruster starts on a circular 1 AU heliocentric orbit and thrusts
continuously for 193 days. Steering the thrust angle only, what is the
largest circular orbit it can end on, and what does the steering law look
like? Then the mission question: how long does it take to reach a circular
orbit at Mars' radius?

The point is to solve the same optimal control problem two independent
ways, make them agree, and check each against the optimality conditions
rather than trusting either solver on its own.

## Approach and equations

Canonical units (mu = 1, r0 = 1 AU, TU = 58.13 days), polar state (r, u, v):

    r' = u
    u' = v^2/r - 1/r^2 + a(t) sin(phi)
    v' = -u v / r      + a(t) cos(phi),      a(t) = T / (1 - mdot t)

with T = 0.1405, mdot = 0.0749, tf = 3.32. Maximise r(tf) subject to
u(tf) = 0, v(tf) = r(tf)^-1/2.

**Direct.** Hermite-Simpson collocation (separated form) on N segments:

    x_m = (x_0 + x_1)/2 + h/8 (f_0 - f_1)
    x_1 = x_0 + h/6 (f_0 + 4 f_m + f_1)

giving 4(2N+1) unknowns. SLSQP solves the NLP with an analytic constraint
Jacobian; meshes 8 -> 16 -> 32 -> 64 warm-start each other.

**Indirect.** With H = lambda . f, maximising H gives
(sin phi, cos phi) = (lu, lv)/|(lu, lv)| and lambda' = -dH/dx. The terminal
constraints add multipliers nu1, nu2; eliminating them leaves

    lr(tf) - 1 - lv(tf) / (2 r(tf)^1.5) = 0

so single shooting solves 3 equations for lambda(0) (DOP853, rtol 1e-12).

**Bridging the two.** The NLP multipliers are not used. Instead the
costate ODE (linear in lambda) is swept backward along the direct state
trajectory from lambda(tf) = (1 + nu2/(2 r^1.5), nu1, nu2): three sweeps
give lambda(t) as an affine function of (nu1, nu2), and the condition
lu cos(phi) - lv sin(phi) = 0 with the direct control is linear in nu, so a
least-squares solve recovers the costates. That lambda(0) is the shooting
guess.

**Checks.** The mass is not constant, so H is not conserved; instead
H(tf) - H(0) must equal the integral of the explicit dH/dt =
|(lu, lv)| T mdot / m^2. Tests cover the Jacobian (finite differences),
the h^5 local defect on an exact Kepler arc, lambda' = -dH/dx, the
maximum-H control law over a 20001-point grid, conservation on a coast arc,
and agreement of both solutions with Bryson and Ho's 1.525.

## Results

- Indirect: **r_f = 1.52527770 AU** (Bryson and Ho: 1.525), terminal
  residuals below 1e-15.
- Direct r_f error vs indirect: 6.5e-4, 6.5e-5, -1.8e-6, -5.8e-8 for
  N = 8 ... 64; order 4.9 between 32 and 64. At N = 64 the thrust angle
  matches to 0.22 deg; the largest gap sits just before the fast swing.
- Costates recovered from the direct solution land within 5.9e-5 of the
  converged lambda(0), and the fitted nu match lambda(tf) to 6e-5.
- H rises from 0.31304 to 0.35621; the integral of the explicit dH/dt
  matches to 2.4e-13.
- The thrust angle rotates monotonically from 24.6 deg to 311.6 deg,
  swinging through 180 deg (radial component flips inward) at 1.69 TU at a
  peak of 1127 deg/TU (19 deg/day).
- Minimum time to a circular orbit at 1.523679 AU: **3.3155 TU =
  192.74 days**, 1126 kg of propellant. This is where the 3.3155 that some
  benchmark write-ups use for tf comes from; Bryson and Ho's own 193 days is
  3.32 TU.

## How to run

    pip install numpy scipy pytest
    python3 study.py         # about 50 s (dense SLSQP at N = 64), output in sample_output.txt
    python3 -m pytest -q     # 7 tests, about 6 s

## Sample output (excerpt)

    2. Indirect solution (Pontryagin, single shooting on lambda(0))
    lambda(0)            [1.8773359790, 0.9289336558, 2.0251562175]
    final state          r = 1.525277700649  u = 8.80e-16  v - r^-1/2 = -4.44e-16
    r_f = 1.52527770 AU   (Bryson & Ho quote 1.525)

    3. Direct solution (Hermite-Simpson collocation, SLSQP)
       N   vars   r_f            r_f - r_f(indirect)   ratio
       8     68   1.5259249315   +6.472e-04                -
      16    132   1.5253422177   +6.452e-05             10.0
      32    260   1.5252759264   -1.774e-06            -36.4
      64    516   1.5252776430   -5.768e-08             30.8

    7. Minimum time to a circular orbit at Mars' radius
    tf* = 3.315508 TU = 192.74 days, propellant 1126.4 kg

Reference: A. E. Bryson and Y.-C. Ho, *Applied Optimal Control*, 1975, Sec. 2.5.
