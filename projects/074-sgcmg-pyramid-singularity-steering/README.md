# 074 - SGCMG Pyramid: Momentum Envelope, Singularity Classification and Steering

**Domain:** Attitude control  **Language:** C++17 (no dependencies)

## Problem

Four single-gimbal control moment gyros in the classic pyramid (skew angle
beta = atan(4/3) = 53.13 deg) give a large spacecraft far more torque than
reaction wheels, but the 3x4 Jacobian A(d) from gimbal rates to momentum rate
loses rank on singular surfaces. Some of those surfaces can be steered around
with torque-free null motion and some cannot. The questions:

- What momentum can the array actually hold in each direction?
- Which singular states are traps, and how can that be shown without
  hand-waving?
- What does each steering law (pseudoinverse, singularity-robust, Wie's
  generalised SR) do when a 90 deg slew needs 2.14 h0 and the path runs into
  the internal elliptic singularity at 1.2 h0?

## Approach and equations

Momenta are in units of one rotor momentum h0. With s = sin(beta), c = cos(beta)
the rotor momenta are rotated about gimbal axes g_i, and column i of A is
`g_i x h_i` (`cmg.hpp`).

**Envelope.** Rotor i contributes most along a unit vector u when h_i lies
along u's projection onto its gimbal plane, so the outer surface is

    H(u) = sum_i sqrt(1 - (u.g_i)^2)

This gives 2 + 2c = 3.2 along x and 4s = 3.2 along z (equal only at
beta = 53.13 deg), with a cusp-shaped dimple of 2.826 on each gimbal axis.

**Singular states.** For any u and sign pattern eps_i = +/-1,
`h_i = eps_i unit(u - (u.g_i) g_i)` makes every column orthogonal to u. Along
the null space of A (orthonormal basis E, 4x2) the momentum along u varies as

    u.h(d* + E y) = u.h* - 1/2 y^T Q y,     Q = E^T diag(u.h_i) E

because d^2(u.h_i)/dd_i^2 = -u.h_i. If Q is definite (elliptic), the set of
gimbal angles that hold momentum h* - eps u near d* is the small ellipse
y^T Q y = 2 eps: null motion can only circle the singular point. If Q is
indefinite (hyperbolic), the fibre runs through and away from it.

**Null vector.** For a full-rank 3x4 matrix, `n_i = (-1)^i det(A without
column i)` gives A n = 0 with |n|^2 = det(AA^T) (Cauchy-Binet). The fibre
tracer integrates d' = n/|n| with RK4 and a minimum-norm Newton projection
(`fiber.hpp`).

**Steering laws.**

    PI : d' = A^T (A A^T)^-1 hdot
    SR : d' = A^T (A A^T + lambda I)^-1 hdot,        lambda = 0.01 exp(-10 det(AA^T))
    GSR: d' = A^T (A A^T + lambda E(t))^-1 hdot,     E has off-diagonals 0.01 sin(pi t/2 + phi_k)

**Slew** (`sim.hpp`). Rigid body with J = diag(21400, 20100, 5000) kg m^2 and
h0 = 1000 N m s. The equations are `J w' = -w x (J w + h0 h) - h0 A d'`. The
controller commands a rate along the eigenaxis error, saturated at 0.1 rad/s,
with a 1 rad/s rate loop and gyroscopic feed-forward. Gimbal rates are limited
to 1 rad/s by scaling. Quaternion, body rate and gimbal angles go through RK4
at 2 ms.

## Results

Elliptic point d* = (-90, 0, 90, 0) deg, h = (2c, 0, 0) = 1.2 h0. Q eigenvalues
are 0.158824 and 0.600000, matching the closed forms c^3/(1+c^2) and c.

| eps  | loop closed | semi-axes (measured)  | sqrt(2 eps/q_k)  | max det/eps |
|------|-------------|-----------------------|------------------|-------------|
| 1e-2 | yes         | 0.3892, 0.1827        | 0.3549, 0.1826   | 4.13        |
| 1e-4 | yes         | 0.03551, 0.01826      | 0.03549, 0.01826 | 4.18        |

At the hyperbolic zero-momentum singularity (-90, 90, -90, 90) deg, with Q
eigenvalues -0.8 and +0.8, the fibre walks off to det(AA^T) = 2.37.

90 deg slews (needing 2.14 h0 at the rate limit about x):

| axis        | law | max  |h| | max  |w| (rad/s) | settle (s) | steering error (N m) |
|-------------|-----|----------|------------------|------------|----------------------|
| x           | PI  | 1.200    | 0.0575           | 34.6       | 0                    |
| x           | SR  | 1.200    | 0.0561           | 39.3       | 1236                 |
| x           | GSR | 2.139    | 0.1000           | 24.7       | 940                  |
| x + 1.6 deg | SR  | 2.140    | 0.1000           | 24.4       | 937                  |
| (1,1,0)     | PI  | 1.70     | 0.0825           | 26.5       | 0                    |
| (1,1,0)     | GSR | 2.078    | 0.1000           | 23.5       | 91                   |

PI has zero torque error, so it can never cross an elliptic surface. It
chatters on the singular point with rate commands up to 1e5 rad/s, and its
attitude rate is capped near 2c h0 / Jx = 0.0561 rad/s. Because that is a
sliding mode, its numbers converge only to first order in the step; the run
reports the drift in inertial angular momentum so this is visible. For SR, the
set d1 = -d3, d2 = d4 = 0 is invariant under an x command, and that set runs
straight into d*. SR therefore parks there on the symmetric slew but passes
once the path is generic. GSR's dither gets through either way, at the cost of
a bounded torque error during the crossing. That makes it 37 % faster than SR
about x.

## Verification

`make test` (27 checks, under 1 s):

- The Jacobian matches central differences to 4e-10. The minor null vector
  gives A n = 0 and |n|^2 = det(AA^T) to 1e-15.
- The envelope is exact: 3.2 along x and z. The outer singular state attains
  it, and 40k random states never exceed it. A 72^4 brute-force grid with a
  Newton polish agrees to 1e-6 (see the study).
- All 16 sign patterns at random directions are singular (u orthogonal to
  every column to 4e-16). The outer surface is elliptic everywhere. The Q
  eigenvalues at d* and at the zero-momentum point match closed forms to 1e-12.
- The elliptic fibre closes, its semi-axes match theory to 0.07 %, and
  det/eps stays near 4.2. The hyperbolic fibre escapes.
- PI inverts exactly. SR and GSR collapse onto PI away from singularities. PI
  and SR preserve symmetry, SR is frozen at d*, and the GSR dither moves it.
- In the slews, GSR reaches the rate limit and settles in 24.7 s. Inertial
  angular momentum is conserved to 4e-10 relative. Metrics are converged at
  2 ms vs 1 ms, and SR's parked case is step-converged.

## Run

    make            # builds study and test_cmg
    ./study         # full study, see sample_output.txt
    make test

## References

- B. Wie, *Space Vehicle Dynamics and Control*, 2nd ed., AIAA, ch. 7.
- B. Wie, "Singularity Escape/Avoidance Steering Logic for Control Moment Gyro
  Systems," JGCD 28(5), 2005.
- N. Bedrossian, J. Paradiso, E. Bergmann, D. Rowell, "Steering Law Design for
  Redundant Single-Gimbal Control Moment Gyroscopes," JGCD 13(6), 1990.
