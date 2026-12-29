# 134 - Radau IIA stiff integrator: Robertson kinetics and a spacecraft thermal network

**Domain:** Numerical methods  **Language:** Python (numpy, scipy)

## Problem

Spacecraft thermal networks and reaction kinetics are stiff: a 0.2 g
thermistor bead or a film heater settles in a tenth of a second while the
panel it sits on takes hours. An explicit integrator is held to the fastest
time constant for the whole run, however smooth the solution is. The task is
to write an L-stable implicit integrator from scratch, prove it has the order
and stability it should, check it against published reference solutions, and
measure what it buys on a realistic one-day orbital thermal case.

## Method

Three-stage Radau IIA (order 5, stage order 3), `radau.py`:

- Stage increments `z_i = h sum_j a_ij f(t + c_j h, y + z_j)` solved by
  simplified Newton with `M = I - h (A x J)` frozen over the step and
  Hairer's convergence test `rate/(1 - rate) ||dZ|| < kappa`,
  `kappa = max(10 eps/rtol, min(0.03, sqrt(rtol)))`.
- Stiffly accurate (`b` = last row of `A`), so `y1 = y0 + z3`. Stability
  function is the (2,3) Pade approximant
  `R(z) = (1 + 2z/5 + z^2/20) / (1 - 3z/5 + 3z^2/20 - z^3/60)`, with `R(inf) = 0`.
- Error estimate from an embedded order-3 solution using one explicit stage
  at `gamma0 = 1/mu` (`mu` = real eigenvalue of `A^-1`), filtered through
  `(mu/h I - J)^-1` so it stays bounded as `h lambda -> -inf`; a second
  filtering pass after a rejection (Hairer & Wanner IV.8).
- Step factor `0.9 (2k+1)/(2k+n_newton) err^-1/4`, clipped to [0.2, 10];
  the old LU is reused when the step would change by under 20 % and the
  Jacobian is refreshed only when Newton contracted slowly.

The full `3n x 3n` system is factored directly, which is fine for the small
networks here; production codes split `A^-1` into one real and one complex
`n x n` factorisation.

Problems (`problems.py`, analytic Jacobians):

- **Robertson** kinetics, rates 0.04 / 1e4 / 3e7, to t = 1e11, against the
  IVPtestset reference (Mazzia & Magherini). `y1 + y2 + y3 = 1` is a linear
  invariant every Runge-Kutta method keeps.
- **Prothero-Robinson** `y' = lam (y - sin t) + cos t` for order in the
  stiff limit.
- **Five-node LEO thermal network**: radiator (4500 J/K, 0.9 m^2, e 0.84,
  a 0.18), electronics box (2200 J/K, 35 W), thermistor bead (0.08 J/K on a
  0.9 W/K bond), Kapton film heater (0.6 J/K on 6 W/K) on a 3500 J/K battery
  with a saturated proportional controller (15 W max, 12 W/K at 5 C),
  5400 s orbit with a 2100 s eclipse and ~10 s smooth edges.

## Verification (test_radau.py, 8 tests)

| Check | Result |
|---|---|
| Simplifying conditions C(3), B(5) | residual 3e-17, 6e-17 |
| `R(z)` vs (2,3) Pade | 5e-15; `(e^z - R)/z^6 -> -1/7200` (x7200: -1.266, -1.125, -1.060 at z = 0.2, 0.1, 0.05) |
| A- and L-stability | max `\|R(iy)\|` = 1.000000000000, `\|R(-1e8)\|` = 3e-8, poles = eig(A^-1) in the right half plane |
| One step on a linear system with `h lam = -7000` | equals `R(hJ) y0` to 1e-13 |
| Fixed-step order, lam = -1 | 4.99, 5.00, 5.00, 5.00 |
| Fixed-step order, lam = -1e6 | 2.95-2.99; error `* \|lam\| / h^3` = 0.0104 for lam = -1e5, -1e6, -1e7 |
| Robertson at 1e11, rtol 1e-8 | 5.3e-10 relative on all components, invariant held to 4e-16 |
| Robertson at t = 40 | matches 0.7158270687 / 9.185534764e-6 / 0.2841637457 |
| Thermal Jacobian | central differences to 5e-8 |
| Thermal orbit vs scipy Radau at rtol 1e-12 | < 1e-5 K at rtol 1e-8 |
| DOPRI5 real-axis stability limit | 3.3066 (root of \|R(x)\| = 1, 6th-degree polynomial) |

## Results (study.py, sample_output.txt)

**Stiff order.** With `h lam` large the classical order 5 is gone: the error
falls as `K h^3 / |lam|`, i.e. the stage-order local error `h^(q+1)` damped by
`1/(h lam)`. At lam = -1e3 the observed order slides from 3.0 to 3.5 as `h
lam` comes down toward the non-stiff regime. For a stiff problem with a
time-varying forcing, tolerances therefore buy accuracy at roughly third
order, not fifth.

**Robertson to 1e11.** Error tracks tolerance (2.1e-4, 4.1e-8, 5.3e-10,
1.1e-12 relative on y1 for rtol 1e-4 ... 1e-10, atol = 1e-6 rtol) with 1-2
rejected steps in 164-4993. Step counts are within 11 % of scipy's Radau;
function evaluations run 1.25-2x higher because each Newton solve starts from
zero rather than extrapolating the last collocation polynomial. Just reaching
t = 40 costs RK45 34 542 steps against 103.

**Thermal network.** Eigenvalues -11.25, -10.0, -1.7e-3, -5.7e-4, -1.2e-4 1/s
(stiffness ratio 9.2e4). Over one day:

| rtol | Radau IIA err | steps (rej) | time | RK45 err | RK45 steps | time |
|---|---|---|---|---|---|---|
| 1e-4 | 2.9e-2 K | 356 (101) | 0.06 s | 6.3e-2 K | 342 364 | 13.8 s |
| 1e-6 | 6.4e-5 K | 864 (191) | 0.15 s | 6.8e-4 K | 342 515 | 13.8 s |
| 1e-8 | 3.4e-7 K | 2127 (242) | 0.37 s | 6.0e-6 K | 342 537 | 13.7 s |

RK45 takes the same 342k steps at every tolerance: the step is pinned at
`h |lam_max|` = 2.84 on average, just inside the 3.31 DOPRI5 stability limit,
so tightening the tolerance changes accuracy but not cost. Radau's rejections
cluster on the 10 s eclipse edges, where a 375 s step has to come down to a
few seconds; a `max_step` or event at the edge would remove most of them.

The engineering alternative is to make the fast nodes arithmetic
(zero-capacitance) nodes, as SINDA-style codes do. Here that is exact in
structure: the bead carries no load and the heater film passes its power into
the battery. The reduced 3-node model runs RK45 in 1035 steps, within 0.15 /
0.23 / 0.94 mK of the full model on radiator / box / battery, and the bead
never sits more than 0.71 mK from the box. So the bead and film are
irrelevant to the thermal answer; they matter only if their own transient is
the question (a heater-film overshoot, a thermistor lag in a control loop),
and that is where an L-stable integrator is the right tool.

Final orbit: radiator 234.4-254.5 K, box 263.3-273.0 K, battery
277.4-278.1 K with the heater drawing 8.1-13.9 W (11.1 W mean).

## Run

```
pip install numpy scipy pytest
python3 study.py          # about 45 s, mostly the RK45 runs
python3 -m pytest -q test_radau.py
```

## Limits

Dense 3n x 3n factorisation (no complex splitting, no sparsity); no dense
output, so `t_eval` points are hit by shortening steps; no mass matrix, so
arithmetic nodes cannot be integrated as an index-1 DAE directly. The thermal
model is lumped and the eclipse is a fixed fraction of the orbit.
