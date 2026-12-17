# 112 - Constrained MPC for a V-bar docking approach

## Problem

A 500 kg chaser with 2 N per axis (4 mm/s^2) has to fly the last 250 m to a
port on the +V-bar face of a target in a 400 km circular orbit. It starts
20 m above and 15 m out of plane, drifting. The approach is only acceptable
if it

- stays inside a 10 deg square approach pyramid (apex 2 m behind the port),
- keeps its closing speed under the gate `0.02 + 0.002 y` m/s, so contact
  happens at no more than 20 mm/s,
- never asks for more than the thrusters can give.

An LQR tuned for this plant has no way to express any of that. How much
does a constrained MPC with the same weights change the outcome, how long
does its horizon need to be, and what margin does it need once the plant is
nonlinear and the navigation and thrusters are imperfect?

## Approach

**Model.** Clohessy-Wiltshire in the Hill frame (x radial, y V-bar, z
normal), discretised exactly with zero-order hold through the Van Loan
block exponential `expm([[A, B], [0, 0]] dt)`, dt = 10 s. Any point on V-bar
at rest is an equilibrium, so the controller regulates `e = x - r` with the
aim point `r` 1 m behind the port face: the chaser reaches contact (y = 0)
still closing instead of creeping in asymptotically.

**MPC.** Sparse QP over N steps, `z = [x_1..x_N, v_0..v_{N-1}, s]` with
`u = u_max v`:

    min  sum x_k'Q x_k + x_N'Pf x_N + u_k'R u_k + w1 1's + w2 s's
    s.t. x_{k+1} = Ad x_k + Bd u_k,   -1 <= v_k <= 1
         |x|, |z| <= (y + 2) tan 10deg  - s      (cone, 4 rows)
         -yd      <= 0.02 + 0.002 y     - s      (gate)
         s >= 0

`Pf` is the DARE solution, so with nothing active the first move is the
infinite-horizon LQR control for any N. The state rows are soft with an L1
weight above the largest multiplier, which makes the penalty exact:
feasible problems come back with zero slack, infeasible ones (disturbed
plant) degrade gracefully instead of failing.

**Solver.** OSQP-style ADMM written from scratch: modified Ruiz
equilibration, over-relaxation 1.6, per-row step size (x1000 on the
dynamics equalities), adaptive rho, warm start from the previous step. The
condensed form (inputs only) was tried first and stalled: rows that span
the whole horizon make it badly conditioned for ADMM, while the sparse form
keeps every row local in time. ADMM stops at 1e-4 and hands its duals to a
primal-dual active-set polish that solves the equality QP on the working
set, drops wrong-sign multipliers, adds violated rows, and repeats until a
pass changes nothing. That point satisfies every KKT condition to rounding,
so each control is a certified optimum rather than an approximate one.

**Truth model.** Full two-body relative motion in the rotating frame of
the circular target, RK4, with navigation noise, a 3 % thrust scale error
and a random 1 deg thruster misalignment.

## Verification (`test_mpc.py`)

- ZOH model: `Ad` equals the closed-form CW STM to 1e-12, `Bd` equals
  adaptive quadrature of `Phi(s) B` to 1e-11, dt from 1 s to 2000 s.
- CW is the linearisation of the nonlinear model: 600 s propagation error
  scales by 95-105x for a 10x larger state, and the target is an exact
  equilibrium.
- Solver: 12 random QPs with equalities, one-sided and two-sided rows match
  scipy trust-constr to 2e-5, the polished cost is never worse, and
  stationarity / feasibility / complementarity are below 1e-9. A perturbed
  answer is caught by the residuals.
- Unconstrained MPC: first move equals `-K_lqr x` to 1e-12 (closed form)
  and the ADMM+polish plan equals the LQR closed loop at every step to
  1e-9 u_max.
- Exact penalty: a state near the gate and drifting at the cone wall gives
  active state rows, zero slack, multipliers below w1, and the same plan as
  the hard-constrained condensed QP solved by trust-constr (1e-5 u_max).
- Closed loop: contact at 15-20 mm/s, under 2 cm lateral miss, cone and
  gate never violated, every input within the thruster limit; the same-
  weight LQR breaks the gate by more than 0.5 m/s.

## Results (`study.py`, full output in `sample_output.txt`)

| Linear plant              | time  | dv     | contact speed | lateral miss | gate excess |
|---------------------------|-------|--------|---------------|--------------|-------------|
| LQR, same Q R, saturated  | 297 s | 2.32 m/s | 1065 mm/s   | 58 mm        | 1131 mm/s   |
| MPC N = 40 (400 s)        | 1639 s| 2.04 m/s | 20.0 mm/s   | 8 mm         | 0           |

- The LQR does not leave the cone on this start but hits the port at
  1.06 m/s, 53x the limit, and still burns 14 % more propellant. The MPC rides the gate down and contacts at
  exactly 20 mm/s with 8 mm lateral miss.
- Every one of 164 QPs (560 variables, 760 rows) polished to a KKT
  certificate in at most 4 active-set passes, worst residual 9e-12, slack
  4e-12 m. The raw ADMM iterate at 1e-4 violates rows by 1.5 mm and looks
  0.18 % cheaper than the optimum, which is why it is not used as is.
- Horizon barely matters here: 80 s to 400 s all dock at 1639 s within
  2.6 % dv. The gate and the cone are local in time and the DARE terminal
  cost carries the rest, so a 15-step horizon (113 ADMM iterations per
  step on a QP with 3/8 the variables of N = 40) is enough.
- On the nonlinear plant with navigation and thruster errors, the nominal
  constraints are not robust: all 8 runs exceed the gate by 1.2-1.6 mm/s
  and contact at up to 20.8 mm/s. Tightening the cone by 1 deg and the gate
  by 2 mm/s keeps every run inside the real limits (gate margin 0.3-1.0
  mm/s, contact 17.5-18.9 mm/s) at the cost of a wider lateral spread
  (15-46 mm) and no extra propellant (1.98-2.15 m/s).

## Run

    pip install numpy scipy pytest
    python3 -m pytest -q test_mpc.py    # ~3 s
    python3 study.py                    # ~2 min

## Files

- `mpc.py` - CW model, nonlinear relative dynamics, ADMM QP solver with
  active-set polish, docking MPC
- `study.py` - LQR vs MPC, horizon sweep, robustness runs
- `test_mpc.py` - verification
- `sample_output.txt` - output of `study.py`
