# 090 - Strapdown Coning Compensation: Algorithm Design, Drift Error and Update-Rate Sizing

**Domain:** Navigation (strapdown inertial)  **Language:** Python (numpy, mpmath)

## Problem

A strapdown IMU on a launch vehicle sees angular vibration on two axes in
quadrature: coning. The true attitude then drifts about the cone axis at
W(1 - cos a), and an attitude update built from gyro increments has to
reproduce that drift or it reports a bias that is not there. The design
questions for the flight software:

- Which coning correction (2-, 3-, 4-sample, or "1+P" using samples from the
  previous update) and what gyro sample rate keep the algorithm error under
  **1e-4 deg/h** for **1 deg/s** coherent vibration anywhere in **10-500 Hz**?
  (That budget is 1 % of the true coning drift at 500 Hz.)
- Are the coefficients quoted in the literature the right ones?
- What happens if the gyro delivers rate samples instead of integrated angle
  increments?

## Approach and equations

**Coning truth.** Body-to-nav quaternion and body rate:

    q(t) = [cos(a/2), 0, sin(a/2) cos Wt, sin(a/2) sin Wt]
    w(t) = [-W(1 - cos a), -W sin a sin Wt, W sin a cos Wt]

Increments dth_i are integrated in closed form. Transverse rate amplitude is
A = W sin a.

**Algorithm.** Over T = N h (N new increments, P remembered ones):

    phi = sum dth_i + sum_l K_l (dth_{N-l} x dth_N)

For pure coning, the x part of dth_i x dth_j depends only on the lag l = j - i:

    (dth_i x dth_{i+l})_x = sin^2 a * 2 (1 - cos lam) sin(l lam),  lam = W h

and the true correction over T is sin^2 a (W T - sin W T) / 2 to O(a^2). The
K_l are fixed by matching lam^3 ... lam^(2L+1) of the two series
(L = N + P - 1 lags), solved exactly in rational arithmetic. Any published
pair form reduces to these lag sums for this check.

**Exact drift error** (O(a^2), any lam):

    eps = sin^2 a [ sum K_l 2(1 - cos lam) sin(l lam) - (N lam - sin N lam)/2 ] / T

**Rate-sampled gyros.** Trapezoid increments h(w_k + w_k+1)/2 point the
right way but are short by rho = (lam/2)/tan(lam/2). They are the exact
increments of a smaller cone (sin a' = rho sin a) paired with the x increments
of the real one, so

    eps_trap = sin^2 a [ rho^2 (integrating error) - W (1 - rho^2)/2 ]
             ~ -a^2 W lam^2 / 12

The second term is a body-x rate the algorithm was never told about, and no
coning term can remove it.

**Independent check.** A 40-digit mpmath simulation chains
q <- q exp(phi) through whole cone periods and compares with the analytic
q(t); the drift is fitted only at whole periods so the periodic error drops
out exactly.

## Results

Lag weights and drift (a^2 W times the factor shown, T = update interval):

| Algorithm | Lag weights K_1.. | eps |
|---|---|---|
| 2-sample | 2/3 | -(1/60) lam^4 = (W T)^4 / 960 |
| 3-sample | 27/20, 9/20 | -(1/280) lam^6 = (W T)^6 / 204120 |
| 4-sample | 214/105, 92/105, 54/105 | -(1/1260) lam^8 = (W T)^8 / 82 575 360 |
| 1+1 | 1/12 | -(1/60) lam^4 |
| 1+3 | 113/840, -13/420, 1/280 | -(1/1260) lam^8 |

* The series solve reproduces Miller's 2/3 and Ignagni's 3- and 4-sample
  coefficients (27/40 on dth2 x (dth3 - dth1) is a lag-1 sum of 27/20) and
  the classic 1/960, 1/204120 and 1/82575360 drift factors.
* The 3- and 4-sample coefficients usually attributed to Miller (1983) match
  lam^3 but not lam^5: the 3-sample form has a lam^5 error of +3/80 (the
  same order as the 2-sample algorithm) and the 4-sample form stops at lam^7
  (the 3-sample order).
* 1+1 and 2-sample are identical in drift for every lam, not just to leading
  order. With P previous samples, the 1+P algorithm has the same drift as an
  (P+1)-sample one at the same gyro rate, but it updates the quaternion
  P+1 times as often.
* Simulation against theory, a = 1e-4, lam = 0.52 and 0.26: every algorithm
  agrees to 2e-6 relative or better, except the optimal 4-sample at
  2.9e-4. There the a^2 error is 1e-15 rad/s and the a^4 term shows. All
  eight algorithms fed trapezoid increments agree to 5e-9.
* The a^4 residual scales as a^4 to 0.2 % and has |coef| <= 0.019 for
  lam <= 0.52. In the design case that is < 1.4e-9 deg/h, so the a^2 theory
  is the whole story.

Launcher IMU sizing (1 deg/s, 10-500 Hz, 1e-4 deg/h; true coning drift
0.50 deg/h at 10 Hz, 0.010 deg/h at 500 Hz):

| Algorithm | Integrating gyro: min fs | updates/s | Trapezoid rate samples: min fs |
|---|---|---|---|
| no coning term | 12 806 Hz | 12 806 | 18 105 Hz |
| 2-sample / 1+1 | 4 174 Hz | 2 087 / 4 174 | 12 891 Hz |
| 3-sample, Miller | 3 383 Hz | 1 128 | 12 760 Hz |
| 3-sample, optimal | 2 856 Hz | 952 | 12 817 Hz |
| 4-sample, Miller | 3 293 Hz | 823 | 12 813 Hz |
| 4-sample, optimal | 2 348 Hz | 587 | 12 816 Hz |

The 2-sample row checks against the leading-term estimate
h = (60 eps / (A^2 W^3))^(1/4) = 4246 Hz. The exact form gives a slightly
lower rate because the series overestimates at lam = 0.75.

Recommendation: use integrated angle increments at **2.4 kHz** with the
optimal 4-sample correction (587 updates/s, 3 cross products each). That is
1/5.5 of the rate needed without coning compensation. If the sensor only gives
rate samples, every coning algorithm collapses to the same lam^2 floor,
which equals the uncompensated error with exact increments. The rate would
have to be about 12.8 kHz whatever algorithm is used, so integrate in the
sensor or ADC rather than in the flight code. One caveat: Taylor-optimal
is not band-optimal. At a fixed 2 kHz, Miller's 3-sample form beats the
optimal one at 500 Hz (2.0e-4 vs 6.6e-4 deg/h), because at lam = 1.57 its
error terms partly cancel.

## How to run

    pip install numpy mpmath pytest
    python3 study.py           # full study, ~1.5 s
    python3 -m pytest -q       # 25 tests

## Verification

`test_coning.py` checks: the classic coefficients and the 960 / 204120 /
82575360 drift denominators; Miller's forms reducing to the orders above;
1+1 = 2-sample for every lam; the coning rate against 2 q* dq/dt by
numerical differentiation; closed-form increments against quadrature; the
O(a^2) truth correction against the exact quaternion; the trapezoid gain;
simulation against theory for six algorithms with both gyro types; a^4
scaling of the residual; the exact error approaching its leading term; and
the trapezoid floor -a^2 W lam^2 / 12.

## Sample output

See `sample_output.txt`.
