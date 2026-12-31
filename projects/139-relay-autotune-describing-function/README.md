# 139 - Relay autotuning: exact limit cycle vs describing function

**Domain:** PID and control systems (spacecraft thermal control)

## Problem

A hydrazine feed line is kept warm by a 10 W heater tape switched by an on/off
thermostat around a 5 W bias. That thermostat is a relay of amplitude
`d = 5 W`, so the loop already runs the Astrom-Hagglund relay test: it settles
into a limit cycle, and the textbook autotuner reads the ultimate gain and
frequency off the cycle with the first harmonic only. The line is modelled as

    G(s) = K exp(-L s) / ((T1 s + 1)(T2 s + 1)),  K = 2.4 K/W, T1 = 900 s, T2 = 150 s, L = 60 s

How wrong is that describing-function (DF) reading, what does thermostat
hysteresis do to it, and does the error matter once a PID is tuned from it?

## Approach

`relay.py`:

- **Exact cycle.** Between switches the plant input is constant, so the
  rational part propagates exactly with `Phi = exp(A t)` and
  `Gam = int exp(A s) B ds` (one augmented `expm`). With `u = +d` on `[0, h)`
  and `-d` on `[h, 2h)`, a symmetric cycle needs `x(h) = -x(0)`:

      x0 = -(I + Phi(h))^-1 Gam(h) d

  The relay command leads `u` by `L`, so `y` has to reach `+eps` for the
  first time exactly at `t = h - L`. That is one scalar root in `h`. Only
  `h > L` is searched: shorter roots are the unstable fast cycles a relay
  with delay also admits.
- **Checks on the cycle.** An event-driven simulation from rest (exact
  propagation, switch instants by root finding, a queue for the delayed input
  changes), Tsypkin's condition `(4d/pi) sum_{k odd} Im G(jkw)/k = -eps`, and
  the FOPDT closed form derived in the code,
  `a = Kd - (Kd - eps) e^{-L/T}`, `h = L + T ln((Kd + a)/(Kd - eps))`.
- **DF reading.** `Ku_df = 4d/(pi a)`, `wu_df = pi/h`. With hysteresis the DF
  point is `G = -(pi/4d)(sqrt(a^2 - eps^2) + j eps)`, at phase
  `-180 + asin(eps/a)`.
- **Tuning from one Nyquist point.** Ziegler-Nichols PID, Tyreus-Luyben PI,
  and a phase-margin rule: since `G(j wu) = -1/Ku`, the loop lands at
  `-exp(j pm)` exactly when `C(j wu) = Ku exp(j pm)`. With `Ti = 4 Td` this is
  closed form for an ideal PID (`Kp = Ku cos pm`) and a 1-D root for a PID
  with derivative filter `N`, so the design is exact for the controller that
  actually runs. Margins (worst over all gain crossings) and `Ms` are taken on
  the true plant, and the time response comes from an exact ZOH simulation
  with the delay as a sample buffer and derivative on measurement.

## Results

**Feed-line heater.** True ultimate point `wu = 1.0868e-2 rad/s`
(`Tu = 578.1 s`), `Ku = 7.835 W/K`. By hand: `0.6521 + atan(9.7815) +
atan(1.6302) = 0.6521 + 1.4689 + 1.0206 = pi`, and
`|G| = 2.4 / (9.8326 * 1.9125) = 0.1276`.

| | ideal relay | thermostat, eps = 0.1 K |
|---|---|---|
| period / amplitude | 598.29 s / 0.8679 K | 653.74 s / 1.0130 K |
| simulation from rest, h / a | 4e-16 / 1e-7 | 3e-15 / 7e-9 |
| Tsypkin frequency | 3e-16 | 9e-16 |
| Ku read by DF | 7.336 (**-6.4 %**) | 6.285 (**-19.8 %**) |
| wu read by DF | -3.4 % | -11.6 % |

- The 0.1 K thermostat band is a tenth of the cycle amplitude, yet the cycle
  moves to where the true phase is -171.7 deg, 8.3 deg above the ultimate
  point. Read as the ultimate
  point, that point understates `Ku` by 20 %. Read as what it is (phase
  `-180 + asin(eps/a)`), the DF magnitude is 1.3 % high and the true phase
  sits 2.6 deg higher than the DF phase. Across a hysteresis sweep from 0 to
  0.44 of the amplitude, the magnitude error grows from 0.7 to 4.0 %, and the
  phase stays 2.3 to 4.3 deg optimistic.
- **DF error depends on how much of the square wave gets through.** For an
  FOPDT plant the `Ku` error runs from `8/pi^2 - 1 = -18.9 %` (lag dominant,
  where `y` is a triangle) to `4/pi - 1 = +27 %` (delay dominant, where `y` is
  a square wave). It passes through zero at `L/T = 2.434`. The frequency
  stays within 5 %. A second lag filters the harmonics, so for
  `T2 = T1/5` and `T2 = T1` the `Ku` error stays between -1 and -12 % up to
  `L/T1 = 2`.

**Tuning the heater loop** (1 K set-point step, 1 W load step at 15 Tu,
N = 10):

| rule | from | PM deg | GM dB | Ms | overshoot | IAE load (K s) |
|---|---|---|---|---|---|---|
| ZN PID | true point | 27.9 | 9.1 | 2.25 | 66 % | 82.6 |
| ZN PID | DF | 30.1 | 9.6 | 2.10 | 62 % | 87.9 |
| Tyreus-Luyben PI | true point | 38.4 | 9.1 | 2.12 | 30 % | 518.5 |
| PM 45, ideal-PID formula | true point | 38.2 | 5.5 | 2.46 | 26 % | 80.5 |
| PM 45, exact with N = 10 | true point | **45.00** | 6.0 | 2.26 | 20 % | 111.2 |
| PM 45, exact with N = 10 | DF | 47.7 | 6.3 | 2.16 | 20 % | 123.1 |

- On a lag-dominant plant the DF error goes in the safe direction: it reads
  `Ku` low, so every rule ends up slightly more robust (PM +2 to +3 deg,
  `Ms` -0.1 to -0.15) and 6 to 11 % slower on load rejection. The DF error is smaller
  than the spread between rules.
- The usual ideal-PID formula, run with a real N = 10 derivative filter,
  loses 6.8 deg of its 45 deg target. Solving the design for the filtered
  controller recovers exactly 45.000000 deg.
- **The PM-at-ultimate design runs out before the DF error matters.** For
  `T2 = T1/5`, a design from the true point has `Ms` 1.49 at `L/T1 = 0.01`
  but 7.2 at 0.5, even though the PM is 45 deg by construction. Robustness is
  lost at higher frequency, where the delay wraps the phase. For FOPDT plants
  the true-point design is already at GM 0.6 dB (`Ms` 14.6) at `L/T = 0.1`,
  because a filtered derivative on a first-order lag keeps the loop gain up
  well past crossover.

## Run

    pip install numpy scipy pytest
    python3 study.py          # full study, about 3 s (sample_output.txt)
    python3 -m pytest -q      # 35 tests

The tests cover: the FOPDT closed form (12 cases, h to 1e-11); the periodic
solution against the simulation from rest (h to 1e-10); Tsypkin (1e-10); the
cycle's half-wave symmetry and switching at `+/-eps`; the DF limits `8/pi^2`
and `4/pi`; the PM rule exact on the true plant for the ideal PID and for
N = 10 / 20 at 30 to 55 deg; the filter's 55.67 deg phase-lead ceiling; and
the closed loop settling with the control effort cancelling the load.

## Sample output (excerpt)

    eps = 0.00 K: period 598.2882 s, amplitude 0.86786 K
       event-driven sim from rest: dh = 3.8e-16 (rel), da = 1.0e-07 (rel)
       Tsypkin series frequency:   dw = 3.3e-16 (rel)
       DF reading: Ku = 7.3355 (-6.38 %), wu = 1.050194e-02 (-3.37 %)
    FOPDT Ku reading is exact at L/T = 2.4342 and crosses from low to high there
       PM 45, N=10 exact  true point |   4.650   514.2  128.6 |  45.00   5.96  2.26 |  19.8    111.2
       PM 45, N=10 exact   DF, eps=0 |   4.353   532.2  133.0 |  47.67   6.28  2.16 |  19.5    123.1
