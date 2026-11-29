# 069 - Launch Vehicle TVC Pitch Autopilot: Drift-Minimum vs. Load Relief

**Domain:** PID and control systems

## Problem

A 250 t launcher passes max-q (35 kPa, 450 m/s) with its centre of pressure
8 m ahead of the CG, so it diverges in pitch with a 1.7 s doubling time if
left alone. The gimballed engine (20 m aft of the CG, 30 rad/s servo, 40 ms
transport delay) has to hold it through a 20 m/s wind shear with a 9 m/s
gust on top. The PD loop is fixed at wn = 1.6 rad/s, zeta = 0.7. The open
question is how to split that stiffness between attitude feedback and
angle-of-attack feedback: hold attitude, fly drift-minimum, or trade drift
for lower q.alpha (structural load).

Python (numpy >= 2, scipy).

## Approach

**Plant** (rigid body, frozen coefficients, small angles):

```
alpha  = theta - zdot/V + vw/V
zddot  = a_x theta + L_a alpha + a_c delta
thddot = mu_a alpha - mu_c delta               mu_a = N_a l_a / I,  mu_c = T l_c / I
delta  = wa^2/(s^2 + 2 za wa s + wa^2) e^(-sT) delta_c
delta_c = Kp theta + Kd thetadot + Ka alpha
```

**Short-term design.** With alpha ~ theta the loop is
`s^2 + mu_c Kd s + mu_c (Kp + Ka) - mu_a`, so
`S = Kp + Ka = (wn^2 + mu_a)/mu_c` and `Kd = 2 zeta wn / mu_c`. Only S matters
for the fast dynamics. The split between Kp and Ka sets the drift.

**Drift-minimum.** Under a steady wind the moment balance forces
`delta = (mu_a/mu_c) alpha = c alpha`. The lateral acceleration then vanishes for
every alpha only if

```
Ka = c + r Kp,     r = (L_a + a_c c) / a_x
```

which puts the drift pole exactly at the origin. A singular-perturbation
estimate of the drift pole for any split is

```
lambda_d = -[a_x (c - Ka) + (L_a + a_c c) Kp] / (V (Kp + Ka - c))
```

It is negative for attitude hold (the vehicle ends up translating with the
wind), zero at drift-minimum, and `a_x/V` at load-minimum (Kp = 0, the vehicle
weathercocks and diverges from the trajectory).

**Margins** are computed on the short-term loop, because the drift pole sits
on the axis by design. Three independent methods are used: the Routh-Hurwitz
closed form for the quartic (servo, no delay), eigenvalue bisection on the
loop-gain scale (delay as an [8/8] Pade), and -180 deg crossings of L(jw) with
the exact `e^(-jwT)`.

**Simulation.** RK4 at 1 ms with gimbal angle and rate limits. The delay is a
sample-and-hold ring buffer. Without delay the controller is evaluated inside
each RK4 stage, so it can be checked against the matrix exponential.

## Run

```
pip install numpy scipy pytest
python study.py      # ~1 min
pytest -q
```

## Results (sample_output.txt)

- Plant: mu_a = 0.171 1/s^2, mu_c = 1.80 1/s^2, trim gimbal 0.095 deg per
  deg of alpha. S = 1.517, Kd = 1.244 s. Drift-minimum: Kp = 1.041,
  Ka = 0.476.
- Margins at drift-minimum: Routh, eigenvalue and Bode agree to 1e-9 on
  k in [0.0627, 17.69] without delay. The lower edge is exactly
  `mu_a/(mu_c S)`. With 40 ms delay: -24.0 / +17.7 dB, PM 51.3 deg at
  2.44 rad/s, delay margin 368 ms. Adding that delay puts a pole on the axis
  at the crossover frequency (real part 3e-15).
- Drift pole: exactly 0 (to 1e-15) at drift-minimum, with or without the
  delay. The quasi-static formula is within 0.2-4.4 % of the exact eigenvalue
  across the family, closest near attitude hold where the drift pole is
  slowest relative to the attitude pair.
- RK4 agrees with expm to 4e-14 on a 10 m/s step wind. Drift-minimum gives
  zero steady lateral acceleration and `delta/alpha = c`.
- Wind shear + gust (peak 29 m/s, free-stream q.alpha 129 kPa deg):

  | Kp/S | split | peak q.alpha kPa deg | peak delta deg | z(25 s) m |
  |---|---|---|---|---|
  | 1.000 | attitude hold | 126.5 | 0.36 | +74 |
  | 0.686 | drift-minimum | 100.5 | 0.40 | +5 |
  | 0.473 | 50 m drift budget | 80.8 | 0.46 | -50 |
  | 0.000 | load-minimum | 31.1 | 0.87 | -204 |

  Drift-minimum takes 21 % off the peak load and nearly removes the drift.
  Spending a 50 m drift budget on load relief gets 36 %. Going all the way to
  load-minimum keeps alpha small but costs 22 m/s of lateral velocity for
  guidance to recover. The short-term poles barely move across the whole
  family (-1.24 to -1.31 +- 1.29j), so this is purely an outer-loop trade.
- The servo limits (6 deg, 20 deg/s) are never reached. Gimbal authority is
  not what limits this vehicle at max-q.

## Limits

Frozen coefficients at one flight condition (no gravity-turn or time-varying
terms), rigid body (no bending or slosh, which would set the real upper gain
margin and need filters), perfect alpha measurement (in practice it is
estimated or replaced by a lateral accelerometer), and pitch plane only.
