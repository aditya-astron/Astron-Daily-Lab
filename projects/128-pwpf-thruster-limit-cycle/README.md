# 128 - PWPF thruster modulation and attitude limit cycles

Reaction control thrusters are either on or off, but an attitude controller
asks for a continuous torque. A pulse-width pulse-frequency (PWPF) modulator
turns that command into pulses whose duty cycle follows it. This project
works out the modulator's static characteristics and the attitude limit
cycle it produces in closed form. It checks both against an exact hybrid
simulation, then compares PWPF with a plain Schmitt trigger that has the same
dead zone. The comparison covers hold fuel, how fuel rate depends on the
disturbance torque, and a 20 deg slew.

Vehicle axis: I = 500 kg m^2, one 1 N thruster each way on a 1 m arm,
Isp 220 s. PD gains kp = 20 N m/rad and kd = 140 N m s/rad (wn 0.2 rad/s,
zeta 0.7). Modulator: Km 4.5, tau 0.15 s, Uon 0.45, Uoff 0.15 (h = 0.3).

## Model

The command is normalized by the thruster torque:
`e = -(kp (theta - ref) + kd omega) / (F L)`. The PWPF filter is

    tau f' = Km (e - u) - f,      u in {-1, 0, +1}

The output switches on at `f >= Uon` and off at `f <= Uoff`. The Schmitt
comparator applies the same thresholds to `Km e`, with no filter and no
feedback.

For a constant input `E`, the filter moves exponentially toward `Km E` while
off and toward `Km (E - 1)` while on, so

    T_on  = tau ln[(Uon - Km(E-1)) / (Uoff - Km(E-1))]
    T_off = tau ln[(Km E - Uoff) / (Km E - Uon)]

The dead zone is `E_d = Uon/Km`, saturation is `E_s = 1 + Uoff/Km`, and the
minimum pulse is `T_on(E_d)`, which is about `tau h / Km`.

**Exact closed-loop simulation.** Between switchings, the state
`[theta, omega, f]` obeys a linear ODE with constant input. The simulator
propagates it with a matrix exponential of the augmented system and finds
each switching instant with Brent's method on the exact solution. The result
has no integration error, which is what makes 1e-6 checks of the
limit-cycle theory meaningful.

**Two-sided limit cycle.** With no disturbance, each pulse reverses the
drift rate from -a to +a, so `a = dw/2` and `dw = F L W / I`. The pulse
under constant thrust traces a parabola that leaves at the angle it entered.
That gives

    period = 2 (W + 2 theta_f / a),     fuel rate = 2 mdot W / period

- Schmitt firing angle: `theta_f = (F L E_d - kd a)/kp`. The pulse ends when
  `e` has dropped by `h/Km`, so the width W solves
  `(kp alpha/2) W^2 + (kd alpha - kp a) W = F L h / Km`.
- PWPF: the filter lags `Km e` by about tau, which adds `a tau` to theta_f.
  The width follows the on-phase filter driven by the ramp
  `de/dt = -(kd alpha - kp a)/(F L)`. That ramp makes the closed-loop pulse
  0.15 % shorter than the open-loop minimum pulse.
- In both cases the symmetric rate solves `alpha W(a) = 2a`.

**One-sided cycle.** A constant disturbance Td turns the drift back inside
the band once `Td > I dw^2 / (16 theta_f)`. From then on, every pulse is on
the same side, the mean thruster torque must equal Td, and the fuel rate is
`Td / (L g0 Isp)` whatever the controller does.

## Results (`sample_output.txt`)

- Static: dead zone 0.1, saturation 1.033, minimum pulse 10.35 ms (the
  approximation gives 10.00). Duty follows `1.009 E - 0.072` to within 0.023
  across the whole range. Pulse frequency peaks at 25 Hz at E = 0.57, which
  matters for valve life. The event simulator matches the closed forms to
  1e-16 s.
- Hold with no disturbance: the PWPF cycle matches theory to 8e-7
  (width 10.3336 ms, theta_f 4.9292 mrad, period 1908.05 s, 0.434 g/day).
  The Schmitt cycle matches to 1e-9 (238.1 ms pulses, 56.48 s period,
  338 g/day). The Schmitt trigger uses **778x** the fuel even though its
  band is narrower (3.33 vs 4.93 mrad). Its hysteresis is in `e`, so each
  pulse has to burn off `h/Km` of command through the kd term, 23x the
  impulse of a PWPF pulse.
- Disturbance sweep: PWPF goes one-sided above 2.7e-6 N m and then sits on
  the momentum bound (ratio 1.00). Below that it is two-sided, at 3.5-6.9x the
  bound. The Schmitt trigger stays two-sided up to 2.1e-3 N m and burns
  57x the bound at 1e-4 N m. Above 3e-3 N m both sit on the bound, because the
  disturbance alone sets the fuel.
- 20 deg slew: fuel over the first 60 s is about the same (12.06 vs 11.94 g),
  because both are mostly full-on. PWPF overshoots more (1.09 vs 0.24 deg) and
  settles to 0.5 deg in 38 s vs 26 s, because its filter delays braking.
  During the 540 s hold that follows, PWPF uses 0.014 g and the Schmitt
  trigger 1.77 g.

## Design notes

- The PWPF advantage is all in the limit cycle. If the mission is mostly
  slews, a well-tuned Schmitt trigger costs about the same fuel and settles
  faster.
- In a one-sided cycle, fuel is fixed by the disturbance. Narrowing the
  deadband or shortening the pulse then changes pointing and valve cycles,
  not fuel. In a two-sided cycle, fuel scales with W^2 / theta_f, so the
  minimum impulse bit is the lever that matters.

## Run

    pip install numpy scipy pytest
    python3 study.py
    python3 -m pytest -q

## Files

- `pwpf.py`: modulator closed forms, exact event-driven open and closed loop,
  limit-cycle theory
- `study.py`: design study that prints the tables above
- `test_pwpf.py`: hand values, DOP853 hybrid reference, cycle theory,
  momentum bookkeeping
- `sample_output.txt`: output of `study.py`
