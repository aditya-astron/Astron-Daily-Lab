# 133 - Lunar-night survival: RHU count vs heater battery with a thermal switch

**Domain:** Thermal analysis  **Language:** Python (numpy, scipy)

## Problem

A small lander has to keep its warm electronics box (WEB), battery included,
above -10 C (263 K) through a 354 h lunar night, with only a 5 W keep-alive
load running. It can carry 1 W radioisotope heater units (RHUs, about 40 g
each) or a bigger battery for an electric heater. The catch: RHUs cannot be
switched off, so at noon their heat has to leave through the same radiator
that rejects the 60 W operating load without the WEB passing 40 C. A paraffin
thermal switch between the WEB and the radiator is what keeps the radiator
from draining the box at night. Questions:

- Where does the night heat go, and how many RHUs close the deficit?
- How much radiator does each RHU cost at noon, and what is the
  minimum-mass mix of RHUs, battery and radiator?
- What do MLI quality, mounts, switch leakage and a stuck-closed switch do?

## Model

Two nodes, WEB (C1 = 18 kJ/K) and radiator (C2 = 2.7 kJ/K):

    C1 dT1/dt = Q_int + n q_rhu + P_heat - G_sw (T1 - T2) - L_env(T1)
    C2 dT2/dt = G_sw (T1 - T2) - eps_r sigma A_r (T2^4 - Ts^4)
    L_env(T1) = eps_mli sigma A_box (T1^4 - Te^4) + G_leg (T1 - Te)

Switch: 6 W/K closed, 0.02 W/K open, opens below 278 K and closes above
288 K. Noon: 60 W, radiator sink 220 K, deck 320 K, T1 <= 313 K. Night:
radiator sink 85 K (half view to 100 K regolith, half to sky), deck 100 K.
Battery 120 Wh/kg usable, radiator 6 kg/m^2.

- Radiator steady temperature for a given T1 is the single root of a monotone
  quartic (brentq). The noon RHU allowance is then
  `loss(T_max, G_on) - Q_day`, and the minimum radiator for n RHUs is the
  area that makes it exactly n W.
- The night run starts at sunset from the noon equilibrium, integrates with
  DOP853 and locates the switch-opening and T_min crossings as events. After
  T_min an ideal heater holds T1 there and only the radiator stays dynamic.
  Heater, radiated and leaked energies are integrated as extra states so the
  ledger can be closed.
- Closed form for one radiating node, C dT/dt = Q - a T^4, with
  Te = (Q/a)^(1/4):

        t(T) = C / (4 a Te^3) [ln|(Te + T)/(Te - T)| + 2 atan(T/Te)]
        Q = 0:  t = C/(3a) (1/T^3 - 1/T0^3)

- Quasi-steady coast estimate (massless radiator):
  `t = integral C1 dT / (loss(T) - q_in)` from 278 to 263 K.
- A bang-bang thermostat with a 30 W heater, stepped by fixed-step RK4 at 2 s,
  checks the ideal-hold energy.

## Verification (test_survive.py, 14 tests)

- The one-node closed form matches DOP853 event times to 1e-9 for Q = 0 and
  5 W, and the Q -> 0 limit reduces to the 1/T^3 form.
- The MLI term at 263 K is 9.9608 W by hand, and the legs add 0.05 x 163 W.
- The radiator balance residual is below 1e-9 W, and an infinite switch
  conductance puts the radiator at T1.
- At `min_area_for(n)` the noon equilibrium is 313 K to 1e-7 K.
- The two-node steady state matches a 5e7 s LSODA integration to 1e-6 K.
- The night energy ledger, C1 dT1 + C2 dT2 = in - radiated - leaked, closes to
  1e-8 relative.
- Hold-phase energy matches P_hold x (t_night - t_hold) to 0.2 %. The
  difference is the radiator's stored heat.
- `rhu_needed` is the exact threshold: n RHUs never trigger the heater, and
  n - 1 RHUs settle below 263 K.
- The thermostat overshoot shrinks with band and is under 1 % at 0.5 K.

## Results (study.py, sample_output.txt)

- **Night budget at 263 K.** MLI takes 9.96 W, mounts and harness 8.15 W, and
  the open switch 2.73 W (radiator at 126 K), for 20.84 W total. After the 5 W
  keep-alive that leaves a 15.84 W deficit, so 16 RHUs carry the night with no
  heater. Mounts lose almost as much as the blanket.
- **Each RHU costs 42 cm^2 of radiator (25 g) at noon** and saves 348 Wh, or
  2.9 kg of battery. The battery-only design needs 5460 Wh and 46.8 kg. With
  16 RHUs on a 0.282 m^2 radiator the survival hardware is 2.33 kg, 20x
  lighter. The 17th RHU only adds mass.
- **Sunset coast is worth little.** The WEB spends 2.2 h cooling from 313 K
  with the switch still closed. With no RHUs it reaches 263 K 6.9 h after
  sunset, which credits only 113 Wh against a 5573 Wh full-night hold. With 15
  RHUs the coast stretches to 40 h because the remaining deficit is under 1 W.
- **The quasi-steady coast estimate runs 7-9 % short** (4.31 vs 4.66 h with
  no RHUs, 35.6 vs 38.1 h with 15). The radiator's own 2.7 kJ/K keeps feeding
  the WEB after the switch opens, so it cannot be treated as massless.
- **Thermostat deadband costs energy.** A 4 K band uses 6.3 % more than the
  ideal hold, 1 K uses 1.5 % and 0.25 K uses 0.4 %. The cost scales roughly
  with the band, because the mean temperature sits about half a band above
  T_min.
- **Sensitivities for the heater-free design.**
  - MLI emittance from 0.010 to 0.050 moves the requirement from 10 to 26 RHUs
    (1.9 to 3.1 kg).
  - Mount conductance from 0.02 to 0.10 W/K moves it from 11 to 25 RHUs.
  - Switch leakage of 0.30 W/K instead of 0.02 W/K needs 36 RHUs.
- **A switch stuck closed is the mission-ending failure.** The night loss
  rises to 73.4 W (3.5x), and even with 16 RHUs the heater would need
  18.6 kWh.

## Run

    pip install numpy scipy pytest
    python3 study.py            # about 15 s
    python3 -m pytest -q test_survive.py

## Limits

- The night sink temperature is held constant. In reality the regolith cools
  from about 120 K to about 95 K over the night, so the early hours are
  slightly kinder than modeled.
- The switch is ideal on/off with hysteresis.
- RHU output decay over the mission (about 0.8 %/yr for Pu-238) is ignored.
- The battery is treated as usable energy at survival temperature, with no
  derating for self-discharge or cold capacity loss.
