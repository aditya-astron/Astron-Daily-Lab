# 080 - Hybrid Motor Port Regression and O/F Shift

**Domain:** Rocket propulsion  **Language:** Python (numpy, scipy)

## Problem

A single-port hybrid grain (solid fuel, liquid oxidizer through the port)
is to burn for 12 s at a constant 1.2 kg/s of oxidizer inside a 50 mm case
radius, at a mean mixture ratio O/F = 7. The usual first cut sizes it with
the lumped oxidizer-flux regression law. The questions:

- What port radius and grain length does the lumped design give, and how far
  does O/F drift during the burn?
- With the total-flux law, where fuel added upstream speeds regression
  downstream, when does the aft end burn through to the liner, and what does
  that do to the mixture ratio?
- What initial port profile burns out everywhere at the same instant, and how
  long should it be?
- How does O/F respond to throttling?

## Approach and equations

Regression r = a G^n with a = 5.6e-5, n = 0.62 (SI, G in kg/m^2/s),
fuel density 920 kg/m^3. The coefficients are representative of a polymeric
fuel with a liquid oxidizer, not a fit to one test campaign.

**Lumped law**, G = mdot_ox / (pi R^2), constant oxidizer flow:

    R(t)^(2n+1) = R0^(2n+1) + (2n+1) a (mdot_ox/pi)^n t
    mdot_f      = 2 pi rho R L a (mdot_ox / pi R^2)^n   ~ R^(1-2n)
    O/F         ~ R^(2n-1) mdot_ox^(1-n)

Setting R(tb) = Rout gives R0; the web mass then fixes L for the target O/F.
For n = 1/2 fuel flow is constant and O/F scales with sqrt(mdot_ox).

**Total-flux law**, quasi-steady along the port:

    d mdot/dx = 2 pi rho R(x) r(x),   mdot(0) = mdot_ox
    dR/dt     = a (mdot(x) / pi R(x)^2)^n

The x-march is a trapezoid cumulative sum solved by fixed-point iteration on
the whole station array at each RK4 stage (contraction ~ n mdot_f/mdot, so
it converges in a few sweeps). A station reaching Rout stops regressing and
adds no fuel; the step that crosses is clipped and the overshoot mass is
taken out of the fuel counter so the mass balance stays exact. The head end
sees pure oxidizer, so it follows the lumped closed form under either law.

**Uniform-burnout taper.** Start at R(x, tb) = Rout everywhere and integrate
the same equations backward to t = 0. The result is the initial profile
R0(x) that reaches the case at every station at once. Brent's method on L
then sets mean O/F = 7.

## Results

- **Lumped design:** R0 = 30.05 mm, L = 445.6 mm, 2.06 kg fuel,
  G_ox = 423 kg/m^2/s at ignition. O/F climbs 6.51 to 7.36, a ratio of
  1.1300, exactly (Rout/R0)^(2n-1).
- **Same grain, total-flux law:** the aft end reaches the liner at 11.006 s,
  a full second early. Mean O/F is still 7.000 (the whole web is consumed,
  so the mass ratio cannot change), but the history does: 6.21 at ignition,
  6.99 at 10 s, then 14.9 at 11.5 s with half the port at the liner and 77
  at 11.9 s. 6.8 % of the oxidizer goes through at O/F > 8.75. Closing the
  valve at first burn-through instead leaves a 4.0 % sliver at O/F 6.69.
- **Tapered port:** R0 runs 30.05 mm at the head to 27.44 mm at the aft end,
  L = 425.9 mm (4.4 % shorter). Forward integration lands every station on
  Rout at tb to 7e-18 m, no liner exposure before tb, and O/F moves smoothly
  6.45 to 7.40.
- **Throttling, n = 0.5:** lumped O/F follows sqrt(mdot_ox) to all printed
  digits (7.127, 5.963, 5.040 at 100/70/50 %); the total-flux law sits
  about 3.4 % lower and falls slightly faster.

The burn-through time is converged to 2e-7 s in both nx (26 to 201
stations) and dt (4 ms to 1 ms).

## Verification (`test_hybrid.py`)

- n = 1/2 closed form against hand algebra; R0 and L invert the closed form
- RK4 radius and O/F history against the closed form to 1e-11
- total-flux law reduces to the lumped law as rho -> 0
- head end matches the closed form under the total-flux law
- integrated fuel flow equals geometric consumption to 1e-9, and to 1e-7
  with burn-through clipping
- trapezoid march converges at second order (observed 1.9-2.1)
- backward taper round-trips to 1e-11 m in a forward run with no case
- throttle ratios equal sqrt(0.7) and sqrt(0.5) to 1e-12

## How to run

    pip install numpy scipy pytest
    python3 study.py          # about 25 s
    python3 -m pytest -q

Full output is in `sample_output.txt`.
