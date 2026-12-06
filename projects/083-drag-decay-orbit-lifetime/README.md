# 083 - LEO Drag Decay and Orbit Lifetime

**Domain:** Orbital mechanics  **Language:** Python (numpy, scipy)

## Problem

How long does a small satellite stay up, and how much do the usual shortcuts
cost? Specifically:

- Is there an exact lifetime for a circular orbit in a piecewise-exponential
  atmosphere, and does it agree with a full Cartesian propagation?
- How good is King-Hele's Bessel-function theory for eccentric orbits, and
  where does it break?
- How much does the co-rotating atmosphere change the answer?
- Which altitudes meet the 5-year (FCC) and 25-year disposal rules for a
  given ballistic coefficient?

## Approach and equations

Drag acceleration along the velocity, B = Cd A / m:

    f = -1/2 B rho |v| v

**Circular orbits.** Gauss's equation gives da/dt = -B rho sqrt(mu a), i.e.
2 pi B a^2 rho per revolution. In a layer rho = rho0 exp(-(a - a0)/H), the
substitution a = H u^2 turns the lifetime integral into Dawson's function:

    t = [2 sqrt(H) exp((a - a0)/H) F(sqrt(a/H))] / (B rho0 sqrt(mu))

evaluated between layer edges and summed over the table. No small-H or
frozen-sqrt(a) approximation.

**Eccentric orbits.** In eccentric anomaly, with r = a (1 - e cos E), the
per-revolution changes are exact integrals:

    Da = -B a^2         int rho(r) (1 + e cosE)^(3/2) (1 - e cosE)^(-1/2) dE
    De = -B a (1 - e^2) int rho(r) cosE sqrt((1 + e cosE)/(1 - e cosE)) dE

These are evaluated with 3200-point Gauss-Legendre over the true table
atmosphere and integrated as an averaged (a, e) ODE. King-Hele's version
anchors one exponential at perigee, rho = rho_p exp(-c (1 - cos E)) with
c = a e / H, and expands to O(e^2):

    Da = -2 pi B a^2 rho_p e^-c [I0 + 2e I1 + 3/4 e^2 (I0 + I2)]
    De = -2 pi B a rho_p (1 - e^2) e^-c [I1 + e/2 (I0 + I2) + e^2/8 (3 I1 + I3)]

(`scipy.special.ive` gives I_n(c) e^-c directly, so large c does not overflow.)

**Rotating atmosphere.** Drag uses v_rel = v - w x r. For near-circular
orbits King-Hele's factor F = (1 - r w cos i / v)^2 scales the decay rate.

**Truth.** Cartesian two-body plus drag, DOP853 at rtol 1e-11, stopped at
120 km.

Atmosphere: Vallado's piecewise-exponential table (Table 8-4), static.

## How to run

    pip install numpy scipy pytest
    python3 study.py        # about 40 s, output in sample_output.txt
    python3 -m pytest -q    # 10 tests, under 1 s

## Results

B = 0.022 m^2/kg (m / Cd A = 45.5 kg/m^2) unless stated.

- **Circular, 300 km.** 149 m per revolution at the start. Lifetime to
  120 km: Dawson 17.6154 d, trapezoid on 2e5 points agrees to 4e-11, the
  averaged ODE to 1.4e-8, and the Cartesian run (280 revolutions) gives
  17.6258 d, +5.9e-4. That residual is real physics: drag builds up a
  2e-3 eccentricity near the end, which the circular model leaves out. A
  one-layer hand estimate for 300 to 250 km (12.824 d) agrees with the exact
  12.819 d to 3e-4.
- **King-Hele series accuracy.** In a single exponential (H = 60 km) the
  O(e^2) series error grows like e^3: 4e-11 at e = 0.001, 9.5e-5 at 0.05,
  6e-3 at 0.2. The O(1) term alone (I0) is already 1 % off at e = 0.01.
  In the real table the dominant error is not truncation but the anchored
  scale height: with perigee at 250 km Da is 2.5-3 % low, and once perigee
  drops into the 200-250 km layer (H = 37 km) it is 8-11 % low, because H
  rises with altitude and one layer underestimates density near apogee.
- **Eccentric 250 x 800 km.** Apogee falls 800 -> 291 km while perigee moves
  only 250 -> 191 km in 110 days: drag acts mostly at perigee and
  circularises the orbit. Averaged quadrature tracks the Cartesian perigee
  and apogee to 0.2 km over the whole life, and the lifetime 112.684 d vs
  112.697 d (-1.2e-4). Perigee-anchored King-Hele gives 133.2 d, 18 % long,
  for the reason above. For scale: a circular orbit at 250 km lasts 4.8 d,
  one at the 525 km mean altitude 3.5 years.
- **Co-rotating atmosphere.** At 300 km and 51.6 deg, F = 0.9232: ignoring
  rotation underestimates lifetime by 8.3 %. Static lifetime / F (19.080 d)
  matches the rotating Cartesian run (19.066 d) to 7.7e-4. For a
  sun-synchronous orbit (retrograde) F = 1.017, so decay is slightly faster.
- **Disposal rule altitudes (circular, this atmosphere):**

| m / Cd A [kg/m^2] | 5 years | 25 years |
|---|---|---|
| 20 | 597.5 km | 705.6 km |
| 50 | 540.4 km | 642.6 km |
| 100 | 498.8 km | 597.5 km |
| 200 | 458.8 km | 554.2 km |

Lifetime is exactly proportional to m / Cd A, so the table rescales for any
spacecraft.

## Sample output (excerpt)

    lifetime to 120 km:
      Dawson closed form        17.615415 d
      trapezoid, 2e5 pts        17.615415 d   (-4.1e-11)
      averaged (a, e) ODE       17.615415 d   (-1.4e-08)
      Cartesian truth           17.625777 d   (+5.9e-04, 4.5 s, e at end 2.2e-03)
    ...
      lifetime: Cartesian 112.697 d (30 s), averaged-quad 112.684 d (-1.2e-04),
                averaged-KH 133.188 d (+18.2%)

## Files

| file | contents |
|---|---|
| `decay.py` | atmosphere table, Dawson lifetime, exact and King-Hele per-rev rates, averaged and Cartesian propagators |
| `study.py` | the five studies above |
| `test_decay.py` | Dawson vs trapezoid, hand formula, 1/B scaling, series convergence, one-rev Cartesian check of Da and De, rotation factor, element round trip |
| `sample_output.txt` | full output of `study.py` |

## Limits

The table is static and sits on the high side of a solar-cycle average near
400 km; real lifetimes swing by a factor of several over the 11-year cycle,
so the absolute years are a planning figure, while the method comparisons
do not depend on the atmosphere chosen. The atmosphere is spherical, the
attitude (and so Cd A) is constant, and J2 is left out; J2 rotates the line
of apsides but barely changes the orbit-averaged decay.
