# 071 - Trace Contaminant Control: Charcoal Bed Breakthrough and Catalytic Oxidizer Sizing

**Domain:** ECLSS

## Problem

A sealed 4-crew habitat (120 m^3 free volume, 180-day mission) accumulates
ammonia, CO, methane, hydrogen, alcohols, aldehydes and solvent vapours from
the crew and from equipment offgassing. A trace contaminant control system
removes them with a single-pass activated-charcoal bed and a catalytic
oxidizer. How much oxidizer flow is needed, how big does the bed have to be
to last the mission (x 1.25) before breakthrough, how does the bed flow
choice trade against carbon mass, and how long does the crew have if the
whole system stops?

Python (numpy, scipy).

Generation rates, isotherms and limits are representative design values,
not a specific vehicle's load model. Limits approximate 180-day SMACs; check
the current JSC 20584 table before using them.

## Approach

**Cabin.** Well mixed, parallel single-pass sinks:
`V dC/dt = G - sum(Q_k eta_k) C`, steady state `C = G / sum(Q_k eta_k)`,
time constant `V / sum(Q_k eta_k)`. With every sink off the rise is linear,
`t = V (SMAC - C) / G`. Health index `T = sum C/SMAC`.

**Bed.** Plug flow, gas-film linear driving force, Langmuir isotherm. With
the retained time `theta = t - eps z/u_s` the gas holdup drops out exactly.
In `x = c/c0`, `y = q/q0`, transfer units `xi = kf a z / u_s` and
`tau = kf a c0 theta / (rho_b q0)`:

```
dx/dxi  = -(x - x*(y))
dy/dtau =   x - x*(y),     x*(y) = r y / (1 - (1-r) y),  r = 1/(1 + b c0)
```

The stoichiometric front is at `tau = xi`, so bed life is the stoichiometric
time `m q0 / (Q c0)` times `tau_b / N`.

**Box scheme.** Trapezoid in both `xi` and `tau`. Node `(i, n)` needs only
`(i-1, n)` and `(i, n-1)`, so anti-diagonals are swept vectorised; the 2x2
implicit node system is linear in `x` and collapses to a quadratic in `y`.
Second order, no numerical diffusion, exactly conservative.

**Reference solutions.**

- Linear isotherm (`r = 1`), Anzelius/Schumann:
  `x = 1 - int_0^xi exp(-s - tau) I0(2 sqrt(s tau)) ds`.
- Favourable Langmuir, constant pattern. In the moving pattern `y = x`, so
  `ln x - r ln(1-x) = (1-r)(tau - tau0)`; the mass balance
  `int_0^1 tau(x) dx = xi` fixes `tau0 = xi + 1`. For small `x` this is the
  Wheeler-Jonas form `tau_b = xi + 1 - ln(1/x_b)/(1-r)`.

**Hardware.** `kf a` from Wakao-Funazkri (`Sh = 2 + 1.1 Re^0.6 Sc^1/3`,
`a = 6(1-eps)/dp`), pressure drop by Ergun, 3 mm granules at 0.15 m/s.

**Sizing rule.** A compound sizes the bed only if the oxidizer alone could
not hold it below 0.25 SMAC once the bed lets it through. Here that is
ammonia (the oxidizer must not see it: it would make NOx).

## Results

- Oxidizer: 3.52 m^3/h holds the light species at `T = 0.30`; 4 m^3/h
  chosen. CO (0.125) and formaldehyde (0.083) dominate.
- Bed flow trade: raising `Q_cb` from 4 to 45 m^3/h drops cabin ammonia from
  0.30 to 0.026 SMAC but raises carbon mass from 0.84 to 1.93 kg. Two causes:
  lower `c0` means a lower equilibrium loading `q0`, and the shorter bed (fixed
  face velocity) has fewer transfer units, so more of it is unused at
  breakthrough.
- Design: 12 m^3/h, 168 mm x 0.10 m, 1.07 kg. Ammonia stoichiometric time
  248 d (49.8 g capacity / 200 mg/d), 5 % breakthrough at 235.5 d; the 5.2 %
  unused bed is exactly the constant-pattern value
  `((ln 20 + r ln 0.95)/(1-r) - 1)/N`.
- Toluene (`r = 0.87`) and acetone (`r = 0.99`) spread like the linear case;
  35-38 % of their capacity is unused at breakthrough. Acetone breaks through
  on day 169, which the oxidizer covers at 0.002 SMAC.
- Dichloromethane is effectively linear (`r = 0.9999`, 6 mg/kg): the bed is
  spent for it in about a day, and from then on the oxidizer alone sets cabin
  DCM (0.21 mg/m^3). `T` goes 0.346 -> 0.364.
- Whole system off: ammonia reaches its SMAC in 3.8 days, CO in 8.8 days, and
  `T = 1` in 1.4 days. On restart the cabin recovers with a 10 h (bed) and
  30 h (oxidizer) time constant.

Not modelled: competitive adsorption (DCM and acetone would be displaced
earlier by toluene), intraparticle diffusion, humidity loading on the carbon,
and removal in humidity condensate.

## Verification

`test_tcc.py`:

- box scheme vs the Anzelius exact solution: 9e-6 at h = 0.05, observed
  order > 1.9
- box scheme converging to the constant pattern at 40 transfer units for
  r = 0.1, 0.3 (2e-3 in tau), and slower convergence as r rises (r = 0.6
  off by 0.6 at 20 units, 6e-4 at 160)
- `int_0^1 tau(x) dx = xi` for the pattern, `int (1 - x) dtau = xi` for Anzelius
- solid inventory equals `int (x_in - x_out) dtau` to 1e-9 with a varying inlet
- Wakao-Funazkri, Ergun and the cabin numbers against hand values; cabin
  transient against `solve_ivp`
- design-point ammonia breakthrough from the solver vs the pattern formula

## Run

```
python3 study.py
python3 -m pytest -q
```

## Sample output

See `sample_output.txt`.
