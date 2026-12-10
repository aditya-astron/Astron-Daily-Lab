# 091 - LOX/LH2 Equilibrium Combustion and Shifting vs Frozen Nozzle Expansion

## Problem

Ideal vacuum Isp is the number every LOX/LH2 engine trade starts from, and it
depends on a modelling choice: whether the exhaust stays in chemical
equilibrium as it expands (shifting) or stops reacting at some point (frozen).
The chamber is hot enough that 6-12 % of the gas is H, O and OH radicals, so
the choice is worth several percent. The goals:

- compute chamber equilibrium and nozzle expansion from first principles,
  and reproduce NASA CEA to engineering accuracy
- find the throat consistently for each flow model
- quantify the shifting/frozen gap for a high-pressure booster
  (206.4 bar, eps 69) and a low-pressure upper stage (44.1 bar, eps 280)
- find the Isp-optimal mixture ratio and see how it moves with the flow model

## Approach and equations

**Chemistry.** Nine ideal-gas species (H2, H, O2, O, OH, H2O, HO2, H2O2, O3)
with NASA 7-coefficient fits from McBride, Gordon and Reno (NASA TM-4513,
1 bar standard state). Gibbs minimization by element potentials: at the
minimum each chemical potential is a sum of element potentials,

    g_j(T) + ln x_j + ln(P/P0) = sum_i a_ij lambda_i

so ln x_j is linear in lambda. Newton solves sum x_j = 1 and
N sum_j a_ij x_j = b_i for (lambda, ln N), with step capping and
backtracking; the starting lambda is pinned on the two major species so
cold, far-off-stoichiometric states (minor species at 1e-80) still converge.
HP and SP states are Brent root finds in T around the TP solve.

**Propellants.** H2(L) at 20.27 K, -9.012 kJ/mol and O2(L) at 90.17 K,
-12.979 kJ/mol (CEA reactant values). This gives h0 = -1026.05 kJ/kg at
O/F 5.55157, the same as CEA.

**Nozzle.** Infinite-area chamber, adiabatic, isentropic, 1-D:

    h(P) + u^2/2 = h0,   s(P) = s0,   G = rho u = mdot/A
    throat:  u = a  (a_eq^2 = (dP/drho)_s re-equilibrated, or a_f^2 = gamma_f R T/M)
    exit:    G(Pe) = G_t / eps          Ivac = (u_e + Pe/(rho_e u_e)) / g0
    c* = Pc / G_t

Three flow models: shifting, frozen at the chamber, frozen at the throat
(equilibrium to the throat, then fixed composition).

## Results

**CEA reproduction** (RP-1311 Example 8, O/F 5.55157, 53.3172 bar, shifting):

| | CEA | TM-4513 data | OH at 37.28 kJ/mol |
|---|---|---|---|
| Tc [K] | 3383.85 | 3389.46 | 3384.03 |
| x_OH chamber | 0.033341 | 0.031672 | 0.033397 |
| c* [m/s] | 2332.34 | 2333.54 | 2332.48 |
| Ivac eps 75 [m/s] | 4554.91 | 4555.22 | 4554.76 |

With the TM-4513 data, Isp is within 0.013 % at every area ratio, and Tc is
5.6 K high. The whole residual comes from the OH heat of formation. TM-4513
uses 39.35 kJ/mol. The current CEA library uses about 37.3 kJ/mol. Moving
OH alone to 37.28 brings Tc to 0.18 K, mole fractions to 0.3 % and Isp to
0.003 %.

**Throat.** The throat comes from solving u = a, and G peaks there to 1e-7
(checked at +-0.1 %). At 206.4 bar, O/F 6, gamma_s is 1.149 and frozen gamma
is 1.191, so using a_frozen for an equilibrium flow puts the throat 1.8 %
wrong in speed. In the frozen-at-throat model, the frozen Mach number at the
freeze point is only 0.982. G keeps rising 0.03 % past the throat, so the
sudden-freeze model is slightly inconsistent. It is small, but it is real.

**Operating points, vacuum Isp:**

| | shifting | frozen at throat | frozen at chamber |
|---|---|---|---|
| booster, O/F 6, 206.4 bar, eps 69 | 462.9 s | 451.1 s (-2.6 %) | 445.8 s (-3.7 %) |
| upper stage, O/F 5.88, 44.1 bar, eps 280 | 481.2 s | 460.4 s (-4.3 %) | 452.7 s (-5.9 %) |

The gap is larger for the upper stage because its chamber pressure is lower
(more dissociation) and its expansion is longer, with more recombination to
recover. Flight engines in these classes run a few percent under the
shifting number because of kinetics, boundary layer and divergence losses.
That puts real performance between the frozen-at-throat and shifting values.

**Optimum mixture ratio** (max Ivac):

| | shifting | frozen at throat | frozen at chamber |
|---|---|---|---|
| booster | 5.10 (464.4 s) | 4.34 (460.3 s) | 4.11 (458.0 s) |
| upper stage | 5.66 (481.3 s) | 4.21 (471.7 s) | 3.93 (467.8 s) |

Shifting flow moves the optimum about 1.0-1.7 units of O/F leaner. Engines run at
5.5-6 because of tank density, and this shows that choice costs almost
nothing in an equilibrium nozzle (0.1-1.5 s). It would look much more
expensive in a frozen-flow trade.

**Dissociation** at 206.4 bar: the chamber is 50 K below the undissociated
temperature at O/F 4, 349 K below at O/F 6 and 916 K below at O/F 8. The
radical fraction goes from 1 % to 12 %. Recombination in the nozzle
returns 3.7, 17.1 and 30.1 s of Ivac.

## How to run

    pip install numpy scipy pytest
    pip install cantera pyyaml     # optional, for the cross-check tests
    python3 study.py               # about 11 s
    python3 -m pytest -q           # 28 tests

## Verification

- TP equilibrium matches Cantera's solver on the same data (with the 1 bar
  reference pressure set explicitly) to 1e-9 relative in every mole fraction
  above 1e-14, over O/F 0.5-40, 300-6000 K and 1 mbar-200 bar.
- HP chamber temperature matches Cantera to 1e-5 K. Shifting-expansion
  states match Cantera SP equilibrium to 1e-4 K.
- Element-conserving perturbations always raise G, so the solution is a
  constrained minimum, not just a stationary point.
- At 1000 K the composition is complete combustion to 1e-8.
- A single species with constant cp (gamma = 4/3) reproduces the textbook
  Pt/Pc, c*, area-Mach relation and exit velocity to 1e-7 or better, in both
  shifting and frozen modes.
- Along the expansion, s = s0 to 1e-12, h + u^2/2 = h0, and G_t/G_e = eps to
  1e-10.
- CEA Example 8 regression with both OH values.

## Sample output

See `sample_output.txt`. Excerpt:

```
1. CEA RP-1311 Example 8: LOX/LH2, O/F 5.55157, Pc 53.3172 bar, shifting
   Tc [K]                               3383.845              3389.456              3384.027
   c* [m/s]                              2332.34               2333.54               2332.48
   Ivac eps 75 [m/s]                     4554.91               4555.22               4554.76
   worst Ivac error: 0.0133 % with TM-4513 data, 0.0034 % with the revised OH value
```

References: B. J. McBride, S. Gordon, M. A. Reno, NASA TM-4513 (1993);
S. Gordon, B. J. McBride, NASA RP-1311 (1994), Example 8, from the output
in the NASA CEA repository documentation.
