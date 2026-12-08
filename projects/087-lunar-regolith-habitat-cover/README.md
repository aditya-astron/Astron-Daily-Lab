# 087 - Lunar regolith thermal model and habitat cover sizing

**Problem.** A surface habitat buried under regolith sees a much quieter
thermal environment than the surface, which swings from about 385 K at noon
to under 100 K before dawn. How deep is quiet, how warm is the subsurface
really, and how much heat does a 20 C shell lose through a given cover?
Answering that needs a regolith model that gets the nonlinear physics right,
because it decides the mean temperature the cover settles at.

## Model

One-dimensional conduction with the Hayne et al. (2017) regolith model:

    rho(z) = rho_d - (rho_d - rho_s) exp(-z/H)          1100 -> 1800 kg/m^3, H = 6 cm
    kc(z)  = k_d - (k_d - k_s)(rho_d - rho)/(rho_d - rho_s)   0.74 -> 3.4 mW/m/K
    k      = kc(z) [1 + chi (T/350)^3],  chi = 2.7      (radiation across pores)
    cp(T)  = quartic fit to Hemingway et al. (1981)
    surface: S (1 - A(theta)) cos(theta) - eps sigma T^4 + conduction,  eps = 0.95

Because k = kc(z) g(T), the Kirchhoff variable G(T) = T + chi T^4/(4 * 350^3)
makes the flux linear: q = -kc dG/dz. The finite-volume flux is written in G,
storage uses the exact enthalpy integral of cp, time stepping is BDF2 with a
Newton solve (tridiagonal) per step. Two consequences:

- The scheme conserves energy exactly, and in the periodic state every
  interface carries the same mean flux, so **<G(T)>(z) = <G(Ts)> + q_geo R(z)**
  with R = integral dz/kc. This holds to round-off in the discrete solution.
- G is convex, so the deep temperature Ginv(<G(Ts)>) sits above the mean
  surface temperature: "thermal pumping". The identity also gives a closed-form
  heat leak for a buried shell: q = (G(T_hab) - <G(Ts)>) / R(d).

The deep layers take hundreds of lunations to settle, so spin-up nudges the
profile each lunation toward that identity. The nudge is zero at the fixed
point, so it speeds convergence without changing the answer (16 lunations
instead of ~1000).

## Verification (`make test`)

| Check | Result |
|---|---|
| dH/dT = cp, Ginv(G(T)) = T, cp(300 K) by hand | 5e-11, 770.85 J/kg/K |
| noon radiative equilibrium ((1-0.12) S / (eps sigma))^(1/4) | 386.15 K by hand |
| constant properties, sinusoidal surface: damped wave A e^(-z/d) sin(wt - z/d) | 0.068 / 0.017 / 0.0043 K, order 4.00 |
| steady state with kc(z) and g(T) vs Kirchhoff + Simpson quadrature | 0.072 / 0.019 / 0.0048 K, order 3.8-3.9 |
| periodic surface balance absorbed - emitted = -q_geo | 9e-10 W/m^2 |
| <G_i> identity at every node | 3e-8 K |
| halving dz and dt | Tmax 0.000 K, Tmin 0.006 K, T(2.5 m) 0.000 K |
| buried shell: surface net flux = shell flux | to 1e-6 W/m^2 |

The equatorial run gives 385.2 K at noon and 93.7 K before dawn, in line with
Diviner equatorial observations (noon near 390 K, pre-dawn near 95 K).

## Results (`make run`, full output in `sample_output.txt`)

**Equator, no habitat.** The swing drops below 10 K at 0.19 m, 1 K at
0.34 m and 0.1 K at 0.50 m. The mean surface temperature is 210.9 K but the
subsurface sits at 251.4 K before the geothermal gradient: a +40.6 K pumping
offset from the T^3 radiative conductivity. With chi = 0 the 2.5 m offset is
+13.7 K, essentially all geothermal gradient through the lower conductivity. T(2.5 m) = 258.156 K matches the
identity to the printed digit.

**Latitude.** The 1 K depth barely moves (0.34 m at the equator, 0.30 m at
85 deg) because it is set by the material skin depth, not the insolation;
the deep temperature falls from 254 K to 106 K.

**Habitat shell at 293.15 K, equator.**

| cover | 0.25 m | 0.5 m | 1 m | 2 m |
|---|---|---|---|---|
| natural regolith, q (W/m^2) | 0.93 | 0.54 | 0.29 | 0.15 |
| diurnal flux swing at shell (W/m^2) | 1.31 | 0.035 | 0 | 0 |
| closed-form estimate (W/m^2) | 0.95 | 0.55 | 0.30 | 0.15 |
| 10x conductive cover, q (W/m^2) | 8.5 | 4.5 | 2.3 | 1.2 |

Half a metre of undisturbed regolith is an R-150 (m^2 K/W) blanket: a 100 m^2
roof loses about 54 W while the crew generates several kilowatts, so the cover
gives no useful heat rejection and the habitat needs its own radiators. At
0.5 m the diurnal flux swing is 6.5 % of the mean; at 0.25 m it is larger
than the mean. The closed form, which only needs the no-habitat surface mean,
is within 1.3 % for natural regolith from 0.5 m down; it overestimates at shallow depth where the habitat warms the surface.
Compacting the cover changes little (0.59 vs 0.54 W/m^2 at 0.5 m) because
the bulk is already at k_d; bagged or sintered cover with 10x the contact
conductivity loses 8x more and needs a metre to bring the swing under 3 W/m^2.

## Run

    make test    # verification
    make run     # study (about 4 s)

Requires a C++17 compiler. Assumptions: zero obliquity, 1 AU, flat terrain,
no lateral conduction, shell treated as isothermal.

Reference: Hayne, P. O. et al. (2017), Global regolith thermophysical
properties of the Moon from the Diviner Lunar Radiometer Experiment,
J. Geophys. Res. Planets 122, 2371-2400.
