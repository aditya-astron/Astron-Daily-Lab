# 085 - Blackbody calibration cavity: effective emissivity and brightness-temperature error

**Domain:** Thermal analysis (radiative exchange)

## Problem

A thermal-IR radiometer (3.7, 8.6, 10.8 and 12 um channels, 30 mm beam)
calibrates against an on-board cylindrical blackbody. The walls are painted
with a diffuse black of eps = 0.90 and a PRT sits in the bottom. The
radiometer looks along the axis at the bottom centre.

Requirement: brightness temperature within 0.1 K of the PRT at 300 K. Two
things degrade it. The instrument interior at 270 K reflects in through the
aperture. The walls have a 0.3 K axial gradient, with the mouth colder.

The design questions:

- How deep must the cavity be?
- Does an aperture lid (a narrower opening on a wider cavity) buy depth back?
- How much does the paint's specular fraction matter?

## Approach

**Exact view factors.** Every exchange in a coaxial cylinder reduces to one
closed form, between parallel coaxial disks. It is written so it is symmetric
and does not cancel:

    A1 F12 = 2 pi r1^2 r2^2 / (W + sqrt((h^2 + (r1-r2)^2)(h^2 + (r1+r2)^2))),
    W = h^2 + r1^2 + r2^2

- Annuli follow by superposition.
- Wall bands follow from the flux through the virtual disks at their ends,
  using `G(h) = pi R^2 (1 - F) = pi R^2 2s / (sqrt(s^2+4) + s)` with
  s = h/R.
- A band's self view factor is `1 + h - sqrt(1 + h^2)`, with h = H/D.

The rows close to 8e-13 and reciprocity holds by construction.

**Radiosity.** Elements are 160 wall bands, 60 bottom annuli and 40 lid
annuli, clustered at the mouth and the corner. Each is diffuse and gray:

    J_i = eps E_i + (1 - eps) (sum_j F_ij J_j + F_i,hole E_env)

Two effective emissivities come out of the solution:

- `eps_h`, the hemispherical value: flux through the hole divided by `A_hole E`.
- `eps_n`, the normal value: radiosity at the bottom centre point, using exact
  point-to-element view factors `r^2/(r^2+h^2)`. This is what the
  radiometer sees.

The spectral version uses Planck exitance per element (with the gradient)
and the 270 K environment in the hole. It is inverted to a brightness
temperature.

**Monte Carlo tracer.** An independent check, written without the
view-factor code. By reciprocity, the cavity's emissivity equals its
absorptance for rays entering along the same directions. It handles Lambertian
or axial entry, partly specular walls, a cone bottom and a spherical cavity.

**Gouffe's formula** is the usual hand estimate, and it is compared against
the exact solution.

## Verification (`cargo test --release`, 16 tests)

**Closed forms**
- Disk view factor: matches the closed form `(3 - sqrt 5)/2`, the textbook
  form, reciprocity, and the far-field limit.
- Tube self view factor: agrees two ways to 1e-12.
- The point view factors sum to 1.

**Enclosure algebra**
- Closure to 1e-11, exact symmetry, no negative entries.
- Kirchhoff: emission plus reflectance equals 1 to 1e-12.

**Physics limits**
- Black walls give exactly 1.
- A very shallow cavity behaves as a flat plate: eps_eff equals eps.
- An almost-closed cavity is above 0.9999.
- An isothermal enclosure at the environment temperature reads its own
  temperature to 1e-9 K, for any eps.

**Numerics**
- Second-order mesh convergence: successive differences shrink about 4x.
- Planck: round-trip, dL/dT, and the Wien peak at 2897.77 um K.
- The brightness error matches its linearisation
  `-(1-eps_n)(L(T)-L(Tenv))/(dL/dT)` to 0.2 %.

**Monte Carlo**
- Diffuse sphere: matches the exact result
  `eps/(1-(1-eps)(1-f))` within 1.6 sigma.
- Diffuse cylinder: radiosity and tracer agree within 1.4 sigma at
  sigma ~ 3e-5, for both eps_h and eps_n, across four geometries.
- A specular flat bottom returns the axial beam: eps_n = eps.

## Results

**Depth (open cavity, 30 mm aperture).**
- At 12 um the environment term is `-26.7 K x (1 - eps_n)`, so 0.1 K needs
  eps_n of about 0.9965.
- L/D = 2 misses the requirement (-0.178 K). The minimum depth is
  **L = 81.6 mm (L/D 2.72)**, with eps_n = 0.99651.
- The same cavity reads -0.068, -0.093 and -0.098 K at 3.7, 8.6 and 10.8 um.
  The gradient contributes only -0.007 K.
- Leading order, `1 - eps_n ~ (1 - eps) Ra^2/(Ra^2 + L^2) = 0.00327`. The
  remaining 6 % comes from the walls near the mouth radiating below E.

**An aperture lid does not help this instrument.**
- With the 15 mm hole fixed by the beam, widening the cavity to Ra/R = 0.5
  *raises* the required depth to 85.2 mm.
- Internal area grows 2.5x (84 to 210 cm^2).
- The bottom centre's view of the hole depends only on Ra and L. The lid
  mainly adds a cold surface at mouth temperature.
- The lid does help eps_h: at L/D 2 it rises from 0.975 to 0.995 with
  Ra/R = 0.5.

**Gouffe is the wrong tool here.**
- The hemispherical emissivity of an open tube saturates at 0.975, because
  of grazing views of the mouth walls. Gouffe tends to 1, so it understates
  (1 - eps_h) by up to 22x at L/D 6.
- Against the normal value it errs the other way, overstating (1 - eps_n)
  by 1.04-3x.

**Paint specularity dominates.**
- With 30 % specular reflection, a flat bottom bounces the axial beam
  straight back out. eps_spot falls to 0.967 (-0.87 K), and to 0.900
  (-2.66 K) for a mirror finish.
- A 120 deg cone bottom (8.7 mm tall) fixes this. It gives 0.9978 at 30 %
  specular and above 0.99999 when fully specular.
- A cone bottom on the 81.6 mm cylinder makes the design robust to the
  paint's BRDF.

## Run

    cargo run --release      # full study, see sample_output.txt (~6 s)
    cargo test --release

Pure Rust, no dependencies.
