# 100 - Combustion Chamber Acoustic Modes, Temperature Stratification and Injector Baffles

## Problem

High-frequency combustion instability locks onto the chamber's acoustic
modes, and the first tangential (1T) mode is usually the dangerous one. The
standard fixes are to know where the modes sit and to put radial blade
baffles on the injector face. The textbook estimate, a rigid cylinder at the
hot-gas sound speed, ignores two things that matter at the injector face:
the gas there is cold, and the baffles change the mode shapes. Goals, for a
300 mm diameter, 350 mm long chamber with c = 1250 m/s (LOX/kerosene class,
about 3500 K, gamma 1.2):

- build a mode solver that handles a variable sound speed and internal
  baffle blades, and verify it against every closed form available
- find how a cold injector zone shifts the transverse modes and where it
  concentrates them
- find what 3, 4 and 6 radial blades of increasing length do to the 1T
  frequency, to the transverse velocity at the injector face, and what new
  modes the compartments add

## Approach and equations

**Operator.** Linear acoustics, no mean flow, uniform mean pressure. Since
rho c^2 = gamma p is uniform, a variable sound speed gives

    div(c^2 grad p) + w^2 p = 0,   dp/dn = 0 on walls, face and throat

The throat is treated as rigid (short-nozzle approximation; a real nozzle
adds some damping and shifts frequencies by a few percent).

**Discretisation.** Cell-centred finite volumes on (r, theta, z): each face
conductance is c^2 x area / distance, M = diag(cell volume). The pencil
K p = w^2 M p is symmetric, the axis needs no special case (its face has zero
area), and a baffle blade is just a set of azimuthal faces with zero
conductance. The lowest modes come from shift-invert Lanczos with a
minimum-degree LU (less than half the fill of the default ordering here).

**Analytic references.**

- closed cylinder: f = c/(2 pi) sqrt((a_mn/R)^2 + (q pi/L)^2) with J'_m(a_mn) = 0
- full-length blades: each 2 pi/N sector has modes J'_nu(kR) = 0, nu = jN/2
  (nu = 3/2 for three blades), plus the sector's own 1R
- c^2 linear in z (temperature linear in z): (c^2 Z')' + w^2 Z = 0 becomes
  Bessel's equation in x = 2 w c(z)/b with b = d(c^2)/dz, so
  Z = J0(x) Y1(x0) - Y0(x) J1(x0) satisfies Z'(0) = 0, and a cosine in the
  hot zone is matched on Z and c^2 Z' at the end of the ramp
- with c = c(z) only, transverse shapes still separate: each transverse
  wavenumber kT gives a 1-D Sturm-Liouville problem
  (c^2 Z')' + (w^2 - c^2 kT^2) Z = 0, solved by FV and checked by shooting

**Mode metrics** (3-D runs): dominant azimuthal order |m|, fraction of the
potential energy (integral of p^2) inside the baffled zone, and the rms
transverse pressure gradient on the injector-face cell layer divided by its
chamber average. That last ratio is the face transverse velocity relative to
the mean (1 for an unbaffled tangential mode). Blade faces are left out
because no flow crosses them.

## How to run

    pip install numpy scipy pytest
    python3 -m pytest -q test_chamber_modes.py   # about 3 s
    python3 study.py                             # about 5 min, 2 cores

## Results (sample_output.txt)

**Verification.**

- The derivative Bessel zeros match the A&S tables to 1e-10.
- 2-D (r, z) FV against the closed cylinder converges at order 2.00 for 1T,
  1T1L and 1R.
- The 3-D assembly equals the union of 2-D problems with the discrete theta
  eigenvalue to 7e-14.
- Full-length blades reproduce the sector modes at order 2.00:
  J'_{3/2} = 2.4605, J'_2 = 3.0542, and the 1R = 3.8317 for six blades, since
  J'_3 = 4.2012 is higher. Each sealed sector also gives one zero mode.
- Stratified chamber: the exact Bessel/cosine roots and shooting agree to
  4e-10 Hz, and FV converges at order 2.00. Shooting and FV also agree on 1T
  and 1T1L with the cold zone.
- 3-D unbaffled on the production 20x48x56 grid: 1T 2440.8 Hz vs 2441.9
  exact, 1T1L 3024.1 vs 3025.2.

**Cold injector zone.** Uniform-chamber modes: 1L 1785.7, 1T 2441.9, 2T 4050.8
and 1R 5082.0 Hz. With temperature ramping linearly from a quarter of the
hot value at the face (c0 = 625 m/s) to full temperature at 100 mm:

- 1T drops 9.3 % to 2215.5 Hz, 2T drops 16 % to 3393 Hz and 1R drops 20 %
  to 4054 Hz. The longitudinal mode moves only 2 %.
- The transverse modes become trapped against the injector face. At the
  nozzle end, 1T keeps 33 % of its face amplitude, 2T 4 % and 1R 1 %. A
  transverse mode is cut off in gas where w < c kT, so the hot zone acts as
  an evanescent region.
- Scaling the cylinder result by the volume-averaged sound speed
  overpredicts 1T by 3 % and 2T by 12 %. The error grows with kT because
  the mode samples only the cold gas.

**Baffles** (constant c, blades from the axis to the wall):

| N | Lb/R | branch 1: f, Ez, u_face | branch 2: f, Ez, u_face | compartment m >= 2 |
|---|------|------------------|------------------|------|
| 4 | 0.17 | 2408 Hz, 0.09, 0.78 | 2977 Hz, 0.14, 0.96 | - |
| 4 | 0.33 | 2297 Hz, 0.30, 0.62 | 2877 Hz, 0.22, 0.46 | - |
| 4 | 0.67 | 1857 Hz, 0.75, 0.28 | 2768 Hz, 0.12, 0.04 | 2294 Hz (m=2) |
| 4 | 1.00 | 1463 Hz, 0.90, 0.10 | 2759 Hz, 0.10, 0.08 | 1691 Hz (m=2) |

The full N = 3, 4, 6 sweep is in sample_output.txt.

- **Short baffles** (Lb/R up to 0.33) do what the classical picture says.
  1T falls by 1-8 %, more with more blades (6 blades at 0.33R: 2255 Hz).
  Face transverse velocity drops to 0.48-0.83 of the chamber mean.
- **From Lb/R of about 0.5 the m = 1 spectrum reorganises.**
  - The lower branch becomes a compartment mode. 55-58 % of its energy is
    behind the blades at 0.5R, and 75-95 % from 0.67R on. It follows a quarter-wave law c/(4 (Lb + d)) with a
    nearly constant end correction: d = 0.39-0.40R for 3 blades, 0.42R for
    4 and 0.46R for 6.
  - The open-chamber 1T is pushed up to 2720-2800 Hz, 12-15 % above the
    unbaffled 1T. With 4 or 6 blades its face transverse velocity is 1-10 %
    of the mean. With 3 blades it is still 18-26 % from 0.67R on, because a 120 deg
    compartment carries its own nu = 3/2 transverse motion.
- With four or more blades, out-of-phase neighbouring compartments add
  m >= 2 modes with a smaller end correction (d of about 0.22R). For 4
  blades at Lb = R this puts a compartment mode at 1691 Hz, 5 % below 1L
  (1721 Hz and 3.6 % below after grid extrapolation).
  At Lb = 0.67R the m = 1 compartment mode sits at 1857 Hz, 4 % above 1L.
  Baffle length therefore has to be chosen against the longitudinal modes
  too, not only for 1T suppression.
- **Grid convergence.** Blade-tip edges make the field singular like r^(1/2),
  so modes that feel the blades converge only at first order. Richardson
  extrapolation over three grids puts the production-grid frequencies of
  baffle-dominated modes 0.7-1.8 % low (for example 1463 vs 1483 Hz
  extrapolated). The open-chamber 1T converges at order 2 (2758.8 vs
  2760.0 Hz). End corrections are good to about 5 mm.

## Files

- `chamber_modes.py`: analytic references, 1-D/2-D/3-D FV operators, baffle
  mask, eigen-solver and mode metrics
- `study.py`: sections A-E above
- `test_chamber_modes.py`: unit and convergence checks
- `sample_output.txt`: full study output
