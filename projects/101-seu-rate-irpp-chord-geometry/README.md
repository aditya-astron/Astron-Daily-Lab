# 101 - Heavy-Ion SEU Rate: Exact RPP Chord Geometry, IRPP and the Petersen Figure of Merit

**Domain:** Radiation shielding and effects

## Problem

A 1.41 x 1.41 um SRAM cell has a heavy-ion Weibull fit from a cyclotron run
(Lth = 1.0, W = 15 MeV cm^2/mg, s = 1.5, sigma_sat = 2e-8 cm^2). Turning that
into an on-orbit upset rate needs a sensitive-volume model and an LET
spectrum, and the two common routes, the integral RPP calculation and the
Petersen figure of merit R = C sigma_sat / L_0.25^2, can disagree by several
times. Goals:

- get the chord-length distribution of a rectangular parallelepiped exactly,
  not from a ray-tracing histogram
- build an RPP/IRPP rate integrator and check it against closed forms and
  Monte Carlo
- see how much the unknown sensitive depth moves the answer
- find where the 1/L^2 figure of merit comes from and why it overpredicts
  for real cell sizes

## Approach and equations

**Chord distribution from the covariogram.** For a convex body K the set
covariogram g(h) = vol(K n (K+h)) integrated over directions gives

    G(r) = int_{S^2} g(r w) dw = pi S int_r^inf (s - r) f(s) ds
    Fbar(r) = P(s > r) = -G'(r) / (pi S)

for mu-random (isotropic) chords, since the projected area averaged over the
sphere is S/4. For a box g(h) = prod (a_i - |h_i|)_+ exactly, so -G'(r) is a
polynomial integrated over the sphere. In (mu, phi) the box limits become
phi > arccos(a/(r rho)), phi < arcsin(b/(r rho)), mu < c/r; the phi integral
is done in closed form and the mu integral piecewise between the points where
those limits switch, with a cosine map that removes the square-root endpoint
behaviour. Checks: Fbar(0) = 1, <s> = 4V/S (Cauchy), <s^4> = 12 V^2/(pi S)
(from int r^2 G dr = V^2), zero beyond the space diagonal, and ray tracing.

**Rate.** An isotropic intensity n(L) dL crosses the body at pi S n dL per
second. With Q = k L0 c (k = 0.01033 pC/um per MeV cm^2/mg in Si),

    R(L0) = pi S int n(L) Fbar(c L0 / L) dL
    R_IRPP = int R(L0) dW(L0)           (Weibull as the threshold distribution)

**Thin-plate limit and the figure of merit.** For c << a, b: Fbar = 1 for
r < c and (c/r)^2 for r > c, and S = 2 sigma, so

    R = 2 pi sigma [ int_0^L0 (L/L0)^2 n dL + I(>L0) ] -> 2 pi M2 sigma / L0^2

once L0 is above the iron knee (M2 = int L^2 n dL). That is the
1/L^2 law, with C = 2 pi M2.

**Model spectrum.** I(>L) = A L^-g1 up to an iron knee at 28 MeV cm^2/mg, then
(L/28)^-10 to a hard stop at 100. A is set so 2 pi M2 = 200 per day, the size
of Petersen's GEO solar-minimum constant, so rates read in familiar units.
This is a parametric stand-in, not CREME96 output: absolute rates belong to
the model, and the findings are stated as ratios with g1 = 1.5, 2.0, 2.5.

## Results (sample_output.txt)

- Chord distribution: Cauchy and fourth-moment identities hold to 1e-14 on
  four boxes; ray tracing with 2e6 chords agrees within 1e-3 everywhere
  (DKW-limited). The thin plate tends to (t/r)^2 (0.95-0.96 at t/a = 0.02).
- Rate integrator: pure power-law spectra match A <s^g> (c L0)^-g for a box
  and 2/(g+2) for a sphere to 4e-11; Monte Carlo with 4e6 draws agrees within
  1.8 sigma at 0.13 % precision for L0 = 3, 15, 40; the Weibull quadrature
  moves 2e-8 from 64 to 128 nodes.
- Reference cell, 1 um depth (78 fC at L_0.25 = 7.54): IRPP gives
  1.77e-8 upsets/bit-day. A step at L_0.25 gives 0.71x that, a step at Lth
  40x, and the figure of merit with C = 200 gives 4.0x. On a 4 Gbit memory
  that is 76 vs 302 upsets/day.
- Depth: the same Weibull with depth 0.1 to 4 um spans 2.75x to 0.35x the 1 um
  rate. The depth is set by the test data only through angular runs, so this
  is a factor of eight left on the table if those are skipped.
- Why the FOM overpredicts: the plate formula itself is 0.70-1.0 times
  C/L0^2 for L0 = 5-50, but it relies on grazing chords up to c L0 / L. For
  L0 = 31, c = 0.3 um the chord would have to exceed the face diagonal below
  L = 4.65, and those particles carry 61 % of M2. A 1.41 um cell keeps only
  0.24-0.47 of the plate rate at c = 0.3 um, and 0.03-0.25 at 1 um.
- Effective constant C_eff = R L25^2 / sigma from IRPP: 18-119 for
  g1 = 1.5, 6-138 for g1 = 2.0 and 1-156 for g1 = 2.5 across L25 = 2.7-51 and
  depth 0.1-1 um, never reaching 200. It drops with depth everywhere and,
  for the steeper spectra, with L25, since less of M2 sits near the knee. C is
  a property of spectrum and cell shape, not a constant.

## Run

    pip install numpy scipy pytest
    python3 study.py        # about 15 s
    python3 -m pytest -q    # 16 tests

## Files

- `seu_rate.py` - box covariogram chord law, model LET spectrum, RPP/IRPP
  rates, plate formula, Monte Carlo
- `study.py` - verification and the study above
- `test_seu_rate.py` - identities, closed forms, Monte Carlo, limits
