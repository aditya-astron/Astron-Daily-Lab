# 094 - Horizon-Based Optical Navigation: Non-Iterative Ellipsoid Limb Fit

## Problem

A spacecraft between GEO and the Moon can find its position from a single
image of Earth. The lit limb fixes the direction to Earth's centre, and the
apparent size of the limb gives the range. The camera attitude comes from the
star tracker. The goals:

- recover the camera-to-Earth-centre vector from limb pixels with the
  WGS84 ellipsoid, without iteration or an initial guess
- predict the position covariance from pixel noise and check it by Monte
  Carlo
- find how range and lateral accuracy depend on distance and on how much of
  the limb is lit
- measure how much error you get by treating Earth as a sphere

Camera: 1024 x 1024 px, 20 deg field of view (f = 2903.7 px), 0.25 px edge
noise, one limb sample per pixel of lit arc.

## Approach and equations

**Whitening.** In planet-fixed coordinates the surface is x^T D^2 x = 1 with
D = diag(1/a, 1/b, 1/c). With the planet-to-camera DCM T, the matrix
U = D T^T maps camera-frame vectors into a space where the planet is the
unit sphere (U^T U = A_C, the camera-frame shape matrix). Christian and
Robinson use the Cholesky factor of A_C. Any square root works,
because the orthogonal factor between them cancels. A test checks this.

**Tangent cone.** Seen from r' (the planet centre relative to the camera,
whitened), every horizon line of sight s' makes the same angle with r':

    s'_hat . r' = sqrt(r'^T r' - 1)

With n = r' / sqrt(r'^T r' - 1) each limb pixel gives one linear equation,
s'_hat . n = 1. Stack them as H n = 1 and solve by least squares. Then

    r' = n / sqrt(n^T n - 1),      r_C = U^-1 r'

**Covariance.** At the noise-free solution a pixel shift d(uv_i) changes the
residual by g_i^T d(uv_i), where g_i = (d s'_hat_i / d uv)^T n. So

    P_n = sigma^2 (H^T H)^-1 [sum |g_i|^2 h_i h_i^T] (H^T H)^-1
    dr'/dn = k I - k^3 n n^T,  k = (n^T n - 1)^-1/2,    P_r = U^-1 J P_n J^T U^-T

**Hand check (sphere, full limb).** With N evenly spaced points, least
squares becomes an equal-weight circle fit. The cone half-angle theta then
has variance sigma^2/N and each centre axis has variance 2 sigma^2/N. Since
rho = R / sin(theta),

    sigma_range   = (rho^2 cos(theta) / R) sigma_ang / sqrt(N)
    sigma_lateral = rho sigma_ang sqrt(2/N),   sigma_ang = cos^2(theta) sigma_px / f

**Hand check (sphere bias, polar view).** Seen along the pole from a distance
d, the WGS84 limb is a circle with tan(theta) = a / sqrt(d^2 - c^2). A sphere
of radius R gives the same cone at rho = (R/a) sqrt(d^2 - c^2 + a^2).

Limb points are generated exactly: they lie on the tangency circle of the
unit sphere in whitened space and are mapped back. The tests confirm that the
points lie on the surface and that each line of sight is tangent to it.

## How to run

    python3 study.py            # about 3 s
    python3 -m pytest -q        # 16 tests

Needs numpy (and pytest for the tests).

## Sample output (abridged; full run in sample_output.txt)

    1. Noise-free recovery: |r err| 1.1e-9 km at GEO, 2.1e-7 km at 384 400 km
       (relative 3e-14 to 9e-13), full limb down to a 60 deg arc

    2. Linearised vs Monte Carlo, 4000 trials (km)
       case                       N   sig_rng lin  sig_rng MC   sig_lat lin  sig_lat MC   NEES
       GEO, full limb            2789       0.440       0.443       0.0950      0.0941   2.979
       100 Mm, full limb         1165       3.937       3.893       0.3553      0.3584   3.017
       100 Mm, 120 deg arc        388      37.747      38.146       2.1071      2.1515   3.017
       lunar dist, full limb      302     114.922     111.764       2.6926      2.6906   2.952
       lunar dist, 90 deg arc      76    2290.575    2307.597      30.4141     33.3836   3.234

    2b. Sphere, full limb: closed form = linearised to 4 digits
       (0.439 / 3.935 / 114.859 km range), MC range bias -0.008 / -0.141 / -10.3 km

    3. Range / lateral 1-sigma (km) vs lit arc
       range km        360          120           60            30
          42164   0.44/0.095   4.23/0.565  25.55/2.918  146.82/16.099
         384400 114.92/2.693 1082.3/15.73 6463.6/80.22 35881/427.1

    4. Spherical-Earth bias at 42 164 km: +21.9 km (equator view),
       -43.9 km (polar view) against 0.44 km noise; -429 km at lunar distance

## Findings

- The solver recovers the ellipsoid centre to round-off (relative 1e-13)
  at every geometry tested. It needs no iteration and no initial guess.
- The linearised covariance matches Monte Carlo: NEES 2.95-3.02 for every
  arc of 120 deg or more. For the 76-point 90 deg arc at lunar distance it
  rises to 3.23 and the lateral spread is 10 % above prediction. That is
  where the n -> r' map becomes noticeably nonlinear. The same nonlinearity
  gives a -10 km range bias (0.09 sigma) at lunar distance with a full limb.
- Range error grows roughly as rho^2. It also explodes as the lit arc
  shrinks: going from a full limb to a 30 deg crescent costs about 330x in
  range at GEO. A thin crescent constrains the curvature, and the curvature
  is what carries the range. Lateral error is 5x smaller than range error at
  GEO and 40-80x smaller at lunar distance, so far out a horizon fix is
  mainly a direction fix with a coarse range.
- Treating Earth as a sphere costs up to 44 km at GEO, up to 100x the
  noise floor. The sign of the error flips between equatorial and polar views. The
  polar-view error matches the hand formula (-43.89 km). With the ellipsoid
  model this error goes away at no extra cost.

Reference: J. A. Christian and S. B. Robinson, "Noniterative Horizon-Based
Optical Navigation by Cholesky Factorization", Journal of Guidance,
Control, and Dynamics.
