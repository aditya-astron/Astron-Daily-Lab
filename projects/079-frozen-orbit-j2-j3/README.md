# 079 - Frozen-Orbit Eccentricity under J2 and J3

**Domain:** Orbital mechanics  **Language:** Python (numpy, scipy)

## Problem

An Earth-observation satellite in a 700 km sun-synchronous orbit wants the
same altitude every time it passes a given latitude, so that imaging scale
and altimetry references repeat. A "circular" orbit does not give that:
Earth's odd zonal J3 pumps the eccentricity, and J2 turns the argument of
perigee, so the eccentricity vector circles slowly. The questions:

- Where is the frozen point (e, w) for which the mean eccentricity vector
  stays fixed, and how well does first-order theory place it?
- Does it hold in a Cartesian J2+J3 propagation, and what does a circular
  injection cost in altitude repeatability?
- What injection accuracy and correction delta-v does freezing need?

## Approach and equations

**Mean model.** The J2 and J3 disturbing function averaged over the mean
anomaly, exact in e (s = sin i, eta^2 = 1 - e^2):

    R2 = (mu J2 Re^2 / a^3) (1/2 - 3/4 s^2) eta^-3
    R3 = (3/2) (mu J3 Re^3 / a^4) s (1 - 5/4 s^2) e sin(w) eta^-5

Lagrange's equations are rewritten in the nonsingular vector
xi = e cos w, zeta = e sin w so they stay finite at e = 0:

    dxi/dt   = -eta R_zeta/(n a^2) + zeta cot(i) R_i/(n a^2 eta)
    dzeta/dt =  eta R_xi  /(n a^2) - xi   cot(i) R_i/(n a^2 eta)

Setting xi = 0 and dxi/dt = 0 gives, to first order in e,

    e_f = -(J3 / 2 J2) (Re / a) sin i,   w = 90 deg

and the vector circulates about it at the J2 apsidal rate
dw/dt = (3/4) n J2 (Re/a)^2 (4 - 5 sin^2 i) / eta^4. The exact-in-e root is
found by Brent's method.

**Truth model.** Two-body + J2 + J3 point acceleration in Cartesian
coordinates, DOP853 at rtol 1e-11. Mean elements are the time average of
the osculating (a, xi, zeta, i) over each node-to-node revolution, which
removes the short-period J2 terms (frequencies u, 2u, 3u) without a
Brouwer transformation. The initial osculating state is iterated until its
first-revolution average equals the requested mean state (3 iterations);
setting osculating = mean would start the run ~5e-4 off in e, half the
size of e_f itself.

**Correction burn.** A tangential impulse dv at argument of latitude u
moves the e-vector by 2 (dv/v)(cos u, sin u) and a by 2 a dv/v. A pair,
+dv at the northern apex and -dv half a rev later, shifts zeta by 4 dv/v
with no net change in a: total v de / 2.

## Results (700 km SSO, i = 98.188 deg)

- **Frozen point.** e_f = 1.04327e-3 at w = 90 deg; the exact root sits
  5e-6 (relative) above first order. Across 400-1200 km SSOs e_f runs from
  1.09e-3 to 0.97e-3, but 2 a e_f stays at 14.7-14.8 km, because e_f a
  depends only on Re, J3/J2 and sin i.
- **Inclination.** e_f follows sin i, and the exact root stays within 1e-5
  of first order except within about a degree of the critical
  inclination, where the J2 term that fixes e_f vanishes and the
  circulation period runs into decades.
- **Truth, frozen start.** Over one 115.8-day apsidal period (1685 revs)
  the rev-averaged e-vector stays within 8.6e-8 of e_f (0.008 %), and the
  radius at the northern apex repeats to 0.6 m.
- **Truth, circular start.** The averaged e-vector traces a circle centred
  0.004 % from the mean-theory frozen point, with radius e_f to 0.016 % and
  period 115.817 d against 115.778 d (+0.033 %, consistent with the J2^2
  apsidal terms the first-order mean model leaves out). The apex radius
  swings 14.78 km, matching 2 a e_f = 14.77 km. Mean-model and truth
  trajectories differ by at most 3.9e-6 in e, mostly that phase drift.
- **Tolerance.** Any e-vector error de circles the frozen point, so the
  apex altitude swings 2 a de: a 1 km repeatability budget needs
  de < 7.1e-5 at injection.
- **Correction.** Moving a circular injection onto the frozen point takes
  2 x 1.957 m/s. After the burns the averaged vector is 5.8e-7 from e_f and
  the apex swing drops from 14.77 km to 8 m.

Not modelled: J5 and higher odd zonals (an operational frozen orbit is
computed with them), drag, and solar radiation pressure.

## Run

    pip install numpy scipy pytest
    python study.py        # about 30 s, three 116-day propagations
    python -m pytest -q    # 7 tests

The tests check the acceleration against the gradient of the potential
(J2 and J3 separately), the closed-form averaged potential against
4096-point mean-anomaly quadrature, the partials against finite
differences, the rates against the textbook J2 apsidal and nodal rates and
the J3 de/dt, the 700 km frozen e against a hand value, element/state round
trips, and a 10-day truth run for both the frozen hold and the circulation
rate.

## Sample output

See [sample_output.txt](sample_output.txt). Excerpt:

    Design point: h = 700 km, a = 7078.137 km, i = 98.1880 deg
      frozen e first order  1.043260069e-03
      frozen e exact        1.043265467e-03   (w = 90 deg)
      apsidal period        115.778 d

    Cartesian J2+J3 truth, one apsidal period, rev-averaged elements
      frozen start (3 start iterations, 1685 revs)
        max |e_vec - e_f|        8.619e-08  (0.0083 % of e_f)
        apex radius swing        0.61 m
      circular start (mean e = 0, 3 start iterations)
        centre vs mean theory    -0.0042 %
        circulation period       115.817 d vs 115.778 d mean theory (+0.033 %)
        apex radius swing        14.775 km  (2 a e_f = 14.769 km)
