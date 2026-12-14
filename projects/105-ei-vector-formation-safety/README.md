# 105 - E/I-Vector Separation for Passively Safe Formation Flying under J2

**Domain:** Orbital mechanics

## Problem

Two satellites fly a few hundred metres apart in a 700 km sun-synchronous
orbit. Along-track position is the part you cannot trust: differential drag,
a missed burn or a safe-mode thruster pulse can slide the deputy along the
velocity vector in a few orbits. A formation is passively safe if the deputy
never crosses the chief's along-track line in the radial/cross-track (RN)
plane, whatever the along-track offset does.

Questions:

1. What RN clearance does a given pair of relative eccentricity and
   inclination vectors guarantee, and is the closed form right?
2. Does it survive real (nonlinear) two-body motion?
3. J2 rotates the relative eccentricity vector. Starting from 300 m of
   clearance, how long until it falls below 100 m, and how much does
   pre-rotating the eccentricity vector buy?

## Approach

Quasi-nonsingular relative orbital elements (D'Amico 2010), chief `c`,
deputy `d`, `u = omega + M`:

    da = (a_d - a_c)/a_c          dl = du + dOmega cos i
    de = e_d(cos w_d, sin w_d) - e_c(cos w_c, sin w_c)
    di = (di, dOmega sin i)

First-order RTN motion for a near-circular chief:

    R/a = da - dex cos u - dey sin u
    T/a = dl + 2 dex sin u - 2 dey cos u
    N/a = dix sin u - diy cos u

With `da = 0` the RN path is an ellipse whose closest approach to the chief is

    d_min = sqrt(2) a |de . di| / sqrt(de^2 + di^2 + |de + di||de - di|)

For equal lengths `|de| = |di| = d` at angle `D` this reduces to
`d_min = a d sqrt(1 - |sin D|)`: full clearance when parallel, zero when
perpendicular.

Under J2 `de` rotates at the apsidal rate
`w_dot = 0.75 n J2 (Re/a)^2 (5 cos^2 i - 1)` (-3.11 deg/day here) while `di`
stays fixed if the inclination offset is put entirely in RAAN (`dix = 0`,
no differential nodal drift). The time to a clearance floor is therefore
`D_max / |w_dot|` with `sin D_max = 1 - (d_req / a d)^2`. Starting `de`
ahead of `di` by `D_max` lets J2 sweep it through parallel and doubles the
interval between re-phasing burns.

Verification:

- Closed form vs brute-force search of the linear ellipse (2e-7 m).
- Closed form vs exact Kepler motion of both spacecraft (< 0.13 m at 300 m).
- 45 days of point-mass + J2 numerical propagation (DOP853, rtol 1e-12) of
  chief and deputy, per-orbit RN minimum against the analytic prediction.
  Osculating `da = 0` is not mean `da = 0` under J2, so the deputy would
  drift 10 km along-track; `da` is trimmed (-1.5 m) from a one-day run to
  remove the secular drift before the long propagation.

## Results

| | parallel start | pre-rotated 62.7 deg |
|---|---|---|
| measured `de` rotation | -3.094 deg/day (theory -3.109) | -3.095 deg/day |
| RN minimum vs prediction, 45 days | max error 2.2 m | max error 1.7 m |
| first orbit below 100 m | day 20.3 (predicted 20.2) | day 40.5 (predicted 40.4) |

The 0.5 % rate difference is the osculating vs mean semi-major axis in the
J2 rate; differential `diy` drift stays below 2.3 m over 45 days.

## Run

    pip install numpy scipy pytest
    python3 study.py          # ~20 s
    python3 -m pytest -q      # 7 tests

Files: `formation.py` (ROE maps, closed form, Kepler and J2 truth models),
`study.py`, `test_formation.py`, `sample_output.txt`.

## Sample output (excerpt)

    2. Closed form vs exact two-body motion (one orbit, 7200 samples)
       angle   closed [m]   Kepler [m]   error
           0     300.000     299.876   -0.124 m
          60     109.808     109.788   -0.020 m
          90       0.000       0.028   +0.028 m

    parallel: measured de rotation -3.0943 deg/day (-0.48 %)
      per-orbit RN minimum vs prediction: max |error| 2.24 m
      first orbit below 100 m: day 20.34
      day   RN min [m]   predicted [m]
        0.0      300.4        299.7
       20.0      103.1        102.0
       30.0       10.8         12.2
       44.0      167.4        168.5

Assumptions: near-circular chief, no differential drag or SRP, J2 only.
Reference: S. D'Amico and O. Montenbruck, "Proximity Operations of
Formation-Flying Spacecraft Using an Eccentricity/Inclination Vector
Separation", JGCD 29(3), 2006.
