# 138 - Powered gravity assist: v-infinity matching and burn placement

## Problem

The heliocentric legs on either side of a planetary flyby fix the incoming
and outgoing hyperbolic excess vectors. The flyby must rotate `v_inf_in` onto
`v_inf_out` and usually change its magnitude too. Two questions:

1. If the required turn is reachable, what periapsis radius and periapsis
   burn do the job, where is the B-plane aim point, and does an integrated
   trajectory really leave along the target vector?
2. If the turn needs a periapsis below the safe floor (here a 60 deg turn
   at Mars with v_inf = 5 km/s, which would need a periapsis 1683 km below
   the surface), the periapsis is pinned at the floor and the shortfall
   costs delta-v. Is a burn near the planet worth anything, or should the
   correction happen at the edge of the sphere of influence?

## Approach

`flyby.py`, units km, s, km/s.

- **Turn of a periapsis-burn flyby.** Each leg has `e = 1 + rp v_inf^2 / mu`
  and its asymptote sits `asin(1/e)` from the periapsis normal, so with a
  tangential burn at a shared periapsis

      delta(rp) = asin(1/e_in) + asin(1/e_out)

  which falls monotonically from 180 deg to 0, so `brentq` (in log rp) has one
  root. The burn is `sqrt(v_out^2 + 2mu/rp) - sqrt(v_in^2 + 2mu/rp)`.
- **Geometry.** The orbit normal is `v_in x v_out`. The periapsis direction is
  the incoming asymptote rotated back by `beta = acos(1/e)`,
  `P = cos(beta) S - sin(beta) (h x S)`. B-plane: `|B| = (mu/v^2) sqrt(e^2-1)`,
  `B_hat = S x h_hat`, `T = S x k`, `R = S x T`.
- **Excess vector from any state** (used for every check):
  `v_inf = (mu/h) [-sqrt(1 - 1/e^2) P + (e - 1/e) Q]` with `P` along the
  eccentricity vector.
- **Single impulse anywhere.** At a point on the incoming hyperbola, energy
  fixes the post-burn speed `sqrt(v_out^2 + 2mu/r)`, so only the flight
  direction is free and the asymptote direction is one scalar condition.
  Scan direction for sign changes, refine with `brentq`, keep the root closest
  to the current velocity. Generally two hyperbolas through a point share an
  outgoing asymptote, like the two Lambert branches. A root is rejected if the
  craft is still inbound and the new periapsis dips below the floor,
  otherwise a pre-periapsis burn would buy the turn by aiming lower. Scan true
  anomaly over the SOI and polish the best point.
- **Strategies with the floor active.**
  A: unpowered at the floor, then the vector difference at the SOI.
  B: best single impulse anywhere inside the SOI.
  C: tangential periapsis burn (changes `|v_inf|` and therefore the outgoing
  bend), then a law-of-cosines correction far out; minimise `|dv1| + dv2`.
  The lone periapsis burn is also reported without the floor, to show the
  periapsis it actually produces.
- **Integration check.** Two-body DOP853 (rtol 1e-12) from the periapsis or
  burn point back and forward to the SOI.

## Results

**Venus, 3-D, 42 deg turn, 5.675 to 6.200 km/s.** Periapsis 16 554.106 km
(10 502 km altitude), burn 360.8 m/s against 524.6 m/s for the same speed
change in deep space (Oberth). Hand check: `e_in = 1 + 16554.1 * 5.6754^2 /
324858.6 = 2.6414`, `v_p = sqrt(32.21 + 39.25) = 8.4533` km/s. The integrated
trajectory arrives and leaves on the target vectors to 1e-8 m/s. At the SOI
the raw velocity is still 84.5 m/s off `v_inf`, which is the size of the
patched-conic approximation itself.

**Mars, 60 deg turn, floor 200 km** (unpowered limit 37.648 deg; by hand
`e = 1 + 3596.19 * 25 / 42828.4 = 3.0992`, `2 asin(1/e) = 37.65 deg`):

| \|v_out\| | A far-field | B best 1-burn | where | C peri + far | lone peri burn -> rp |
|---|---|---|---|---|---|
| 3.5 | 2.209 | **1.356** | just past periapsis | 1.688 | 1.307 -> 3549 km |
| 4.0 | 2.001 | **1.500** | just past periapsis | 1.783 | 1.426 -> 3505 km |
| 4.5 | 1.906 | **1.744** | just past periapsis | 1.868 | 1.662 -> 3456 km |
| 5.2 | **1.987** | 1.990 | at the SOI | 1.987 (dv1 = 0) | 2.115 -> 3387 km |
| 7.0 | 3.043 | 3.043 | near the SOI | 3.043 (dv1 = 0) | 3.554 -> 3228 km |

- When the flyby also has to **slow down**, burn just after periapsis.
  Retrograde thrust there lowers the outgoing excess speed while the craft
  is deep in the well, which bends the outgoing leg harder, and the floor is
  held exactly (post-burn periapsis 3596.190 km). That saves 9-39 % over
  correcting at the SOI.
- When it has to **speed up** or keep its speed, burning near the planet
  helps nothing: faster outgoing legs bend less, so the extra turn has to be
  bought far out. B lands at the SOI and comes out a few m/s worse than A
  only because the SOI is not at infinity. C picks `dv1 = 0`.
- A single burn exactly at periapsis always needs an inward radial kick here
  and drops the periapsis 50-370 km below the floor. Infeasible.

## Run

    pip install numpy scipy pytest
    python3 study.py        # about 30 s
    python3 -m pytest -q    # 10 tests

Tests: hand-calculated Mars turn limit; the symmetric closed form
`rp = mu/v^2 (1/sin(delta/2) - 1)` with zero burn; energy and turn of the
powered solution; asymptote formula constant along the orbit; integrated
asymptotes at the SOI to 1e-9 km/s; `|B| = h / v_inf`; the general impulse
solver reproducing the tangential periapsis burn; the two-impulse optimum
against a 400 001-point brute force; strategy ordering for the slow-down
case; and integration of the best single-burn trajectory showing it never
goes below the floor.

## Sample output

See `sample_output.txt`.
