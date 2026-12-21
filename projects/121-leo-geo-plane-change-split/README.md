# 121 - Optimal plane-change split for LEO to GEO transfers

A satellite parked in a 300 km circular orbit at the launch site's latitude
has to reach an equatorial GEO. The textbook answer does the whole plane
change at apogee, where the vehicle is slowest. How much is saved by
splitting it optimally between the two burns, and above what inclination
does a three-impulse supersynchronous transfer (apogee above GEO, plane
change done far out) win, given that coplanar bi-elliptic transfers never
pay off at the LEO/GEO radius ratio of 6.3?

## Approach

All burns are impulsive and on the line of nodes. A burn that changes the
speed from `va` to `vb` and turns the plane by `theta` costs

    dv = sqrt(va^2 + vb^2 - 2 va vb cos theta)

- **Two-impulse:** `dv(v1, vp, a1) + dv(va, v2, di - a1)`, minimised over
  `a1`. At the optimum
  `v1 vp sin a1 / dv1 = va v2 sin a2 / dv2`.
- **Three-impulse:** raise apoapsis to `rb`, raise periapsis to `r2` at
  `rb`, circularise at `r2` (a retro burn), angles `a1 + a2 + a3 = di`,
  minimised over the angles (SLSQP) and over `rb` (dense log scan plus
  bounded refinement, because the cost is not monotone in `rb`).
  As `rb -> inf` the total tends to `(sqrt2 - 1)(v1 + v2)` for any `di`.
- **Crossovers:** coplanar bi-elliptic ratios (rb -> inf tie and "any rb
  wins"), the inclination where the slope of the best cost at `rb = r2+`
  turns negative, and the inclination where the `rb -> inf` limit ties the
  best two-impulse transfer.
- **3D flight check** (`propagate.py`): the start orbit is built in 3D,
  every burn replaces the velocity by the analytic post-burn vector, `|dv|`
  is measured from the vector difference, and two-body motion is integrated
  with DOP853 to the next node. The final orbit's a, e and i are recovered
  from the state.

## Results (300 km LEO)

| Site (di) | All at apogee | Optimal split | Perigee share | Best with rb <= 100 Mm |
|---|---|---|---|---|
| Kourou 5.2 deg | 3.9064 km/s | 3.9051 | 0.49 deg | same (Hohmann) |
| Canaveral 28.5 deg | 4.2560 | 4.2313 | 2.20 deg | same (Hohmann) |
| Baikonur 45.6 deg | 4.6887 | 4.6513 | 2.76 deg | 4.5649, 43 h |
| Plesetsk 62.8 deg | 5.1679 | 5.1277 | 2.90 deg | 4.7708, 43 h |

- The optimal split saves 25-40 m/s once di is above ~25 deg, and the
  perigee share stays small (under 3 deg) because the vehicle is fast there.
- The supersynchronous transfer wins above **38.06 deg** whatever the
  apogee cap: that is where the cost slope at `rb = r2` goes negative, so a
  slightly supersynchronous apogee already helps. The `rb -> inf` limit
  (4.4737 km/s) only ties two-impulse at 38.80 deg. This is the reverse of
  the coplanar case, where the infinite-apoapsis tie (11.94) comes before
  the local criterion (15.58); between 38.06 and 38.80 deg the best
  transfer has a modest apogee (43.8 Mm at 38.5 deg).
- For Canaveral every supersynchronous apogee costs extra: +41 m/s at
  50 Mm, +130 m/s at 80 Mm. Commercial supersynchronous GTOs pay off for
  launchers because the launcher, not the satellite, flies the first burn,
  which this all-satellite budget does not model.
- 3D flights reproduce the analytic dv to 1e-11 km/s and land on GEO with
  e < 1e-10 and i = 0.

## Verification

`test_transfer.py`: Hohmann against a hand calculation (3.8926 km/s);
bi-elliptic crossovers 11.938765 and 15.58172; apogee-only plane change
by hand (1.8302 km/s); two-impulse optimum stationary and no worse than a
20001-point grid, with the classic 2.20 deg perigee share; three-impulse
equal to two-impulse at `rb = r2`, approaching `(sqrt2 - 1)(v1 + v2)` at
`rb = 1e9 km`, and matching a brute-force angle grid; slope crossover
insensitive to the finite-difference step; two- and three-impulse 3D
flights.

## Run

    pip install numpy scipy pytest
    python3 study.py        # about 15 s
    python3 -m pytest -q

`sample_output.txt` holds the output of `study.py`.
