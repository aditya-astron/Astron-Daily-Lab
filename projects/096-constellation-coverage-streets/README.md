# 096 - Continuous Global Coverage: Polar Streets vs Walker Delta Patterns

## Problem

How few satellites in circular orbits give continuous single coverage of the
whole Earth above a minimum elevation, and how should they be arranged? Two
classical answers are compared and checked with an exact coverage engine:

- near-polar "streets of coverage" (Rider, Adams), the Iridium layout
- Walker delta patterns T/P/F at an optimised inclination

Goals: reproduce Iridium's plane spacing and seam from first principles,
find out whether Rider's closed form is exact or conservative, size minimum
LEO polar constellations, rebuild Walker's table of best patterns for
T = 5..15, and compare satellite counts across altitude.

## Approach and equations

**Cap half-angle.** A satellite at altitude h covers the Earth central angle

    theta = arccos(Re cos(eps) / (Re + h)) - eps

above elevation eps. Global single coverage is geometric: every point on the
sphere must lie within theta of some sub-satellite point at every instant.
Earth rotation does not enter, because the whole sphere is required.

**Exact coverage radius.** The worst point at time t is the centre of the
largest empty spherical cap, a vertex of the spherical Voronoi diagram of
the satellite unit vectors. That diagram is dual to their convex hull: each
facet n.x = d bounds an empty cap of radius arccos(d) centred on n, so

    R(t) = max over hull facets of arccos(d)

with no ground grid. A second engine enumerates every satellite triple and
keeps the empty caps (vectorised over time; used for the Walker search). The
design figure is max R(t) over one repeat interval (2 pi / S of argument of
latitude), found by dense sampling plus bounded refinement. Both engines are
exact while R < 90 deg; if all satellites fit in one hemisphere they return
a value between 90 deg and the true R.

**Streets of coverage.** s equally spaced satellites in one plane
continuously cover a band of half-width c:

    cos(theta) = cos(c) cos(pi / s)

Co-rotating neighbouring planes phased by pi/s can sit theta + c apart; the
counter-rotating seam can only be 2c wide. p planes close the sphere when

    (p - 1)(theta + c) + 2c >= pi

**Walker delta T/P/F.** Plane j has RAAN 2 pi j/P; satellite k in it has
argument of latitude 2 pi k/S + 2 pi F j/T, S = T/P. For each T every P | T
(P >= 2) and F = 0..P-1 is searched; the inclination minimising max_t R(t)
comes from a 2 deg grid plus bounded refinement.

## Results

- **Iridium.** At 780 km and 8.2 deg: theta = 19.925 deg, c = 11.527 deg,
  co-rotating spacing 31.45 deg (flown 31.6) and seam 22.74 deg (flown about
  22). The flown 31.6 deg geometry has a worst radius of 19.978 deg, so it
  is continuous down to an 8.13 deg mask (8.11 deg at the real 86.4 deg
  inclination) rather than 8.2 deg.
- **Rider is exact.** For six optimal polar designs the hull engine matches
  the closed-form theta to within 1e-13 deg; the bound is tight, not
  conservative. Spreading planes evenly over 180 deg costs 1.1-2.2 deg of
  cap angle, and dropping the pi/s phase offset costs 1.2-3.8 deg.
- **LEO at 10 deg mask:** 135 satellites at 500 km, 77 at 800 km, 60 at
  1000 km, 40 at 1500 km.
- **Walker table.** The search reproduces Walker's RAE TR 82116 table for 10
  of 11 values of T to the 0.1 deg it is printed to (e.g. 5/5/1 at 43.66 deg
  needing 69.15 deg). For T = 10 it finds 10/10/7 at 47.9 deg needing 51.53
  deg, better than the listed 10/5/2 (52.23 deg at 57.1 deg, also
  reproduced). A 2-million-point grid at the worst instant confirms 51.51
  deg, within grid spacing. Note that 12 satellites (47.90) do worse than
  11 (47.61).
- **Walker vs polar.** Above about 5000 km Walker needs no more satellites
  than polar streets: 13 vs 15 at 5000 km, 8 vs 10 at 10 000 km, 5 vs 6
  above 26 997 km, the lowest altitude at which five satellites work.

Not modelled: J2 (equal-inclination planes precess together, so both
pattern types keep their shape), eccentricity, multiple-fold coverage.

## How to run

    python3 study.py            # about 1 minute (Walker search ~50 s)
    python3 -m pytest -q        # 10 tests

Needs numpy and scipy (and pytest for the tests).

Tests cover the cap-angle formulas, regular tetrahedron, octahedron and
icosahedron (70.53, 54.74, 37.38 deg) on both engines, hull vs triples vs a
400 000-point grid on random sets, the hemisphere bound, Iridium's street
geometry, Rider's exactness and phasing, and Walker 5/5/1 and 10/5/2
against the published values.

## Sample output (abridged; full run in sample_output.txt)

    B. Rider closed form vs exact worst-case radius (polar, 90 deg)
        p   s   theta_Rider   R_exact      diff     spread-even  in-phase
        3   7     36.45046    36.45046    2.5e-14      38.267     39.890
        6  11     19.90688    19.90688    4.1e-14      22.059     22.528
       12  24      9.48388     9.48388    8.9e-14      10.580     10.699

    D. Walker delta single global coverage, all T/P/F, inclination optimised
       T   best      R_max [deg]  i [deg]  | Walker 82116: pattern  R    i
        5  5/5/1       69.152    43.66  |     5/5/1   69.2  43.7
        9  9/9/7       54.808    70.30  |     9/9/7   54.8  70.5
       10  10/10/7     51.535    47.93  |    10/5/2   52.2  57.1
       11  11/11/4     47.611    53.79  |   11/11/4   47.6  53.8
       12  12/3/1      47.899    50.73  |    12/3/1   47.9  50.7

    E. Fewest satellites for continuous global coverage, 10 deg mask
       h [km]   theta [deg]   Walker (T<=15)   polar p x s
         5000      46.493        13/13/5       15 = 3 x 5
        10000      57.449          8/8/6       10 = 2 x 5
        35786      71.433          5/5/1        6 = 2 x 3

## References

- L. Rider, "Analytic design of satellite constellations for zonal earth
  coverage using inclined circular orbits", J. Astronaut. Sci. 34 (1986);
  W. S. Adams and L. Rider, "Circular polar constellations providing
  continuous single or multiple coverage above a specified latitude",
  J. Astronaut. Sci. 35 (1987).
- J. G. Walker, "Coverage predictions and selection criteria for satellite
  constellations", RAE Technical Report 82116 (1982), Table 10.
