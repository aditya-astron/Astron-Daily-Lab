# 095 - Eclipse event location with Dormand-Prince 5(4) and dense output

**Problem.** Power and thermal timelines need the instants a spacecraft enters
and leaves the penumbra and umbra, to well under a second, over days to a year
of propagation. The usual shortcuts are to sample the trajectory at a fixed
output step and interpolate the shadow function, or to check its sign at the
end of each integrator step. How accurate is each, what does it cost, and when
does a shadow pass get missed altogether?

## Approach

**Integrator.** Dormand-Prince 5(4) written from the tableau (FSAL, local
extrapolation, scaled RMS error norm, step factor 0.9 err^-1/5 clamped to
[0.2, 10]). Hairer's continuous extension gives the state anywhere in an
accepted step for no extra right-hand-side calls:

    y(t0 + th h) = r1 + th (r2 + (1-th) (r3 + th (r4 + (1-th) r5)))
    r1 = y0, r2 = y1 - y0, r3 = h k1 - r2, r4 = r2 - h k7 - r3,
    r5 = h sum d_i k_i            (d from DOPRI5/CONTD5)

**Event locator.** Each accepted step is probed at `samples` equally spaced
points on the interpolant; every sign change between neighbouring probes is
refined with Brent's method on the interpolant. `samples = 1` is the plain
end-of-step sign check.

**Shadow functions** (negative = in shadow), all continuous in time:

    cylinder:  g = sqrt(|r|^2 - (r.s)^2) - Re  on the night side, |r| - Re on the day side
    cones:     theta = angle(-r, r_sun - r),  a_e = asin(Re/|r|),  a_s = asin(Rs/|r_sun - r|)
               penumbra g = theta - (a_e + a_s),  umbra g = theta - (a_e - a_s)

plus the visible fraction of the solar disc from the two-disc overlap area.
The Sun comes from the Astronomical Almanac low-precision formula; dynamics
are two-body plus J2. Earth is a sphere of the equatorial radius for shadow
purposes.

## Verification (`make test`)

| Check | Result |
|---|---|
| Butcher row sums, sum b = 1, sum e = sum d = 0 | 2e-16 |
| fixed-step global order, e = 0.3 orbit, h = T/200..T/800 | error ratios 35.5x, 5.15 per halving |
| dense output local order, one step from an exact state | 5.0 (2.4e-4 -> 7.5e-6 -> 2.3e-7 km) |
| dense output at th = 1 equals y1 | exact |
| adaptive, 10 periods, rtol 1e-12, vs exact Kepler | 8.3 mm |
| cylinder events vs closed form alpha = acos(sqrt(1 - (Re/r)^2) / cos beta), beta 0/30/60/66 deg | 6.8e-8 s |
| conical events vs Brent on the exact circular trajectory | 5.5e-9 s |
| penumbra outside cylinder outside umbra; Sun fraction 1/0 on the cones, monotone between | yes |
| 20 s grazing shadow with a 55.7 s mean step: end check / 8 probes | 0 / 2 events, duration to 4e-4 s |
| Sun declination at the 2026 March equinox / June solstice; distance at perihelion | 0.002 deg / 0.0009 deg / 1.2e-5 AU |
| J2 node rate at the 700 km SSO inclination vs secular theory | 0.44 % (osculating vs mean a) |

## Results (`make run`, about 2 s, full output in `sample_output.txt`)

**Accuracy and cost** (550 km circular, beta 20 deg, four cone crossings):

| Locator | max event-time error | RHS calls/orbit |
|---|---|---|
| exact samples every 60 s, linear g | 3.2e-2 s | - |
| exact samples every 10 s, linear g | 6.5e-4 s | - |
| exact samples every 1 s, linear g | 8.4e-6 s | - |
| DOPRI5 rtol 1e-8, dense + Brent | 9.4e-5 s | 475 |
| DOPRI5 rtol 1e-10, dense + Brent | 6.1e-7 s | 1135 |
| DOPRI5 rtol 1e-12, dense + Brent | 4.9e-9 s | 2821 |

Linear interpolation of g is second order in the sample spacing; to match the
rtol 1e-10 dense-output result a fixed-output propagator would need sub-second
output. Once the locator is the interpolant, the timing error just tracks the
trajectory error. The penumbra ramp is 9.15 s each way at this altitude.

**Missed shadows.** At rtol 1e-9 the mean step at 550 km is 55.7 s. Sweeping
beta towards the critical asin(Re/r) = 67.016 deg, the end-of-step check finds
shadows of 600-60 s and misses those of 30, 10 and 2 s; four dense probes per
step find all of them. Timing error grows as the pass grazes (8e-6 s at 600 s,
4e-3 s at 2 s) because dg/dt goes to zero at tangency.

**550 km, 10:30 LTDN SSO, 2026-12-11.** Beta 23.6 deg; 14 eclipses, umbra
2058.4 falling to 2057.8 s through the day, 9.6 s penumbra ramps. The
closed-form cylinder gives 2065.2 s, between umbra and penumbra as it should.

**700 km dawn-dusk SSO, 2026.** One eclipse season, penumbra from 8 May to 4
August, umbra from 10 May to 2 August, longest umbra 1110.8 s (18.5 min) at the
June solstice. 1293 penumbra and 1236 umbra passes; the end-of-step check
happened to find all of them this year, although the shortest umbra pass
(13.4 s) is well under the 31.9 s mean step, so that is luck and not a margin.
The osculating initial semi-major axis drifts LTAN by +6.4 min over the year.

## Run

    make test    # verification
    make run     # study

Requires a C++17 compiler; no external libraries.

## Sample output (excerpt)

    B. Grazing shadows near the critical beta = asin(Re/r) = 67.0159 deg (550 km)
         beta deg     shadow s   mean h s  found 1 probe  found 4 probe    dur err s
          67.0028         60.0       55.7              1              1      1.3e-04
          67.0127         30.0       55.7              0              1      2.6e-04
          67.0156         10.0       55.7              0              1      8.0e-04
          67.0159          2.0       55.7              0              1      4.0e-03
