# 070 - LEO Ka-Band Phased-Array Downlink: Directivity, Tapers, Grating Lobes, Scan Loss

**Domain:** RF link budgets / Antennas

## Problem

A 550 km LEO satellite has to downlink 1.5 Gbit/s at 26 GHz (EESS Ka band)
to a 32 dB/K station from zenith down to 10 deg elevation, using an
electronically steered array with 0.1 W per element. At 10 deg the beam is
scanned 65 deg off nadir and the slant range is 3.3 times the altitude, so
the edge of coverage sets the array size. How many elements does it take,
how far apart can they be, and how much of the textbook `cos^q` scan loss is
real?

Python (numpy, scipy for the Taylor reference and tests).

## Approach

**Directivity two ways.** For isotropic elements at positions `r_n`
(wavelengths) the sphere integral `int exp(j k r.u) dOmega = 4 pi sinc(k r)`
gives a closed form for any geometry and scan direction `u0`:

```
D = |sum w|^2 / sum_mn w_m w_n sinc(k |r_m - r_n|) cos(k (r_m - r_n).u0)
```

Independently, `D = 4 pi E(u0)|AF(u0)|^2 / int E |AF|^2 dOmega` by
Gauss-Legendre in `cos(theta)` and a trapezoid in `phi` (exact for the
band-limited `phi` dependence). The quadrature path also takes an element
power pattern `cos^q(theta)` on the front hemisphere. Separable weights
factor the array factor so the 2D quadrature stays cheap.

**Taylor n-bar taper.** Zeros 1..nbar-1 of the uniform pattern are moved to
`sigma sqrt(A^2 + (i - 1/2)^2)`, `A = acosh(R)/pi`; the weights are the
line-source Fourier series sampled at the element positions. Taper loss is
`|sum w|^2 / (N sum w^2)`, which equals the directivity ratio exactly at
`d = lambda/2`.

**Grating lobes.** A scanned lobe repeats at `u0 - m lambda/d`. It enters
visible space at `d/lambda = 1/(1 + sin theta0)` (beam centre), its near
edge at `(1 - 1/N)/(1 + sin theta0)`.

**Link.** Realised gain uses the Hannan cell limit
`G = N^2 4 pi d^2 cos^q(eta)` with `q = 1.2`: the directivity already falls as
`cos(eta)` (projected aperture); the extra `cos^0.2` is scan mismatch.
Nadir angle `sin eta = R cos(el)/(R + h)`, slant range
`sqrt((R+h)^2 - R^2 cos^2 el) - R sin el`, atmosphere `1.5 dB / sin(el)`.

## Results

- Taylor on 32 elements holds its design level to 0.2 dB. -30 dB costs 0.68 dB
  of gain and 27 % beamwidth; -40 dB costs 1.14 dB.
- Linear 32-element directivity at 60 deg scan peaks at `d = 0.522 lambda`,
  inside the [0.519, 0.536] onset bracket. For the 16 x 16 at 65 deg,
  going from 0.50 to 0.55 lambda drops directivity 2 dB, and it is still 0.4 dB
  short at 0.70 lambda despite twice the cell area.
- Planar directivity scan loss converges to `cos(theta)` (-3.68 vs -3.74 dB at
  65 deg for 32 x 32), not to the element `cos^1.2` (-4.49 dB). The
  difference is realised-gain loss that a directivity-only budget misses.
- Max scan 65.04 deg, so `d = 0.5 lambda` (limit 0.5245) is grating-lobe free.
  **12 x 12 (144 elements, 14.4 W RF, 6.9 cm square) is the smallest array
  closing with 3.3 dB at 10 deg**; 11 x 11 gives 1.8 dB. The same array has
  25 dB of margin at zenith, 8 dB already at 15 deg. The Hannan gain is within
  0.2 dB of the quadrature directivity (with the mismatch factor) except in the
  diagonal plane at full scan, where the small array beats it by 0.5 dB, so
  the sizing is conservative.

## Verification (`test_phased_array.py`, 14 tests)

- Taylor weights equal `scipy.signal.windows.taylor` to 1e-12; sampled
  sidelobes within 0.3 dB of design; uniform sidelobe -13.26 dB.
- Uniform `d = lambda/2` line: `D = N` exactly; two-element closed form
  `2/(1 + sinc(kd) cos(kd u0))`; taper efficiency equals the directivity ratio.
- Closed form vs quadrature to 1e-11 on 20 random linear arrays and to 1e-10
  on a non-uniform planar array, scanned to 83 deg.
- Single `cos^q` element: `D = 2(q+1)`; 32 x 32 broadside within 0.5 % of
  `pi N^2`, scan loss within 0.1 dB of `cos(theta)`.
- Grating-lobe peak inside its bracket and at `u0 - 1/d` at full height.
- Geometry: slant range 1815.7 km and nadir 65.04 deg by hand, law of
  cosines closing to 1e-8 km; link margin 3.31 dB recomputed by hand.

## Run

```
python3 study.py
python3 -m pytest -q
```

## Sample output (excerpt; full run in `sample_output.txt`)

```
   smallest square array with >= 3 dB everywhere: 12 x 12 (144 elements, 14.4 W RF, 6.9 cm square)

   12 x 12 margin over the pass:
     elev   nadir   range km   EIRP dBW   margin dB
       10    65.0     1815.7      33.14       3.31
       15    62.8     1518.4      33.56       8.13
       30    52.9      992.9      35.01      16.06
       90     0.0      550.0      37.64      25.32
```
