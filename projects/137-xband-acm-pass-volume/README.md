# 137 - X-band LEO downlink: DVB-S2 ACM vs fixed MODCOD

## Problem

An Earth-observation satellite at 600 km dumps payload data through a 2 W
X-band transmitter (8.2 GHz, 100 Msym/s) to a 3.7 m ground station. Over one
pass the slant range runs from 600 to 2330 km and Es/N0 swings by about
20 dB. How much data does a pass return if the downlink holds a single
DVB-S2 MODCOD, and how much with adaptive coding and modulation (ACM)? How
does the answer change between a simple nadir patch and a shaped isoflux
antenna, and once a weather margin is added?

## Approach

`acm_link.py`

- **MODCODs.** All 28 DVB-S2 normal-frame MODCODs. Spectral efficiency comes
  from the frame structure, `eta = (K_bch - 80) / (64800/m + 90)` (BBHEADER
  and PLHEADER overhead), and matches the EN 302 307 table to 1e-6. Thresholds
  are the standard quasi-error-free AWGN values. 22 lie on the efficient
  frontier. The other six are beaten by a MODCOD that needs less Es/N0, so
  ACM never picks them.
- **Geometry.** Circular orbit over a non-rotating spherical Earth. A pass
  whose ground track misses the station by central angle `beta` has
  `cos g = cos(beta) cos(n t)`. Slant range, elevation and off-nadir angle
  follow from the Earth centre / station / satellite triangle.
- **Ground station.** `G = eta (pi D / lambda)^2`, cosecant-law clear-sky
  attenuation (0.06 dB at zenith), sky temperature
  `Tm (1 - 1/L) + T_cmb / L`, spillover, a 0.2 dB feed loss and a 50 K LNA:
  `T_sys = (T_sky + T_spill)/Lf + T0 (1 - 1/Lf) + T_lna`. G/T goes from
  27.3 dB/K at 5 deg to 28.9 dB/K at zenith.
- **Spacecraft antennas.** Both are normalised to unit average directivity.
  The patch is `2(q+1) cos^q(theta)` with q = 1.5 (7 dBi, 6 dBi after 1 dB
  loss). The isoflux beam is `K (d(theta)/h)^2` out to the 5 deg coverage
  edge, -10 dBi behind that, and 1.5 dB loss. K comes out at -0.17 dBi:
  -1.7 dBi at nadir after loss and 10.1 dBi at the edge.
- **Volume.** Time above a threshold is found by scanning the half-pass,
  refining each crossing with `brentq`, and using the symmetry about
  closest approach. A fixed MODCOD delivers `eta Rs T_above(thr + m)`. ACM
  is a layer-cake sum over the frontier,
  `sum_k (eta_k - eta_{k-1}) Rs T_above(thr_k + m)`, with m = 1 dB
  implementation margin. The pass ensemble takes `beta` uniform on
  `[0, beta_mask]` (the usual assumption for many passes over one site) and
  averages with 24-point Gauss-Legendre.

## Verification (`test_acm_link.py`, 26 tests)

- Efficiencies against the published table. Every threshold lies 1.07 to
  3.65 dB above the Shannon limit `2^eta - 1`. The frontier is monotone and
  every excluded MODCOD is dominated.
- Slant range, elevation and nadir angle: closed form, central-angle form
  and a 2D vector computation agree to 1e-12. The overhead pass lasts
  625.9 s, which matches a hand calculation (19.42 deg arc, 5801 s period).
  For an offset pass, the end of the arc lands exactly on the mask angle.
- Zenith link budget redone by hand: 18.62 dB Es/N0. `T_sys` matches the
  Friis cascade of feed attenuator and LNA.
- Both antenna patterns integrate to unit directivity (to 1e-7). For the
  isoflux beam, `G - 20 log d` is constant across the coverage to 1e-9.
- Crossing-based time-above agrees with 20 000-point sampling to within one
  sample per crossing. ACM by layer-cake agrees with a 50 ms brute-force
  stepping simulation to 2e-4. ACM beats every fixed MODCOD, and Shannon
  beats ACM.

## Results

| | patch | isoflux |
|---|---|---|
| Es/N0 at 5 / 30 / 90 deg | -1.1 / 10.1 / 18.6 dB | 8.8 / 10.7 / 11.0 dB |
| Overhead pass, ACM | 17.78 GB | 19.90 GB |
| Overhead pass, best fixed | 16APSK 2/3, 8.25 GB (46 %) | 8PSK 3/4, 17.12 GB (86 %) |
| Mean pass, ACM | 9.25 GB | 15.24 GB |
| Mean pass, one MODCOD for all passes | QPSK 1/2, 4.01 GB (43 %) | 8PSK 3/4, 13.27 GB (87 %) |
| Mean pass, best MODCOD chosen per pass | 4.91 GB (53 %) | 13.35 GB (88 %) |
| Fixed with +2 / +4 dB fade margin vs clear-sky ACM | 37 / 30 % | 70 / 57 % |

- With a patch antenna, ACM is worth 2.3x per pass on average. A fixed
  link has to choose between a robust MODCOD that runs at QPSK rates through
  the high-elevation part of the pass and a fast one that is off the air for
  most of it. Planning a different MODCOD for each pass (VCM) recovers only
  about a sixth of the gap.
- The isoflux antenna flattens Es/N0 to within 2.2 dB over the pass, which
  is what it was designed to do. A single 8PSK 3/4 then gets 87 % of the ACM
  volume, and the isoflux link with a fixed MODCOD already returns 43 % more
  than the patch link with ACM. ACM's job there is mostly weather: a 4 dB
  rain margin carried as a fixed MODCOD costs 43 % of the volume.
- ACM reaches 78 % of the Shannon volume at the same margin. That is
  consistent with the frontier sitting 1.1 to 2.9 dB from capacity.
- With the patch, passes above 30 deg (40 % of them) carry 65 % of the
  ACM volume. A 6 deg pass returns 1.45 GB against 17.8 GB overhead.

The model ignores Earth rotation, which changes pass duration by up to
several percent, and rain statistics. ACM switching is ideal (no feedback latency
or hysteresis).

## Run

    python3 study.py               # ~2 s, prints the tables in sample_output.txt
    python3 -m pytest -q test_acm_link.py

Needs Python 3 with numpy, scipy and pytest.

## Sample output (excerpt)

    Overhead pass (beta = 0), 1 dB implementation margin
    patch    pass 625.9 s | ACM 17.78 GB | best fixed 16APSK 2/3 8.25 GB (46.4%) | ...
    isoflux  pass 625.9 s | ACM 19.90 GB | best fixed 8PSK 3/4 17.12 GB (86.1%) | ...

    Pass ensemble: uniform cross-track offset, mean per pass
    patch: mean pass 494 s, ACM 9.25 GB | one MODCOD for all passes: QPSK 1/2 4.01 GB (43.3%) | ...
    isoflux: mean pass 494 s, ACM 15.24 GB | one MODCOD for all passes: 8PSK 3/4 13.27 GB (87.1%) | ...
