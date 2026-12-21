# 119 - LAMBDA ambiguity resolution for formation-flying GPS

Two spacecraft in formation can know their relative position to millimetres
from GPS carrier phase, but only after the double-difference (DD) integer
ambiguities are fixed. Fix them wrongly and the baseline is off by
decimetres while the filter reports millimetres. Small formation-flying
missions often fly L1-only receivers, so two questions come up: how long
after acquisition can the ambiguities be fixed at 99.9 %, and can a
ratio-test gate be trusted to reject wrong fixes?

## Model

- Walker 30/6/1 stand-in for GPS (26 559.7 km, 55 deg), chief in a 500 km,
  51.6 deg circular orbit, 10 deg mask (6-10 satellites in view at the
  start of a window).
- Short baseline: differential atmosphere and clocks cancel in the DDs.
  `P = G b + e`, `Phi = G b + lambda N + eps`, `G_j = -(u_j - u_ref)`,
  DD covariance `2 sigma^2 (I + 1 1^T)`, code 0.5 m, phase 2 mm
  (undifferenced), 10 s epochs.
- Kinematic baseline: `b_k` is a new unknown every epoch and is eliminated
  by Schur complement, so the only thing that builds up over time is
  satellite geometry change.
- Satellites in view at the start are tracked until they set; the reference
  is the one that stays up longest.

## LAMBDA

`lambda_ils.py`, written from scratch:

- `Q = L^T D L` (conditioning from the last component back).
- Integer Gauss transforms and swaps give a unimodular `Z`; `Z^T Q Z` has the
  same ADOP = det(Q)^(1/2n) but a flat conditional-variance spectrum.
- Depth-first Schnorr-Euchner search in a shrinking ellipsoid for the best
  two integer vectors.
- Bootstrapped success rate `P_B = prod(2 Phi(1/(2 sqrt(D_i))) - 1)`, a lower
  bound on ILS. ADOP upper bound `P(chi2_n <= c_n / ADOP^2)`, where `c_n`
  makes the n-ball volume equal to one pull-in region. For n = 1 both bounds
  equal the exact rate, and a test checks this.

## Run

    python3 analysis.py          # about 10 s, writes the report below
    python3 -m pytest -q         # 10 checks, about 2 s

Needs numpy, scipy, pytest.

Tests: L^T D L reconstruction; Z integer with det ±1 and integer inverse, ADOP
invariant, |L| <= 1/2 after reduction; best and second-best candidates equal
to brute-force enumeration; 10-dimensional vectors near ±5e6 cycles
recovered; scalar bounds exact; P_B equal to bootstrapping Monte Carlo within
4 sigma, with ILS between the two bounds; DD covariance from an explicit
differencing matrix; Schur-reduced normals equal to the full-normal inverse to
1e-8; noise-free simulation recovering baselines and integers to 1e-6.

## Results (`sample_output.txt`)

96 windows, one every 15 min over a day, L1 only:

| sats in view | windows | single-epoch P_B median | epochs to 99.9 % median / max |
|---|---|---|---|
| 6 | 1 | 0.150 | 17 / 17 |
| 7 | 13 | 0.62 | 5 / 12 |
| 8 | 45 | 0.91 | 3 / 17 |
| 9 | 27 | 0.996 | 2 / 4 |
| 10 | 10 | 0.9996 | 1 / 3 |

- Instantaneous L1 fixing reaches 99.9 % in only 6 % of windows. Median
  time to fix is 30 s, 95th percentile 100 s, worst 170 s. With L1+L2 every
  window fixes on the first epoch (worst P_B 0.999994).
- Weakest window (6 satellites, 50 000 Monte Carlo samples): float
  ambiguities are 0.90 correlated, and Z brings that down to 0.31-0.43.
  At K = 6 epochs, rounding succeeds 4.2 %, bootstrapping on the original
  ambiguities 5.3 %, bootstrapping after decorrelation 94.9 % and ILS
  94.9 %. Bootstrapping Monte Carlo matches the exact P_B to within MC
  error in every row.
- Fixed-threshold ratio tests do not limit the failure rate. At a single
  epoch, c = 3 still accepts 4.4 % of all samples as wrong fixes, which is
  76 % of the fixes it accepts. At K = 12 the same c = 3 gives P_fail 1e-4
  but throws away 13 % of correct fixes. A threshold calibrated to
  P_fail <= 1e-3 has to be 14.8 at K = 1 (0.02 % success), 4.4 at K = 6
  (35 %) and 1.6 at K = 12 (97.8 %). The threshold has to be calibrated to
  the model strength (fixed-failure-rate ratio test), not set to a constant.
- End to end with simulated observations (K = 6, 400 trials): float
  ambiguity NIS 4.94 against 5 expected, ILS success 0.970 against the
  0.949 bound. Baseline rms goes from 480/190/276 mm (float) to
  8.1/2.1/5.9 mm (fixed), against 7.4/2.0/6.0 mm predicted.

Engineering takeaway: an L1-only formation receiver should wait for the
success rate computed from its own float covariance (P_B is cheap, closed
form after decorrelation) before fixing. That takes up to about 3 minutes in
6-satellite geometry. A constant ratio threshold is not a safe gate in weak
geometry.

Limits: the baseline is assumed short enough to ignore differential
ionosphere (LEO formations spread over several km need it as a float
parameter or a constraint). Satellites that rise during the window are left
out, and there is no partial ambiguity resolution, multipath or cycle slips.
