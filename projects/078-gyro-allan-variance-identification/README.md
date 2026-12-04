# 078 - Gyro Noise Identification by Allan Variance

**Domain:** Kalman filtering and sensor fusion  **Language:** Python (numpy, scipy)

## Problem

Every gyro-stellar attitude filter needs a gyro noise model: angle random
walk N, a correlated bias term and rate random walk K. These come from an
Allan deviation plot of a static record. The questions:

- How exact are the textbook AVAR curves for a gyro sampled at 10 Hz, and
  how many degrees of freedom does an overlapping AVAR point really have?
- From an 8 h bench record, how well can N, the bias Gauss-Markov
  (sigma, Tc) and K be recovered, by a model fit and by the usual
  IEEE-952 slope-line reading?
- What does each identified model predict for attitude drift during a
  star tracker outage, against the truth?

Truth gyro (navigation grade): N = 0.001 deg/sqrt(h), Gauss-Markov bias
s = 0.010 deg/h with Tc = 300 s, K = 0.003 deg/h/sqrt(h).

## Approach and equations

**Processes.** Rate y_k = w_k + x_k + r_k at t0 = 0.1 s, with white w
(var N^2/t0), x_{k+1} = phi x_k + u_k (phi = exp(-t0/Tc)) and
r_{k+1} = r_k + v_k (var v = K^2 t0). All "exact" results are for this
discrete process; the continuous formulas are its t0 -> 0 limit.

**Estimator.** Overlapping AVAR at tau = m t0 from theta_j = t0 sum y:
AVAR = sum (theta_{k+2m} - 2 theta_{k+m} + theta_k)^2 / (2 tau^2 (n-2m+1)).

**Exact expected AVAR.**
- White: N^2/tau exactly.
- Stationary R(k): AVAR = [sum_{|k|<m}(m-|k|)R(k) - sum_{k=1}^{2m-1}(m-|k-m|)R(k)] / m^2,
  closed in geometric sums for the Gauss-Markov term; continuous limit
  s^2 (Tc/tau)^2 (2a - 3 + 4e^{-a} - e^{-2a}), a = tau/Tc, peaking at
  0.6174 s at tau = 1.8926 Tc.
- Random walk: an increment entering at offset i carries weight i/m or
  (2m-i)/m into the cluster difference, giving
  AVAR = K^2 tau/3 + K^2 t0^2/(6 tau).

**Estimator distribution.** The AVAR estimate is a Gaussian quadratic form
y'Ay, so its mean is tr(AC), its variance 2 tr((AC)^2), and the equivalent
chi-square edf = 2 E^2/Var. Computed exactly on a 400-sample record and
compared with Riley's white-FM and random-walk-FM edf formulas (NIST SP
1065) and Monte Carlo.

**Identification.** (a) Weighted least squares on ln AVAR over the full
four-parameter exact model (weights from the white-FM edf). (b) Slope
lines: -1/2 line through tau <= 1 s read at 1 s for N, +1/2 line through
the last decade read at 3 s for K, B = min ADEV / 0.664.

**Outage drift.** Bias estimate frozen at its true value at outage start;
angle error variance N^2 T + GM term + K^2 T^3/3, with the GM term
s^2 [2Tc^2(a-1+e^{-a}) - 2T Tc(1-e^{-a}) + T^2] (discrete sums in code).

## Results

- **Discrete vs continuous.** White is exact; the random walk differs from
  K^2 tau/3 by exactly t0^2/(2 tau^2) (50 % at tau = t0), and the sampled
  Gauss-Markov term shows the same short-tau excess. Beyond tau = 10 s both
  agree to < 1e-4. The GM hump (0.0062 deg/h at 568 s) never shows as a
  peak: ARW and RRW fill it in and the total ADEV minimum is 0.0038 deg/h
  at 8278 s, beyond an 8 h record's tau/4 limit.
- **edf.** Exact mean equals the model to 1e-15. Riley white-FM edf is
  within 2 % of exact for white noise, random-walk-FM within 10 % for RRW.
  Monte Carlo variance matches the quadratic-form variance within 1-4 %
  (20000 trials), and exact-edf chi-square intervals cover at 0.90-0.93
  for a 90 % target. The naive edf n/m - 1 covers only 82 % at m = 1 on
  white noise (true edf is 266, not 399).
- **8 h record, 200 records.** Model fit: N to 0.1 %, s +-10 %, Tc +-27 %,
  both unbiased; K is not identifiable (sd 84 %, the fit drives it to
  zero on the first record). Slope lines read N perfectly but K at 3.2x
  truth: the last decade
  is still the 1/tau GM tail plus ARW, not RRW. With 48 h the fit gets K to
  +-26 % and the slope-line K bias drops to +13 %.
- **Outage drift (3 sigma).** Exact discrete, continuous and 4000-run Monte
  Carlo agree (MC within 1.8 se; a 20000-run check at 300 s agrees to
  0.3 %). The fitted model predicts 53.3 arcsec at 30 min (truth 53.5,
  5-95 % of fits 45-60). Slope-line N, K alone predicts 22 arcsec, 2.4x too
  optimistic, because the GM bias dominates outages of minutes; reading a
  GM off the ADEV minimum (Tc = tau_min/1.89) barely helps (27 arcsec)
  since that minimum is not the GM peak.

The takeaway: on a gyro whose correlated bias sits under ARW and RRW, fit
the full model to the AVAR curve; reading slopes misses the term that
actually sets outage drift.

## How to run

    python -m pytest -q       # 11 checks, ~3 s
    python study.py           # full study, ~40 s
    python study.py --quick   # fewer Monte Carlo runs, ~10 s

## Sample output (excerpt; full run in sample_output.txt)

    == 3. Identification from an 8 h record at 10 Hz, 200 records ==
      parameter         truth   fit mean  fit sd/truth  fit bias/truth   lines mean  lines bias/truth
      N deg/rt-h      0.00100    0.00100         0.001          -0.000      0.00100            -0.000
      s deg/h         0.01000    0.00994         0.097          -0.006
      Tc s          300.00000  301.63724         0.272           0.005
      K deg/h/rt-h    0.00300    0.00223         0.843          -0.256      0.00954             2.182

      3-sigma drift predicted by each identified model (arcsec):
       T s     truth   fit median [5%, 95%]        slope N,K only   slope N,K + GM from min
        60     1.532      1.535 [  1.492,   1.592]          1.400            1.404
       300     6.938      6.943 [  6.050,   7.761]          3.427            3.620
      1800    53.470     53.341 [ 45.439,  60.381]         22.266           27.345
