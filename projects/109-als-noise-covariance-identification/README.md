# 109 - Gyro and star tracker noise identification by autocovariance least squares

**Problem.** A single-axis gyro + 5 Hz star tracker filter is flown with
datasheet noise values that are wrong (ARW 3.2x low, rate random walk 10x
high, tracker noise 2x low). From a calibration record of that filter's
innovations, recover the true ARW, RRW and tracker noise, and retune. How
long does the record need to be, and does ALS get there?

Truth: ARW sigma_v = 4.4e-5 rad/s^0.5 (0.15 deg/rt-h), RRW sigma_u =
3e-7 rad/s^1.5, tracker 10 arcsec 1-sigma, dt = 0.2 s.

## Approach

States `[theta, b]`, `A = [1 -dt; 0 1]`, `C = [1 0]`. Farrenkopf's discrete
process noise is linear in the unknowns:

    Q = sv^2 [dt 0; 0 0] + su^2 [dt^3/3 -dt^2/2; -dt^2/2 dt]

**ALS** (Odelson, Rajamani, Rawlings 2006). For any stable gain L with
`Abar = A - A L C`:

    P   = Abar P Abar' + Q + A L R L' A'
    C_0 = C P C' + R
    C_j = C Abar^j P C' - C Abar^(j-1) A L R      (j >= 1)

Everything is linear in `(sv^2, su^2, R)`, so stacked sample autocovariances
give a least-squares problem, solved with non-negativity.

**Whittle ML.** The innovation spectrum is also linear in the unknowns,

    S(w) = C G Q G^H C' + R |1 - C G A L|^2 ,   G = (e^{jw} I - Abar)^-1

Fisher scoring on the Whittle likelihood (started from the ALS answer) gives
an efficient estimator, and `I_ij = 1/2 sum_k S_i S_j / S^2` gives the
Cramer-Rao bound.

## Verification (`test_als.py`)

- Farrenkopf Q equals the Van Loan matrix exponential to 1e-12.
- At the Kalman gain the predicted innovations are white (C_j < 1e-12 C_0).
- Lyapunov autocovariances match a 6000-term impulse-response sum to 1e-10.
- Inverse FFT of the analytic spectrum reproduces C_j to 1e-12.
- ALS on exact autocovariances returns the truth to 1e-8 (rank 3 needs 3 lags).
- The CRB is the same for the optimal and the mistuned gain (innovations are
  an invertible filtering of the measurements).
- Simulated sample autocovariances agree with theory within 4 standard
  errors; ALS is unbiased on sv^2 and R; Whittle scatter sits at the CRB.

## Results

- The datasheet gain costs only 4.8 % in attitude (6.04 vs 5.77 arcsec) but
  3.8x in bias estimate (2.87 vs 0.75 deg/h). Ljung-Box flags it in every
  2 h record (median Q = 821 vs 43.8 critical).
- ALS gets sv^2 to 2.7 % and R to 1.0 % from 2 h of data, close to the CRB (2.5 % and 0.9 %).
- RRW is the hard one. Its signature in the innovations is 1.5e-13 rad^2
  against a lag-0 sampling noise of about 3e-11. Identity-weighted ALS scatters
  by 12.8x truth on su^2 even with 200 lags, against a CRB of 0.40, and returns
  exactly zero in 57 % of runs. Retuning with su^2 = 0 stops the filter
  tracking bias altogether, so its error grows without bound. Even floored at
  1e-6 of truth, the retuned filter is worse than the datasheet one (bias 22x,
  attitude 1.53x).
- Whittle ML reaches the CRB on all three. On su^2 it needs record length to
  get there: 1.13 std (CRB 0.40) at 2 h, 0.30 (0.20) at 8 h, and 0.103 (0.101)
  at 32 h. The bound gives 8.2 h for 10 % on sigma_u.
- The retuned filter is insensitive to the RRW error. Whittle from 2 h already
  gives a median bias sigma 1.4 % above optimal (8 % at the 90th percentile).
  Attitude sigma moves by only 0.55 % even for a 100x error in su^2.

The practical conclusion: ALS with identity weighting is fine for the
fast parameters. For rate random walk, either weight the problem properly or
use the likelihood, and plan for a calibration pass of several hours.

## Run

    pip install numpy scipy pytest
    python test_als.py        # or: python -m pytest -q
    python study.py           # ~30 s

## Sample output

```
Filter accuracy (1-sigma after update)
  optimal gain    : attitude  5.769 arcsec, bias  0.750 deg/h
  datasheet gain  : attitude  6.044 arcsec, bias  2.866 deg/h (1.048x, 3.82x)
  sensitivity to su^2 alone (attitude, bias ratio vs optimal):
    su^2 x 0.01   1.0055  2.245
    su^2 x 0.1    1.0010  1.318
    su^2 x 0.3    1.0003  1.089
    su^2 x 3      1.0002  1.074
    su^2 x 10     1.0010  1.318
    su^2 x 100    1.0055  2.245

ALS rank vs number of lags (one output, three unknowns)
  N = 1: rank 1
  N = 2: rank 2
  N = 3: rank 3
  N = 5: rank 3

Ljung-Box, 30 lags, 2 h record: datasheet gain rejected in 100 % of runs (median Q = 821, 5 % critical 43.8)

Estimate / truth over 200 runs of 2 h (median +- std)
                                      sv^2               su^2                  R
  ALS, 20 lags             0.995 +-  0.029    0.000 +- 30.506    1.001 +-  0.010
  ALS, 50 lags             1.000 +-  0.028    0.000 +- 14.760    1.001 +-  0.010
  ALS, 200 lags            0.998 +-  0.027    0.000 +- 12.770    1.001 +-  0.010
  ALS returns su^2 = 0 exactly in 57 % of runs
  Whittle ML               0.999 +-  0.024    1.418 +-  1.133    1.000 +-  0.009
  Cramer-Rao bound               +-  0.025          +-  0.404          +-  0.009

Record length (Whittle ML started from ALS, datasheet gain)
  hours  runs   su^2 median   su^2 std   CRB     sv^2 std  R std
      2   200       1.418      1.133    0.404    0.0241  0.0092
      8   120       1.155      0.300    0.202    0.0132  0.0044
     32    50       1.034      0.103    0.101    0.0062  0.0022
  CRB scaling: 20 % on su^2 (10 % on sigma_u) needs 8.2 h

Retuned filter, sigma / optimal (median / 90th percentile)
  (zero estimates floored at 1e-6 x truth: with su^2 = 0 the filter
   stops tracking bias and the error grows without bound)
  ALS 200 lags, 2 h    bias 22.197 / 22.504   attitude 1.5259 / 1.5451
  Whittle ML, 2 h      bias 1.014 / 1.081   attitude 1.0001 / 1.0003
  Whittle ML, 8 h      bias 1.003 / 1.013   attitude 1.0000 / 1.0001
  Whittle ML, 32 h     bias 1.000 / 1.002   attitude 1.0000 / 1.0000
```
