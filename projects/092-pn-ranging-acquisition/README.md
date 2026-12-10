# 092 - PN Ranging Code Acquisition: Component Correlation, M-ary Error and CRT Range Resolution

## Problem

Deep-space and lunar two-way ranging uses a composite PN code with a period of
about a million chips, so the round-trip light time can be measured without
ambiguity out to 10^5 km or more. A receiver cannot search a million code
phases. Instead it correlates against six short components and rebuilds the
full phase with the Chinese remainder theorem. CCSDS 414.1-B offers two
combining weights. T2B gives more power to the long components, so
acquisition is fast. T4B gives more power to the range clock, so tracking is
better. The goals:

- compute exactly how much of the composite's power each component gets, for
  both weightings
- predict the probability that acquisition gets the range wrong, and check
  it with a chip-level simulation that includes CRT reconstruction
- size the energy needed for 1e-3 acquisition failure, and find when T4B's
  tracking advantage pays for its slower acquisition

## Approach and equations

**Code.** Component lengths L = 2, 7, 11, 15, 19, 23 (pairwise coprime, so
the period is P = 1 009 470). C1 = [+1, -1] is the range clock. C4 is the
m-sequence of x^4 + x + 1. C2, C3, C5 and C6 are Legendre sequences
(p = 3 mod 4). All components have two-level periodic autocorrelation:
1 at zero lag and -1/L elsewhere (-1 for C1). Chips combine as

    s(n) = sign( v C1 + C2 + C3 + C4 + C5 + C6 ),   v = 2 (T2B) or 4 (T4B)

The lengths and the combining rule match the standard. The sequences are
constructed here rather than copied, so the exact correlations below apply to
this code family. They stay within 2.2 % of the fair-coin values that
any balanced component set approaches.

**Exact correlation without the long code.** Because the lengths are
coprime, every tuple of component phases appears exactly once per period. The
components are therefore exactly independent over a period, and each has its
empirical +1 fraction (L+1)/(2L) or (L-1)/(2L). With
f_k(c) = E[s | C_k = c] taken over the other five components,

    R_k(j) = (1/L_k) sum_p f_k(C_k(p)) C_k(p + j)

This is computed in exact rationals. Since f_k is affine in c, all off-peak
lags are equal. The fair-coin limit gives R_1 = 5/8 and R_k = 1/4 for T2B,
and 15/16 and 1/16 for T4B.

**Acquisition error.** For r(n) = sqrt(Ec) s(n) + w(n) over N chips, the
correlator for lag j has mean sqrt(Ec) N R_k(j) and noise covariance
(N0/2) N A_k(i - j). The off-peak means are equal and A_k is two-level, so
removing the common noise term turns the problem into orthogonal M-ary
signalling with M = L_k:

    Pe_k  = int phi(x) [1 - Phi(x + d_k)^(L_k - 1)] dx
    d_k   = sqrt(2 Pr T / N0) (R_k(0) - R_k(off)) / sqrt(1 - a_k)
    P_acq = 1 - prod_k (1 - Pe_k)

Here a_k is the off-peak autocorrelation. Correlator outputs of different
components share chips, but their covariance is N mean(C_k) mean(C_l), which
is of order 1/(L_k L_l). The product form is therefore checked by simulation
rather than assumed.

**Chip-level Monte Carlo.** Each trial uses a random true phase tau and one
full period of chips in AWGN. The samples are folded modulo each L_k (the
sufficient statistic), all lags are correlated, the argmax is taken, and tau
is rebuilt by CRT.

## Results

Exact lag-0 correlations (all match a direct sum over 1 009 470 chips):

| | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|
| T2B R(0) | 0.62302 | 0.25430 | 0.25392 | 0.24449 | 0.25278 | 0.25240 |
| T2B R(off) | -0.62302 | -0.03142 | -0.01881 | -0.02216 | -0.01039 | -0.00848 |
| T4B R(0) | 0.93652 | 0.06348 | 0.06348 | 0.06348 | 0.06348 | 0.06348 |

- The m-sequence is the only component with more -1s than +1s, and it gets
  the lowest T2B share. Off-peak correlations are not -R(0)/L. They also
  carry a term from the component's mean.
- T4B puts 3.54 dB more power into the range clock.
- Monte Carlo agreement, 2000 full-period trials at each point: every
  per-component error rate is within 1.4 sigma. Full-range CRT failure is
  0.3550 vs 0.3601 predicted for T2B at 19 dB, and 0.3450 vs 0.3521 for T4B
  at 31 dB. This confirms that cross-component coupling is negligible.
- 1e-3 acquisition failure needs Pr T/N0 = 24.17 dB for T2B and
  36.13 dB for T4B. That is 11.96 dB, or 15.7 times the integration time.
  C6 (L = 23) dominates in both cases. At 30 dB-Hz this is 0.26 s for T2B
  and 4.1 s for T4B.
- If the tracking requirement is expressed as Pr T R1^2/N0, T4B finishes
  sooner overall only when that requirement exceeds 34.3 dB. At that point
  T2B's tracking time is 26 times its own acquisition time. Short passes and
  weak signals favour T2B. Long, strong tracking arcs favour T4B.
- Unambiguous two-way range c P/(2 fc): 151 316 km at 1 Mcps, 37 829 km at
  4 Mcps.

The model assumes integration over whole code periods. Shorter windows break
the exact phase balance, and the correlations shift slightly. A real
receiver also has to handle Doppler on the chip rate and carrier
suppression, both of which are outside this study.

## Run

    python3 study.py [mc_trials]     # about 3 min with 2000 trials
    python3 -m pytest -q             # 11 tests, about 15 s

Requires numpy and scipy. Full output is in `sample_output.txt`.

## Files

- `pnrange.py` - components, composite code, exact correlation, M-ary error, CRT, Monte Carlo
- `study.py` - the T2B/T4B study above
- `test_pnrange.py` - autocorrelation, exact vs direct correlation, hand values, M-ary vs Gaussian MC, CRT, chip-level MC
