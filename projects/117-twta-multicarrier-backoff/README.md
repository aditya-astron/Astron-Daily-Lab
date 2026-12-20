# 117 - TWTA backoff for a multicarrier transponder

**Problem.** A bent-pipe transponder carries many FDMA carriers through one
TWTA. Driving the tube harder raises the downlink C/N but also the
intermodulation, so there is an input backoff (IBO) that maximises each
carrier's C/(N+I). The question is where that optimum sits, how far a
linearizer moves it, and whether the usual single-number Bussgang C/I is good
enough to pick it, given that carriers in the middle of the band collect more
intermodulation than those at the edges.

**Model.** Saleh TWT (aa = 2.1587, ba = 1.1517, ap = 4.0033, bp = 9.1040),
which saturates at r = 0.9318 with 22.4 deg of AM/PM. It is compared with the
same curve with the AM/PM removed and with an ideal predistorter (a soft
limiter at the Saleh small-signal gain and saturated output). The composite
of many carriers is treated as circular complex Gaussian with power P.

**Approach.**

* Bussgang split `y = K x + d`, `K = E[G(r) r]/P`. Closed forms used as
  checks: soft limiter `K = g[1 - e^-rho + sqrt(pi rho)/2 erfc(sqrt rho)]`,
  `E|y|^2 = g^2 P (1 - e^-rho)`, and Saleh AM/AM power
  `aa^2/(ba^2 P) [(1 + lam) e^lam E1(lam) - 1]`, `lam = 1/(ba P)`.
* Laguerre expansion `G(r) e^{j th} = sum a_k x L_k^(1)(|x|^2/P)`. The terms
  are orthogonal for jointly Gaussian inputs,
  `E[psi_k(x1) psi_l(x2)*] = delta_kl (k+1) P rho |rho|^{2k}`, so term k has
  a spectrum that is the (2k+1)-fold convolution of the input band. For a flat
  band that is an Irwin-Hall density (evaluated in exact rational arithmetic,
  because the alternating sum cancels catastrophically past n ~ 30); for any
  other shape it is summed as `tp_k |Phi|^{2k} Phi` in the Fourier domain.
  Coefficients use 300-node Gauss-Laguerre, split at the limiter's kink, and
  are truncated when Parseval leaves less than 1e-9 of E|y|^2 unaccounted.
* Per-carrier `C/(N+I) = |a0|^2 P / (P_sat/(C/N)_sat + S_d(nu))`, where
  (C/N)_sat is the downlink C/N with the tube at single-carrier saturation.

**Verification** (`test_twta.py`, 9 tests):

* Bussgang closed forms to 1e-12; Saleh saturation point and AM/PM.
* Laguerre coefficients equal to adaptive quadrature (1e-9 relative), a_0
  equal to K, Parseval residual below 1e-8 (3e-5 for the limiter's kink), and
  the cubic `x - c x|x|^2` giving exactly `a0 = 1 - 2cP`, `a1 = cP`.
* Laguerre cross-correlation identity confirmed by 2e6 correlated samples.
* Irwin-Hall: 3/4 vs 1/2 at centre and edge for n = 3 (the 1.76 dB IM3
  centre penalty), unit area, CLT limit at n = 301. FFT-convolution spectrum
  matches it to 2e-7 and conserves distortion power to 1e-10.
* Noise power ratio test simulated with periodic blocks (the nonlinearity of a
  periodic signal is periodic, so the FFT has no leakage and needs no
  window): within 0.02 dB of prediction on 2000 blocks.

**Findings** (from `sample_output.txt`):

* The band-average Bussgang C/I is 1.4-1.8 dB pessimistic for the centre
  carrier and 3.1-3.3 dB for the edge one.
* A 2 % NPR notch reads 0.17-0.19 dB better than the true band-centre
  C/I: the notch removes the input that would have mixed into itself. Once the
  prediction uses the notched spectrum, simulation agrees to 0.02 dB.
* Real QPSK carriers are cleaner than the Gaussian model: 2.8-3.2 dB for 5
  carriers, 0.5 dB for 33, 0.15 dB for 129.
* Optimum IBO for the centre carrier at (C/N)_sat = 12 / 18 / 24 dB: 5.1 /
  7.8 / 10.5 dB (OBO 2.5 / 3.9 / 5.8 dB), C/(N+I) 7.9 / 12.1 / 15.8 dB.
  Removing AM/PM gains 0.1 / 0.3 / 0.8 dB, an ideal linearizer 0.4 / 0.9 /
  2.1 dB, with the linearized tube taking 0.6-2.0 dB more input drive at
  an OBO within 0.6 dB of the raw tube's.
* Picking the backoff with the Bussgang C/I lands 0.6-0.7 dB too far backed
  off but costs only 0.03-0.04 dB because the optimum is flat; its real flaw
  is under-predicting the link by 0.35-0.55 dB.

**Limits.** Memoryless amplifier (no group-delay or thermal memory), Gaussian
composite (see the QPSK table for where that breaks), uplink noise and
transponder filters left out, edge values taken at the band edge itself.

**Run.**

```
pip install numpy scipy pytest
python3 twta.py          # report, about 5 s
python3 -m pytest -q     # tests, about 5 s
```

**Sample output** (excerpt):

```
Optimum input backoff for the centre carrier, C/(N+I) in dB
  C/N_sat   model     IBO opt   OBO opt   C/(N+I)   edge C/(N+I) at same IBO
    18.0   saleh        7.77      3.92     12.10     12.62
    18.0   amam         7.87      3.98     12.40     12.85
    18.0   limiter      9.43      3.93     13.03     13.32
```
