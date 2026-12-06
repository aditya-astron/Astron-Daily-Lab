# 084 - LDPC Density Evolution vs Finite-Length Decoding

**Domain:** Error correction  **Language:** Python (numpy, scipy)

## Problem

Density evolution says a (3,6)-regular LDPC code decoded by belief
propagation works below a sharp noise threshold, in the limit of infinite
length and a cycle-free graph. A real code has a few thousand bits, cycles,
an iteration cap, and often a cheaper min-sum check node. Questions:

- What are the thresholds for sum-product, min-sum and offset min-sum, and
  how good is the cheap Gaussian approximation?
- How far from threshold do real codes of length 500, 2000 and 8000 sit?
- Does the DE ranking of decoders survive at finite length?

## Approach and equations

LLR L = log P(0)/P(1), BPSK 0 -> +1, AWGN sigma, channel LLR
2y/sigma^2 ~ N(2/sigma^2, 4/sigma^2) for the all-zero word (valid because
channel and decoders are symmetric; the tests check this bit for bit).
Rate R = 1/2, Eb/N0 = 1/(2 R sigma^2).

**BEC.** Erasure fraction x <- eps (1 - (1-x)^(dc-1))^(dv-1); the threshold
is eps* = min over x of x / (1 - (1-x)^(dc-1))^(dv-1).

**Discretized DE (sum-product).** LLR pmfs on a grid i*delta, |L| <= 30.
Variable node: convolution of channel and dv-1 check messages (FFT).
Check node: the pairwise box-plus

    x [+] y = 2 atanh(tanh(x/2) tanh(y/2)) = sgn(x)sgn(y) phi(phi|x| + phi|y|),
    phi(x) = -log tanh(x/2)  (its own inverse)

is tabulated once on the grid, and dc-1 inputs are combined by repeated
squaring of the pmf. Pe = P(L < 0) + P(L = 0)/2; threshold by bisection.

**Min-sum / offset min-sum DE.** Same machinery with
sgn(x)sgn(y) min(|x|,|y|), which maps grid points onto grid points, so the
check node is exact; the offset max(|m| - beta, 0) is a shift of the
output pmf.

**Gaussian approximation (Chung et al.).** Track only the mean:
m_v = 2/sigma^2 + (dv-1) m_u, 1 - phi_GA(m_u) = (1 - phi_GA(m_v))^(dc-1),
with phi_GA(m) = 1 - E[tanh(u/2)], u ~ N(m, 2m) by quadrature.

**Real codes.** Configuration-model (3,6) graphs with double edges and
4-cycles broken by socket swaps (girth >= 6), systematic encoder from GF(2)
Gauss-Jordan of H, batched flooding decoders (sum-product in the phi
domain, min-sum with first/second minimum), max 100 iterations, stop on
zero syndrome.

## How to run

    pip install numpy scipy pytest
    python3 study.py        # about 8 min, output in sample_output.txt
    python3 -m pytest -q    # 11 tests, about 2 s

## Verification

- BEC (3,6) threshold 0.429440 (published 0.4294); DE converges just below,
  stalls just above.
- BI-AWGN rate-1/2 Shannon limit 0.187 dB, by quadrature of the capacity.
- Sum-product DE threshold sigma* = 0.8809 (1.102 dB) at grid 0.05, equal to
  Richardson-Urbanke's published 0.8809; grid 0.1 gives 0.8805.
- On a cycle-free Tanner graph (10 bits, 4 checks) the decoder's sum-product
  posteriors equal brute-force bitwise MAP over all 64 codewords, and
  min-sum equals brute-force max-log, both to 1e-9.
- Decoding a random codeword gives exactly the error pattern and iteration
  count of the all-zero word under the sign-mapped noise, for all three
  decoders.
- Grid box-plus table within delta/2 of the analytic value; pmf mass
  conserved; encoder output satisfies H c = 0; graphs are exactly regular
  with no 4-cycles.

## Results

Thresholds for (3,6), rate 1/2:

| decoder | sigma* | Eb/N0 | vs sum-product |
|---|---|---|---|
| Shannon limit | 0.9787 | 0.187 dB | -0.915 dB |
| sum-product (exact DE) | 0.8809 | 1.102 dB | - |
| Gaussian approximation | 0.8719 | 1.191 dB | +0.089 dB (pessimistic) |
| offset min-sum, beta = 0.4 | 0.8713 | 1.196 dB | +0.094 dB |
| min-sum | 0.8223 | 1.700 dB | +0.598 dB |

The offset sweep is flat near its optimum: beta 0.3 to 0.5 all land within
0.035 dB of the best.

Finite length, sum-product, Eb/N0 where FER crosses a level:

| n | FER 0.1 | FER 0.01 |
|---|---|---|
| 500 | 1.84 dB (+0.74) | 2.39 dB (+1.29) |
| 2000 | 1.49 dB (+0.39) | 1.78 dB (+0.68) |
| 8000 | 1.28 dB (+0.18) | 1.41 dB (+0.31) |

(margins vs the 1.10 dB threshold). The gap at FER 0.1 roughly halves for
every 4x in length, the n^(-1/2) behaviour of finite-length scaling, and
the waterfall steepens accordingly.

Decoder ranking at n = 2000, penalty vs sum-product:

| decoder | FER 0.1 | FER 0.01 | DE |
|---|---|---|---|
| min-sum | +0.49 dB | +0.46 dB | +0.60 dB |
| offset min-sum 0.4 | +0.08 dB | +0.05 dB | +0.09 dB |

DE gets the ranking and the offset benefit right; the plain min-sum
penalty at this length is about 0.1 dB smaller than the asymptotic value.
Offset min-sum costs a single subtract per message and buys back about
0.5 dB, which is why it (or its normalized cousin) is what hardware decoders
actually run.

## Sample output (excerpt)

    sum-product DE, grid 0.05     sigma* = 0.8809   1.102 dB   (41 s)
    min-sum DE                     sigma* = 0.8223   1.700 dB
    offset min-sum, beta = 0.4, grid 0.05: sigma* = 0.8713   1.196 dB
    ...
      n = 8000
        Eb/N0    FER        BER        avg iters  frames
        1.25   1.860e-01  1.097e-02     44.5    500
        1.50   2.000e-03  8.225e-05     18.7    500
        FER = 0.1 at 1.28 dB (+0.18 dB from threshold), FER = 0.01 at 1.41 dB (+0.31)

## Files

| file | contents |
|---|---|
| `ldpc.py` | BEC and BI-AWGN limits, grid DE (sum-product, min-sum, offset), Gaussian approximation, graph construction, encoder, batched decoders |
| `study.py` | thresholds, offset sweep, finite-length Monte Carlo and decoder comparison |
| `test_ldpc.py` | the checks listed under Verification |
| `sample_output.txt` | full output of `study.py` |

## Limits

Monte Carlo counts are modest (100 frame errors or a frame cap per point),
so FER below about 1e-3 is coarse and error floors are not explored. Codes
are random girth-6 constructions, not optimised (PEG, protograph) designs,
and irregular degree distributions, which close most of the 0.9 dB gap to
Shannon, are out of scope here.
