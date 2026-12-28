# 132 - LT fountain codes vs deferred-NAK ARQ for deep-space file delivery

**Domain:** Telemetry and error correction  **Language:** C (C11, no dependencies)

## Problem

A spacecraft has a 64 MiB file to send over a 2 Mb/s downlink that loses
frames. The usual approach, CFDP in deferred-NAK mode, sends the file, waits
for the receiver to list what is missing, resends that, and keeps going
until nothing is missing. Each round costs a round trip. An LT fountain code
does it differently. The sender streams XOR combinations of the file's
segments until the receiver has enough to decode, and the receiver sends a
single stop message. That costs a few percent more airtime, but only one
light time. Questions:

- How should the robust soliton parameters (c, delta) be set, and is Luby's
  `k beta` guarantee a usable design rule?
- How close does a real peeling decoder get to the asymptotic (and-or tree)
  threshold, and how much does ML decoding recover?
- Beyond what light time does the fountain finish first, and by how much at
  Mars?

## Approach

**Robust soliton** (Luby 2002). Ideal soliton `rho(1) = 1/k`,
`rho(d) = 1/(d(d-1))`, plus
```
R = c ln(k/delta) sqrt(k),   s = floor(k/R)
tau(d) = R/(d k)  for d < s,   tau(s) = R ln(R/delta)/k
mu = (rho + tau)/beta,   beta = 1 + (R/k)(H_{s-1} + ln(R/delta))
```
Luby's theorem says that `k beta` received symbols decode with probability at
least `1 - delta`.

**Encoder.** Every symbol's degree and neighbours come from a PRNG seeded by
(block seed, ESI), so only the ESI travels with the symbol. Neighbours are
drawn with Floyd's algorithm, which gives d distinct indices in O(d).

**Peeling decoder.** Decoding is incremental. Each held symbol keeps its
count of unknown neighbours and the XOR of their indices, so when the count
reaches 1 that XOR is the missing index, and no neighbour lists need to be
edited. A degree-1 symbol recovers its input, and that input is then XORed
out of every symbol in its edge list.

**ML decoder.** Gaussian elimination over GF(2) with bit-packed rows, done
incrementally (each new row is reduced against the stored pivots), then back
substitution. For a dense random code the probability of full rank is
`P(k, n) = prod_{i=0}^{k-1} (1 - 2^(i-n))`, so the failure probability is at
most `2^-(n-k)`.

**And-or tree.** n = (1+eps)k symbols give input degrees ~ Poisson((1+eps)
Omega'(1)), and the fraction of inputs left unrecovered is the largest root of
```
y = exp(-(1 + eps) Omega'(1 - y))
```
For a distribution tuned this tightly, fixed-point iteration slows to a crawl
near threshold, so the root is located by a grid scan and bisection instead.
The threshold is the smallest eps that leaves fewer than half an input
missing.

**Link model.** The channel erases each segment independently with
probability p. Ts is the segment airtime and tau the one-way light time. NAKs
are assumed lossless.
```
ARQ: R = rounds = max of N geometric(1-p),  P(R <= r) = (1 - p^r)^N
     E[R] = sum_{r>=0} 1 - (1 - p^r)^N
     T_ARQ = Ts N/(1-p) + (2 E[R] - 1) tau
LT:  T_LT  = Ts k (1 + eps_bar)/(1-p) + tau
```
Here eps_bar is the mean overhead measured for the block. LT wins once
`tau > Ts N eps_bar / ((1-p) 2 (E[R] - 1))`.

## Files

- `lt.h`, `lt.c`: PRNG, degree distributions, encoder, peeling and GF(2)
  decoders, and the analytic models
- `study.c`: the five studies below; output in `sample_output.txt`
- `test_lt.c`: verification

## Run

    make test       # 109 checks, under a second
    make run        # study, about 65 s
    make sanitize   # tests under ASan + UBSan

## Verification (`make test`)

- The ideal soliton sums to 1 and has mean `1/k + H_{k-1}`, both to 1e-12.
- Robust soliton at k = 10000, c = 0.2, delta = 0.05 against a hand
  calculation: R = 244.13, spike 40 (k/R = 40.96) and beta = 1.3112. beta
  also matches the closed form above to 1e-12.
- The degree sampler passes chi-square on degrees 1-10 plus the tail, and its
  mean matches Omega'(1).
- Neighbour sets are distinct, in range, reproducible from (seed, ESI), and
  use the inputs uniformly. The scratch marks are left clean.
- Payload round trip at k = 500 with 30 % erasures: the peeling and ML
  decoders both return the exact bytes in 20 of 20 runs, and ML never needs
  more symbols than peeling.
- The peeling result does not depend on arrival order. Over 30 partial
  decodes, shuffling the symbols gives the same recovered set every time.
  This is the stopping-set property.
- Dense random fountain at k = 32: the success probability at k + m for
  m = 0..8 matches `P(k, k+m)` within 4 sigma over 40 000 runs. The `2^-m`
  bound holds, and `P(2000, 2000)` equals the Euler product 0.2887880951.
- And-or tree: degree 1 only gives exactly `exp(-(1+eps))` (coupon
  collector). A fixed distribution `0.1x + 0.5x^2 + 0.15x^3 + 0.25x^4` at
  k = 1e5 matches the decoder within 0.002 at eps = 0, 0.3 and 0.6. The root
  finder agrees with plain iteration to 1e-12. The robust soliton shows a
  sharp threshold below 2 %.
- ARQ: E[R] is exact for N = 1 (`1/(1-p)`) and N = 2
  (`2/(1-p) - 1/(1-p^2)`). For N = 1000 and p = 0.1, E[R], P(R <= 3) and the
  total transmissions match Monte Carlo.
- Builds without warnings under `-Wall -Wextra -Wpedantic` with gcc and
  clang, and is clean under ASan and UBSan.

## Results (`sample_output.txt`)

**Tuning, and Luby's bound.** Mean and 99th-percentile overhead:

| k | c = 0.01, delta = 0.5 | c = 0.03, delta = 0.5 | c = 0.1, delta = 0.5 | c = 0.1, delta = 0.05 |
|---|---|---|---|---|
| 1024 | 19.3 / 73.5 % | **13.2 / 38.0 %** | 17.6 / 28.1 % | 27.2 / 37.5 % |
| 16384 | 4.8 / 22.5 % | **3.9 / 8.1 %** | 7.7 / 9.6 % | 11.2 / 12.8 % |
| 65536 | 2.3 / 6.8 % | **2.15 / 3.84 %** | 4.9 / 5.6 % | 6.9 / 7.7 % |

- c = 0.03 with delta = 0.5 gives the lowest mean at every k. c = 0.01 is
  close on the mean at 64k but has nearly twice the tail.
- Luby's guarantee is not a design rule. With c = 0.1 it holds with room to
  spare: at 16k and 64k, 96-100 % of runs decode within `k beta` against a
  promised 50 %. The parameters that actually perform best break it: at most 9 %
  of runs at c = 0.03 and none at c = 0.01. The theorem needs c large enough to
  hold, and that same c spends overhead. Pick (c, delta) by simulation and
  quote the measured percentile.

**Finite length vs the tree** (k = 65536, c = 0.03). The tree threshold is
1.32 %, while the decoder needs 2.15 % on average. At eps = 1.5 % the tree
predicts complete recovery, yet 0 of 20 runs finish (80 % of inputs are still
unknown). At 2 %, 8 of 20 finish. The decoder stalls when the ripple empties
by chance, and the asymptotic analysis cannot see that. Below threshold the
tree tracks the stall point (0.980 vs 0.982 at eps = -5 %).

**Peeling vs ML** (k = 1024). Peeling needs 138 extra symbols (13.5 %). ML
elimination on the same LT symbols needs 8.6. A dense random code needs 1.69
(theory 1.607). Most of LT's overhead at small k is lost to the decoder, not
to the code. That gap is what Raptor codes close with a precode and
inactivation decoding. A dense code pays for it with 512 inputs per symbol,
against 10.5 for LT.

**Round trip.** A 4 MiB file (k = 4096, 1 KiB symbols) through 20 %
erasures decodes byte-exact at 4.3-6.7 % overhead. That costs 11-16 XORs
per input and about 50 ms for encode plus decode.

**ARQ vs LT** (64 MiB, k = N = 65536, 2 Mb/s, one pass 268.4 s):

| link (tau) | p = 0.01 | p = 0.05 | p = 0.20 |
|---|---|---|---|
| E[R] rounds | 3.06 | 4.36 | 7.75 |
| LT wins beyond tau = | 1.41 s | 0.90 s | 0.53 s |
| LEO (0.01 s): ARQ / LT time | 0.98 | 0.98 | 0.98 |
| Moon (1.28 s) | 1.00 | 1.01 | 1.03 |
| Sun-Earth L2 (5 s) | 1.05 | 1.09 | 1.17 |
| Mars closest (182 s) | 2.62 | 3.58 | 5.67 |
| Mars farthest (1338 s) | 4.41 | 6.52 | 11.74 |

- The crossover sits at about one second of light time, roughly lunar
  distance. Inside it, the 2 % overhead outweighs a few extra round trips.
  Beyond it, the rounds dominate.
- Even at 1 % loss, ARQ needs about 3 rounds, because the largest of 65 536
  geometric variables grows as `ln N / ln(1/p)`. At p = 0.05 only 98 % of
  transfers finish in 5 rounds. At Mars, at the farthest point and p = 0.05,
  that is about 2.9 h for ARQ against 27 min for LT.
- Limits of the model: losses are iid and NAKs are lossless, and there is no
  CFDP immediate-NAK pipelining, so ARQ is modelled as deferred-NAK mode
  with one NAK per round. LT keeps transmitting for 2 tau after the receiver is done.
  That airtime is wasted unless the sender moves on to the next file. The LT
  completion time does not depend on how the losses are distributed, only on
  the mean throughput, so bursty losses leave its mean completion time
  unchanged.

Every number is deterministic (fixed seeds, own PRNG) except the timings.

## References

- M. Luby, "LT codes," FOCS 2002.
- D. MacKay, *Information Theory, Inference, and Learning Algorithms*, ch. 50.
- M. Luby, M. Mitzenmacher, A. Shokrollahi, "Analysis of random processes via
  and-or tree evaluation," SODA 1998.
- CCSDS 727.0-B-5, CCSDS File Delivery Protocol (CFDP).
