# 113 - CRC-aided polar codes for short telecommand frames

**Problem.** A spacecraft telecommand link carries short frames, and here the payload is 64 bits in a 128-bit codeword. At this length the code choice matters more than for long telemetry frames. This project builds a polar code for that frame and looks at three things: how close successive cancellation (SC), SC list (SCL) and CRC-aided SCL decoding get to the finite-length limit on BI-AWGN, which CRC to spend the frozen bits on, and how big the list has to be.

## Approach

- **Encoding.** `x = u F^{(x)n}` with `F = [[1,0],[1,1]]`, in natural (not bit-reversed) order. `polar_transform` uses an in-place butterfly and is checked against the Kronecker matrix.
- **Construction.**
  - On the BEC, the exact Bhattacharyya recursion is `z -> (2z - z^2, z^2)`.
  - On AWGN, the Gaussian approximation propagates LLR means: `m- = phi^-1(1 - (1 - phi(m))^2)` and `m+ = 2m`, with Chung's `phi`, which the tests check against quadrature to within 3 %.
  - The channel error rate is `p_i = Q(sqrt(m_i / 2))`.
  - The K most reliable channels at a design Eb/N0 of 2 dB carry information.
- **Decoding.**
  - The tree recursion uses the exact check-node update `f = 2 atanh(tanh(a/2) tanh(b/2))`, computed in a stable min/log1p form, and `g = b + (1 - 2v) a`.
  - SCL keeps LLRs as `(paths, m)` arrays. Each pruning step returns a survivor index vector, and every ancestor reindexes the state it holds by that vector, so no path ever copies a full decoder state.
  - The path metric is `PM += ln(1 + exp(-(1 - 2u) L))` on every leaf. It equals `-ln P(u | y)` plus a constant, so an unpruned list is exactly ML.
  - CRC-aided decoding (CA-SCL) returns the most likely path that passes the CRC. Two CRCs are compared: CRC-8 (`0x07`) and the 5G NR CRC-11 (`x^11 + x^10 + x^9 + x^5 + 1`). The payload stays at 64 bits, so the CRC bits displace frozen bits.
- **ML lower bound.** A CA-SCL error is counted when the decoded word passes the CRC and has a smaller path metric than the transmitted word. An ML decoder of the concatenated code would make that same error, so the count is a lower bound on ML block error rate.
- **Benchmark.** The Polyanskiy-Poor-Verdu normal approximation `k = nC - sqrt(nV) Q^-1(eps) + 1/2 log2 n`, with BPSK capacity and dispersion integrated from the LLR information density.

## Verification

`test_polar.py` (9 tests, about 10 s):

- The transform equals `u G` and is an involution.
- CRC-8 of `"123456789"` is `0xF4`. CRC-11 catches every single-bit error.
- `f` matches `ln((1+e^{a+b})/(e^a+e^b))` to 1e-12.
- BEC erasure probabilities from genie-aided SC Monte Carlo agree with the exact recursion within 4.5 sigma, and their mean is conserved at eps.
- `phi` inverts to 1e-9.
- On a (16, 8) code, an L = 256 list returns the brute-force ML codeword, and the path-metric gaps equal `1/2 sum (s - s') L` to 1e-9.
- The list decoder matches a naive reference decoder (full path copies, LLRs recomputed per path) for L = 1, 2, 4, 8, both in path metrics and in the decision.
- Noiseless frames decode correctly.
- BPSK capacity is 0.4859 bit at Es/sigma^2 = 1, and the rate-1/2 Shannon limit comes out at 0.187 dB.

## Results (`python3 study.py`, about 11 min on 2 cores; `--quick` for a smoke run)

Full output is in `sample_output.txt`.

**ML identity.** SCL with L = 256 equals brute-force ML in 300/300 frames. The path-metric gap equals the correlation gap to 5e-16.

**Construction.**
- On the 18 information channels with p > 2e-3, the Gaussian approximation is within 9.5 % (median) of genie-aided Monte Carlo, and 30 % in the worst case.
- The worst information channel (p = 0.0276) and the best frozen channel (0.0279) are almost tied, which is where construction errors cost the most.
- For SC block error rate at 2 dB, `1 - prod(1 - p_i)` gives 0.167 (GA) and 0.156 (genie MC), against 0.136 simulated. The product overestimates because errors on different bits are correlated: once a frame fails, it tends to fail on several bits at once.

**Block error rate, k = 64, n = 128, at least 200 errors per point:**

| Eb/N0 (dB) | Normal approx. | SC | SCL-8 | CA-SCL-8 CRC-8 | CA-SCL-8 CRC-11 |
|---|---|---|---|---|---|
| 2.0 | 6.9e-3 | 1.48e-1 | 7.1e-2 | 6.8e-2 | 1.01e-1 |
| 2.5 | 9.0e-4 | 5.8e-2 | 2.6e-2 | 1.7e-2 | 3.2e-2 |
| 3.0 | 6.2e-5 | 2.5e-2 | 1.3e-2 | 3.9e-3 | 7.4e-3 |

**List size sweep at 2.5 dB (BLER / ML lower bound):**

| L | CRC-8 | CRC-11 |
|---|---|---|
| 1 | 1.7e-1 / 0 | 2.4e-1 / 0 |
| 8 | 1.8e-2 / 8.4e-4 | 3.5e-2 / 0 |
| 32 | 5.7e-3 / 2.0e-3 | 1.1e-2 / 3.0e-4 |
| 64 | 4.9e-3 / 2.8e-3 | 6.8e-3 / 4.1e-4 |

**What this shows.**

- At 3 dB, list decoding alone gains about 2x over SC. Adding the CRC gains another 3.4x.
- Without a CRC, SCL-8 flattens out. The decoder already finds the most likely word, but that word is wrong, because the polar code's own minimum distance is the limit.
- At this payload, CRC-8 beats CRC-11 at every list size up to 64:
  - CRC-11's three extra parity bits are taken from the most reliable frozen channels, which pushes the information set into weaker channels.
  - The resulting concatenated code is stronger: its ML lower bound is about 7x lower than CRC-8's at L = 64.
  - But reaching that strength takes a much larger list. Up to L = 8 the correct path is almost always lost before the CRC can help, so the ML count stays at 0.
- With CRC-8, the decoder is close to ML for its code by L = 64: the lower bound is 2.8e-3 against 4.9e-3 BLER. That bound is about 3x the normal approximation (9e-4), so at least about 0.3 dB of the remaining gap belongs to the code itself, not the decoder.

## Run

```
pip install numpy scipy pytest
python3 -m pytest -q test_polar.py
python3 study.py            # full run, about 11 min on 2 cores
python3 study.py --quick    # smoke run, about 1.5 min
```
