# 081 - CRC-16 Weight Distribution and Undetected-Error Probability

**Domain:** Telemetry framing / CRC  **Language:** Python (numpy)

## Problem

CCSDS TM and TC transfer frames carry a 16-bit Frame Error Control Field,
CRC-16 with g(x) = x^16 + x^12 + x^5 + 1 (0x1021, preset 0xFFFF). The usual
rule of thumb is "a 16-bit CRC misses 1 in 65536 bad frames". That number
is only the limit at BER = 1/2. What a link designer actually needs is:

- the Hamming distance (HD) of the shortened code at the real frame length,
- the probability Pud that a frame with errors passes the check at the
  operating BER, for a 64-octet frame and for the 1024-octet TC maximum,
- whether the generator is *proper* (Pud never exceeds its BER = 1/2 value),
- how the CCSDS choice compares with other common 16-bit generators.

## Approach and equations

A protected frame of n bits is a codeword of a shortened cyclic [n, n-16]
code; an error pattern e(x) is missed exactly when g(x) | e(x). So on a
binary symmetric channel

    Pud(p) = sum_{i>=1} A_i p^i (1-p)^(n-i)

with A_i the number of weight-i codewords. There are 2^(n-16) codewords,
but the dual code has only 2^16. Its generator is the parity-check matrix,
column h_j = x^j mod g(x) for the bit sent at exponent j. The weight of the
dual word indexed by u is

    w(u) = (n - W(u)) / 2,   W(u) = sum_c m(c) (-1)^popcount(u & c)

where m(c) counts columns equal to c: W is the Walsh-Hadamard transform of
the column histogram, 16 x 2^16 operations at any n. MacWilliams then gives
the low weights exactly (Python integers, so no overflow):

    A_i = 2^-16 sum_w B_w K_i(w; n),   K_i(w; n) = sum_j (-1)^j C(w,j) C(n-w, i-j)

and Pud directly:

    Pud(p) = 2^-16 sum_w B_w (1 - 2p)^w - (1 - p)^n

The last form cancels catastrophically at low p, so it is evaluated in
90-digit decimal arithmetic. HD versus length uses a binary search, since
shortening can only remove codewords (A_i(n) is non-decreasing in n).

Generator structure explains the HD profile: (x+1) | g removes every
odd-weight error, and if g = (x+1) q(x) with q primitive of degree 15, no
two columns repeat until n = 2^15 - 1, so HD = 4 holds up to 32751 data
bits and drops straight to 2 after that (x^32767 + 1 becomes a codeword).

The CRC routine (MSB first, no reflection) is checked against four
catalogue check values, and the tests confirm that with a nonzero preset
the change the receiver sees is exactly the zero-preset CRC of e, which is
x^16 (e mod g): detection depends only on the error pattern, not the data.

## How to run

    pip install numpy pytest
    python3 study.py        # about 9 s, output as in sample_output.txt
    python3 -m pytest -q    # 19 tests

## Results

HD profile (largest data length k in bits still reaching the HD):

| generator | structure | HD >= 3 | HD >= 4 | HD >= 5 | HD >= 6 |
|---|---|---|---|---|---|
| 0x1021 CCITT (CCSDS) | (x+1) * primitive deg 15 | 32751 | 32751 | - | - |
| 0x8005 IBM / ANSI | (x+1) * primitive deg 15 | 32751 | 32751 | - | - |
| 0xC867 CDMA2000 | primitive deg 16 | 65519 | 361 | 44 | 11 |
| 0x3D65 DNP | (x+1) * q, ord q = 151 | 135 | 135 | 135 | 135 |

Pud at BER 1e-5:

| generator | 64-octet frame | 1024-octet TC frame |
|---|---|---|
| P(frame has errors) | 5.1e-3 | 7.9e-2 |
| 0x1021 CCITT | 8.3e-16 | 5.3e-11 |
| 0x8005 IBM | 1.4e-15 | 5.3e-11 |
| 0xC867 CDMA2000 | 1.3e-13 | 1.3e-9 |
| 0x3D65 DNP | 6.3e-8 | 2.0e-5 |

- **CCSDS FECF.** At the TC maximum and BER 1e-5, 7.9 % of frames are hit
  and 5.3e-11 slip through: about one bad frame in 1.5e9 is accepted. That
  is 2.3e4 times better than the 2^-16 rule of thumb because HD = 4 leaves
  only the A_4 p^4 term at low BER (the i <= 8 series matches the exact
  value to 7 digits).
- **Same HD, different spectrum.** CCITT and IBM share the same structure
  and HD, but on a 64-octet frame CCITT has 83617 weight-4 codewords and
  IBM 144217, so IBM misses 1.72x more errors at every low BER. At 8192 bits
  both converge to A_4 = 2 C(n,4) 2^-16, the value for a random even-weight
  code, and their Pud agrees to four digits.
- **Properness.** CCITT and CDMA2000 stay at or below Pud(1/2) everywhere on
  the grid (to 90 significant digits; the plateau near 2^-16 is flat). IBM
  at 512 bits is improper: Pud peaks 9.1 % above 2^-16 at p = 0.0126. DNP is
  badly improper past its 151-bit period: up to 1.8e-3 at 1024 octets, 116x
  worse than a random 16-bit check.
- **Wrong tool for long frames.** DNP gives HD 6 up to 135 bits (its design
  point) but HD 2 beyond, so at the TC length and BER 1e-5 it misses
  3.8e5 times more errors than CCITT. CDMA2000 trades the (x+1) factor for
  HD 5 on very short words; on long frames that leaves A_3 = 1.39e6 and a
  25x worse Pud than CCITT.

Cross-checks, all in `sample_output.txt` and the tests:

- MacWilliams equals the full weight enumeration of all 2^9 and 2^10
  codewords at n = 25 and 26, for all four generators.
- A_2, A_3, A_4 from direct pair-XOR counting (n = 300 and 512) match.
- Monte Carlo on a 48-bit frame at BER 0.08, 4e6 trials: 5.50e-5 vs exact
  5.45e-5 (z = +0.14) for CCITT, 1.67e-4 vs 1.64e-4 (z = +0.51) for IBM.
- Bursts: none up to length 16 undetected, exactly 2^-15 of length-17 and
  2^-16 of length-18 and 19 bursts, by exhaustive enumeration.
- Pud(1/2) = 2^-16 - 2^-n to 1e-14; HD = 6 up to 135 bits for 0x3D65 as in
  Koopman's CRC tables.

## Sample output (excerpt)

    3. Undetected-error probability Pud on a BSC, 1024-octet TC frame
         BER  P(frame err)      0x1021      0x8005      0xC867      0x3D65
       1e-07     8.189e-04   5.717e-19   5.717e-19   1.392e-15   2.180e-09
       1e-06     8.159e-03   5.675e-15   5.675e-15   1.385e-12   2.164e-07
       1e-05     7.865e-02   5.273e-11   5.273e-11   1.310e-09   2.010e-05
       1e-04     5.592e-01   2.580e-07   2.580e-07   7.641e-07   9.627e-04
       1e-03     9.997e-01   1.497e-05   1.497e-05   1.508e-05   8.046e-05

## Files

| file | contents |
|---|---|
| `crcweights.py` | CRC, GF(2) polynomial helpers, columns, WHT dual enumeration, MacWilliams, Pud |
| `study.py` | HD profiles, spectra, Pud tables, properness and the cross-checks |
| `test_crcweights.py` | check values, linearity, period, enumeration, pair counts, bursts |
| `sample_output.txt` | full output of `study.py` |

Limits: the BSC model assumes independent bit errors. Behind a Viterbi
decoder or an RS decoder errors arrive in bursts, where the burst numbers
above, not the BSC table, are the relevant ones.
