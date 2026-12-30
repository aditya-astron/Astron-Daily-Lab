# 136 - COBS vs HDLC framing for a payload UART

## Problem

A payload board talks to the OBC over a 115200 baud UART in 128-byte
telemetry frames protected by CRC-16. The link needs a byte-level framing
scheme so the receiver can find frame boundaries and resynchronise after
noise. The two usual choices are async HDLC byte stuffing (RFC 1662) and
Consistent Overhead Byte Stuffing (COBS). Which one costs less on the wire,
which one lets the scheduler budget a fixed slot per frame, and does the
choice change how many frames a noisy line loses?

## Approach

`framing.c` has table-driven CRC-16/CCITT-FALSE, a COBS encoder and decoder,
HDLC stuffing, and for each scheme a byte-at-a-time receiver with a fixed
buffer, written to run from a UART RX interrupt. Wire format is
`encode(payload || CRC) + delimiter` (0x00 for COBS, 0x7E for HDLC).

- **COBS**: blocks of a code byte `c` and `c - 1` non-zero bytes. `c < 0xFF`
  implies a zero after the block. The receiver holds that implied zero back
  until the next code byte arrives, so it needs no lookahead. A delimiter
  that arrives mid-block flags a corrupted code byte.
- **COBS overhead**, iid bytes with P(0) = p, q = 1 - p: zeros cut the stream
  into runs K ~ Geom(p), and a run costs `floor(K/254)` extra bytes, so

      overhead per byte = p q^254 / (1 - q^254)   (-> 1/254 as p -> 0)

  plus one code byte per frame. The worst case is
  `n + ceil(n/254)`, so any frame under 254 bytes is exactly `n + 1`.
- **HDLC overhead**: one escape per 0x7E or 0x7D, rate `2q/255`
  (2/256 for uniform bytes). The worst case is `2n`.
- **Channel**: on a binary symmetric channel a frame is delivered only if its
  own bytes and both delimiters around it are clean. Errors stay inside one
  frame because both receivers reset at every delimiter. So the expected
  delivered count is exactly `sum_i (1 - b)^(8 (W_i + 2))`, with `W_i` the
  stuffed length.

## Results

- Long-stream overhead matches the closed forms to within 1 % for both
  schemes. For uniform random bytes, COBS adds 0.229 % and HDLC 0.781 %.
- A 130-byte frame (128 B + CRC) is always 132 B on the wire with COBS,
  whatever the content. HDLC is 131 + Binomial(130, 2/256) B: the mean is
  132.016 B, 27 % of frames are longer than the COBS frame, the 1e-5
  quantile is 138 B, and the worst case is 261 B. A fixed TDMA slot has to
  budget 11.46 ms with COBS against 22.66 ms with HDLC (87.3 vs 44.1
  guaranteed frames/s).
- On 1024 B payloads, COBS stays within its +5 bound (+6 with the delimiter)
  for every pattern. HDLC adds +1025 on a run of 0x7E bytes.
- Frame loss on the BSC matches the exact expectation (|z| < 3, and below 2
  over repeated seeds) from 1e-5 to 3e-3 BER. At 1e-4, about 10.1 % of
  frames are lost with either scheme. Loss is set by frame length, and the
  two schemes produce nearly the same length, so the framing choice does
  not change loss. Undetected errors stayed at 0-3 per 300k frames, at or
  below the fails/2^16 estimate. CRC-16 has Hamming distance 4 at this
  length, so every 1-3 bit error is caught.
- Flipping each bit of a middle frame, one at a time, never damages the
  frame before it. The frame after it is lost only when the flip hits the
  delimiter the two frames share.

The trade: COBS gives a deterministic length, a bounded worst case and lower
average overhead. HDLC can encode on the fly with no buffering, while the
COBS encoder has to buffer up to 254 bytes before it can emit a code byte.

## Run

    make test       # unit tests: vectors, bound, streaming, fuzz, containment
    make sanitize   # same tests under ASan/UBSan
    make run        # study; exits non-zero if any result misses theory

`make run` takes about 3.5 s. Output is in `sample_output.txt`. Pass a seed
(`./study 7`) to repeat the Monte Carlo runs with fresh random numbers.

## Sample output

```
2. Wire length of a 128 B payload + CRC-16 (130 B) frame, uniform random data
   COBS: always 132 B (code + data + delimiter), any content, since 130 < 254
   HDLC: 131 + Binomial(130, 2/256) B: mean 132.016, P(longer than COBS) 0.2700,
         1e-5 quantile 138 B, worst case 261 B (all 0x7E/0x7D)

4. Frame survival on a binary symmetric channel (128 B payload, 300000 frames)
   BER     framing  delivered  expected    z      lost %   CRC fails  undetected (fails/2^16)
   1e-04   HDLC        269708    269718.4  -0.06   10.097       30150  0 (0.46)
   1e-04   COBS        269709    269718.1  -0.05   10.097       29174  0 (0.45)
```
