# 122 - CCSDS COP-1 go-back-N telecommand over a lunar link

COP-1 is the retransmission protocol behind every sequence-controlled
telecommand (CCSDS 232.1-B): FOP-1 on the ground keeps a sliding window of
frames, FARM-1 on board accepts them strictly in order, and the only
feedback is the CLCW carried in the downlink telemetry. On a lunar link the
round trip is longer than a dozen frames, so the window sizing, the
retransmission policy and the timer all decide how fast commands get
through. This project implements the type-AD core in C, simulates it
slot by slot, and checks the throughput against an exact Markov model.

Scenario: 8 kbit/s uplink, 2000-bit CLTU per frame (slot = 0.25 s),
1.28 s light time plus 0.22 s station and decoder latency (d = 6 slots),
one CLCW per 1 s TM frame (Tc = 4 slots), FARM window W = 254.

## Approach

**FARM-1** (`cop1.c`). With `d = N(S) - V(R) mod 256` and `PW = NW = W/2`:
accept when `d = 0`; discard and raise the retransmit flag for
`0 < d <= PW-1` (a frame ahead was lost); discard silently for
`-NW <= d < 0` (duplicate); otherwise lock out until Unlock.

**FOP-1**. Window of `K` unacknowledged frames, go-back to `NN(R)` on a CLCW
with the retransmit flag or on timer `T1` expiry, transmission limit alert.
A CLCW only reflects frames that reached the FARM before its snapshot, so
after a go-back a report with an unchanged `N(R)` is held off for one round
trip (`2d` slots); `naive` mode reacts to every flagged CLCW instead.

**Window threshold.** A frame sent in slot `t` is acknowledged by the CLCW
arriving at `ceil_Tc(t+d) + d`. Maximising the frames in flight over the
snapshot phase gives full rate on an error-free link exactly when

    K >= 2d + Tc - 1        (15 frames, 3.75 s here)

**Exact throughput.** The corrupted frame itself is invisible to the FARM;
the flag goes up when the next *good* frame lands. Tracking the head-of-line
frame by snapshot phase `phi` and whether it is a stream frame (`r = 0`) or
the first frame after a go-back (`r = 1`), a loss costs

    K0(J) = 2d + J + ((-(phi + J + d)) mod Tc),  J ~ Geometric(1 - p)
    K1    = 2d     + ((-(phi + d))     mod Tc)

slots, plus `Tc q/(1-q)` for CLCW losses (which do not change the phase).
Renewal reward over the stationary distribution of this `2 Tc`-state chain
gives the throughput. The textbook estimate `(1-p)/(1-p + p E[K])` with
`E[K] = 2d + 1 + (Tc-1)/2` assumes a uniform phase; the two agree exactly
(to 1e-12) when `Tc = 1`, where both reduce to `(1-p)/(1 + 2dp)`.

## Results (`sample_output.txt`)

- Monte Carlo (1e7 slots) matches the exact chain within |z| <= 2.3 for
  p = 0.001 to 0.3 with and without 20 % CLCW loss. The uniform-phase
  formula is within 0.75 % here at p <= 0.1, but up to 2.4 % off for
  p <= 0.1 and 13.9 % at p = 0.5 when Tc = 11.
- 2 % frame loss already costs 23 % of the uplink (0.772 frames/slot),
  10 % loss leaves 0.386.
- Error-free throughput steps from 0.9375 at K = 14 to 1.0 at K = 15; the
  threshold holds over all 144 (d, Tc) pairs tested. Larger windows add
  nothing at p = 0.02.
- Without the holdoff, the FOP restarts the window on every flagged CLCW:
  throughput drops 6 % at p = 0.01 and 12 % at p = 0.05 with 2.3-2.7x the
  go-backs. Above p ~ 0.14 the naive policy wins (0.198 vs 0.143 at
  p = 0.3) because the repeated resends of the head frame act as blind
  repetition. A deliberate repetition scheme is the better tool there.
- 20-frame bursts (K = 15, p = 0.05): error-free completion is 8.12 s mean,
  8.50 s worst phase. A timer shorter than the 3.75 s ack window wastes
  frames (42.5 per burst at T1 = 0.5 s vs 29.9) for about 0.6 s of mean
  latency; above it, frames are flat and mean completion grows at about p
  per unit T1 (tail losses nobody else reports), with the 95th percentile
  going from 20 s to 31 s between T1 = 3.75 s and 20 s. T1 between the ack
  window and one or two CLCW periods past it (3.75-5.75 s) is the sweet spot.
- With W = 10, every run with K <= 5 = W/2 survives a 3-slot timer and 50 %
  CLCW loss; every run with K = 6 locks out. The unit test checks the same
  boundary for every even W from 2 to 254.

Not a conformance implementation: no BD frames, Wait flag, suspend/resume
or directive queue; the Unlock and Set V(R) directives are modelled only as
FARM calls.

## Run

    make test     # unit tests, threshold grid, exact vs Monte Carlo, stress
    make run      # full study, about 5 s

Requires a C11 compiler and libm.

## Sample output (abridged)

```
   p      q     exact    textbook  Monte Carlo        z
  0.020  0.0  0.77208  0.77165   0.77209+-0.00048  +0.02
  0.100  0.0  0.38583  0.38298   0.38566+-0.00045  -0.37
  0.050  0.2  0.55212  0.55072   0.55254+-0.00047  +0.88

    K   p=0      p=0.02
   14  0.9375   0.7375
   15  1.0000   0.7720

   p      holdoff tp  frames/deliv   naive tp  frames/deliv
  0.05    0.5677      1.761        0.4974      2.010
  0.30    0.1429      6.996        0.1982      5.046
```
