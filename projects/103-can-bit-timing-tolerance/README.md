# 103 - CAN bit timing and oscillator tolerance

A spacecraft CAN bus has to work across the whole harness length, with
isolated transceivers that add delay, and with every node's clock off by up
to some tolerance over temperature and life. The bit timing registers decide
how much of each budget is left. This project picks the best timing for a set
of clock / bit rate / transceiver cases and then checks the textbook
tolerance rules against a time-quantum level model of the ISO 11898-1
synchroniser running real stuffed frames, including arbitration between two
nodes at opposite ends of the bus.

## Approach

One bit is `nbt` time quanta: `sync (1) | prop | ps1 | ps2`, sampled at the
end of `ps1`. Rules (Hartwich and Bassemir, *The Configuration of the CAN Bit
Timing*, 6th iCC, 1999):

- propagation: `prop * tq >= 2 (t_tx + t_bus + t_rx)` so a node can sample a
  dominant bit sent by the farthest node during arbitration
- condition 1, 13-bit edge-free window (error flag case):
  `2 df (13 nbt - ps2) <= min(ps1, ps2)`
- condition 2, the 10-bit gap between recessive-to-dominant edges that bit
  stuffing allows: `2 df (10 nbt) <= sjw`
- df capped at 1.58 %; register limits `prop + ps1 <= 16`, `2 <= ps2 <= 8`,
  `sjw <= min(4, ps1, ps2)`, `8 <= nbt <= 25`

Both conditions linearise the clock ratio. With one node at `1 - df` and the
other at `1 + df` the slip over `X` quanta is `X (1+df)/(1-df) - X` or
`X - X (1-df)/(1+df)` depending on whose quanta count `X`, so a bound
`m / (2X)` becomes exactly `m / (2X + m)` or `m / (2X - m)`. The
`_exact` functions use the smaller, `m / (2X + m)`.

The simulator (`can_sim`) runs each node on its own tick grid with its own
quantum, delays every transmitter-to-receiver path, wired-AND bus. It
implements hard sync on SOF, resync with phase error clipped to `sjw`, one
resync per sample point interval, resync only after a recessive sample, and
the transmitter rule (no resync on an edge while sending dominant, which is
how positive-phase-error edges are ignored). Frames are built with CRC-15
and stuffing.

## Results (`make run`, about 45 s)

1. **Configurations, 20 m harness at 5 ns/m.** Isolated transceivers
   (300 ns loop) cannot run 1 Mbit/s at any clock: `2 x 400 ns` of prop is
   80 % of the bit. At 500 kbit/s, 16 MHz the 300 ns loop costs tolerance
   (0.98 % vs 1.24 %) and harness length (52 m vs 82 m for a 0.5 % ceramic
   resonator). At 250 kbit/s, 8 tq beats 16 tq (1.49 % vs 1.24 %) because
   condition 2 scales with `sjw / nbt`. An exhaustive search beats the Bosch
   recipe in 125 of 324 cases by up to 0.39 % df; it gives the odd quantum to
   `ps2` rather than `prop`.
2. **Condition 2** on the worst stuffed stream (5 recessive / 5 dominant):
   short frames tolerate more, and with length the failing df converges to
   the exact limits `sjw/(20 nbt + sjw)` (fast receiver) and
   `sjw/(20 nbt - sjw)` (slow), not to `sjw/(20 nbt)`. With sjw 4 on 1596
   bits the simulator already fails at 1.2442 % against the Bosch 1.25 %.
3. **Condition 1**, one resync edge then 13 dominant bits: the first failing
   df over 256 phases sits within 6e-6 of `ps2/(26 nbt - ps2)` (slow
   receiver) and `(prop+ps1)/(26 nbt + prop + ps1)` (fast). The linear form is
   1.0-1.5 % high. On a point-to-point link the early side has `prop + ps1`
   of margin; the `min(ps1, ps2)` in the rule reserves `prop` for the delayed
   edges of a real bus, which is why the (prop 7, ps1 3, ps2 5) row is limited
   at 0.74 % by the rule and 1.22 % by the two-node model.
4. **Arbitration.** With ideal clocks the largest one-way delay that still
   arbitrates is `(1 + prop + ps1)/2` tq (6.02 vs 6.00 at the 1/64 tq grid),
   so the prop rule leaves `ps1 + 1` tq for clock error. At the exact
   tolerance limit the margin shrinks by 0.8-1.0 tq when the losing node is
   fast and grows when it is slow; the floor stays above `prop/2` in every
   case. 2560 arbitrations at `d = prop/2` and `df = df_exact`, random
   payloads, both clock signs: all pass.

The linearisation error is small (about 1 %), but the exact forms cost
nothing to use and are what the simulator reproduces, so `can_df_max_exact`
is the number to budget the oscillator against.

## Run

```
make test    # CRC-15 catalogue value, stuffing, hand-worked timing, limits
make run     # full study, see sample_output.txt
```

Hand check used in the test: 16 MHz, 500 kbit/s, 400 ns one-way delay.
`tq = 125 ns`, `nbt = 16`, `prop = ceil(800/125) = 7`, `ps1 = ps2 = 4`,
`sjw = 4`. Condition 1: `4 / (2 x 204) = 0.980 %`; condition 2:
`4/320 = 1.25 %`; exact: `4/412 = 0.971 %`.

## Sample output (excerpt)

```
   f_clk  rate    loop  brp nbt prop ps1 ps2 sjw  SP%   df_B    df_x   Lmax(0.5%)
   16 MHz  500k   150   2  16    4   5   6   4  62.5  1.238   1.222      82 m
   16 MHz  500k   300   2  16    7   4   4   4  75.0  0.980   0.971      52 m

   sjw   bits   rx fast   rx slow   | Bosch     exact fast  exact slow
     4   1596  0.012442  0.012679  | 0.012500  0.012346    0.012658

   ps1 ps2  slow rx   PS2/(26n-PS2)  Bosch c1  | fast rx  (prop+ps1)/(26n+prop+ps1)
     6   6  0.014640  0.014634       0.014851  | 0.021181 0.021176

   corner check at d = prop/2 and df = df_x: 2560 / 2560 arbitrations pass
```
