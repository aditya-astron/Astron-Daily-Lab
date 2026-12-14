# 104 - EVA prebreathe design by tissue nitrogen ratio

Crew living in a 14.7 psia air cabin carry about 11.6 psi of dissolved
nitrogen. A pure-oxygen suit at 4.3 psia is far below that, so before going
out they breathe oxygen to wash nitrogen out of their tissues. This project
sizes that prebreathe with the single-tissue ratio criterion, then asks the
design questions behind it: how much a staged "campout" at 10.2 psia saves,
which cabin atmosphere removes prebreathe altogether, how the answer depends
on suit pressure, and how much it depends on which tissue half-time the
criterion is written for.

Educational model only. Real protocols are set from human test data and
decompression sickness probability models, not from a tissue ratio alone.

## Approach

Haldane compartment with half-time `tau`:

    dP/dt = k (Pi(t) - P),   k = ln 2 / tau

`Pi` is the inspired N2 pressure, `f_N2 * P_amb` (dry convention) or
`f_N2 * (P_amb - 0.909 psia)` (alveolar, 47 mmHg water vapour). For a
linear ambient ramp `Pi(t) = Pi0 + R t` the solution is exact (Schreiner):

    P(t) = Pi0 + R (t - 1/k) - (Pi0 - P0 - R/k) e^(-k t)

so a protocol of holds and ramps is a chain of exact updates. The stress
index is `TR = P / P_suit` on arrival at suit pressure, with `tau = 360 min`
and a design value of 1.65 (both parameters).

Two consequences used throughout:

- On 100 % O2, `Pi = 0` and the tension decays as `P0 2^(-t/tau)` no matter
  what the ambient pressure does, so a depress ramp on oxygen counts minute
  for minute as prebreathe and the required time is closed form:
  `t = tau/ln2 * ln(P0 / (TR P_suit))`.
- At equilibrium with a cabin at `p_c` and `ppO2`, the tension is
  `p_c - ppO2`, so no prebreathe is needed when `p_c <= ppO2 + TR P_suit`.

Verification (`tests/verify.rs`, 12 tests):

- closed form against the ODE by central differences, and the chained
  profile (including a rising repress ramp) against RK4 to 1e-10 for both
  vapour conventions; RK4 shows order 4.0
- pure O2 halves the tension in exactly one half-time; O2 ramps of any shape
  equal an O2 hold of the same length to 1e-14
- long hold reaches the inspired value; long ramp lag equals `R/k`
- hand number 255.91 min; closed-form prebreathe time equals bisection on
  the simulated profile to 1e-9 min
- a dense trace confirms TR peaks on arrival at suit pressure

## Results

From `sample_output.txt` (30 min depress ramp on O2 counted as prebreathe):

| Question | Answer |
|---|---|
| In-suit O2 from 14.7 psia air to 4.3 psia, TR 1.65 | 255.9 min (hand check 519.38 ln(11.613/7.095)) |
| Same to a 5.8 psia suit | 100.5 min; an 8.2 psia suit needs none (TR 1.34 straight from the cabin) |
| Highest zero-prebreathe cabin for 4.3 psia, ppO2 3.08 | 10.18 psia at 30.3 % O2, which is why 10.2 psia keeps appearing |
| 10.2 psia / 26.5 % equilibrium | TR 1.74 at 4.3 psia: still short by 29 min of O2, which the ramp covers |
| Staged, 60 min mask + 12 h at 10.2 psia | 40 min in-suit, 150 min total O2 vs 256 |
| Staged, no mask, 12 h at 10.2 / 8.2 psia | 64 min in-suit / none |

Tissue sensitivity: three protocols that all give TR 1.65 in the 360 min
tissue diverge for slower tissues. At 720 min the in-suit protocol is at 2.11,
the 12 h campout at 1.99 and an 8.2 psia / 34 % cabin at 1.22. If the 720 min
tissue governed, the in-suit protocol would need exactly its own length
again (256 min) because the half-time doubled. Long low-pressure stays buy
margin that a 360 min criterion cannot see.

Convention matters: computing the starting tension with alveolar water
vapour lowers it from 11.61 to 10.90 psia and the in-suit time by 33 min, so a
TR limit is only meaningful together with the convention it was derived in.

## Run

    cargo test --release
    cargo run --release

Rust 2021, no dependencies.

## Sample output (excerpt)

    4. Staged campout at 10.2 psia / 26.5 % O2 to a 4.3 psia suit, TR 1.65
       hours | with 60 min mask: x   total O2 | no mask: x   total O2 | 8.2/34 % no mask: x
           0 |            145.9     255.9  |      221.7    251.7  |    219.0
           4 |             96.1     206.1  |      149.9    179.9  |    106.2
          12 |             39.5     149.5  |       64.0     94.0  |      0.0
          24 |              9.2     119.2  |       15.8     45.8  |      0.0
