# 140 - Passive cell balancing of a LEO Li-ion string

**Domain:** Spacecraft power systems

## Problem

An 8S1P string of 5 Ah NMC cells cycles every 95 min orbit: 2 A CC then CV
at 4.10 V/cell for 60 min of sunlight, an 80 W constant-power load for 35 min
of eclipse (30 % DOD). The cells come from one lot but not identical:
capacity +-2 %, R0 35-46 mohm, self-discharge 0.08-0.30 mA. Each cell has a
bleed resistor (100 ohm) that the BMS switches on when the cell sits more than
`delta` above the lowest cell.

What happens without balancing, what does a simple terminal-voltage balancer
actually converge to, and what does it take to balance the cells and not just
burn charge?

## Approach

`balance.py` integrates the string over whole orbits (numba, 10 s BMS update).
Cells are OCV(SOC) from a monotone PCHIP table plus R0. With the bleed
resistor across the terminals,

    V = OCV + R0 (I - V/Rb)   ->   V = g (OCV + R0 I),   g = 1 / (1 + R0/Rb)

so the string stays linear in the series current: CV solves
`sum g_i (OCV_i + R0_i I) = V_lim`, the eclipse solves
`P = I_d (E - Rs I_d)` for the discharge current. Each cell integrates
`dq_i/dt = I - V_i b_i / Rb - I_leak,i` with the currents held over the
update, and the balance flag `b_i` comes from the previous update's voltages.

Policies, all "bleed if more than delta above the lowest":

| policy | compares | when |
|---|---|---|
| `cv` | terminal voltage | CV taper only |
| `charge` | terminal voltage | all sunlit charging |
| `ocv` | `V - R0_est I_cell` | all sunlit charging |
| `ocv-cv` | `V - R0_est I_cell` | CV taper only |

Relations used as checks:

- Series current is common, so without balancing
  `q_i - q_j` drifts by exactly `-(I_leak,i - I_leak,j) t`.
- String capacity from a state `q`: charge stops at the first full cell,
  discharge at the first empty one, so `Q_use = min q_i + min (C_j - q_j)`,
  which is `min C` for cells aligned at any common SOC.
- Periodic steady state: every cell loses charge at the same rate, so
  `bleed_i + leak_i` is equal across cells. The least a balancer can bleed is
  `I_leak,max - I_leak,i` (0.98 mA total here); anything above that is a
  common-mode loss.
- Deadband: an ideal balancer leaves a top-of-charge spread of `delta / k`,
  `k = dOCV/dSOC` at the top (0.919 V/unit here).
- Capacity spread: aligned at the top, cell `i` sits at
  `s_top - Q_rem(t)/C_i`, so a pair's OCV difference swings by `W_ij` across
  the balancing window. No alignment keeps the pair inside `+-delta` unless
  `delta >= W/2`; below that the balancer bleeds cells in turn.
- Recovery: an offset `dQ` takes `dQ / ((V/Rb) t_window)` orbits if the bleed
  runs for the whole taper.

## Results

Hand check on the eclipse: OCV at mid-eclipse SOC 3.967 V, 10 W per cell
through 40 mohm gives 2.588 A and 1509.9 mAh against 1510.5 mAh simulated.

**No balancing.** The drift equals the leak mismatch times time to 3e-10 Ah
over a year. Top-of-charge SOC spreads to 9 % in 90 days and 38 % in a year;
usable capacity falls from 4.905 to 3.03 Ah. The least-leaky cell passes
100 % SOC (4.20 V open circuit) on day 215 while the string sits at its
32.8 V limit the whole time: the charger can't see it. (Holding the mean SOC
fixed predicts day 187; the string limit really holds the sum of voltages and
the climbing cell is on the steep end of the curve.)

**Steady state, 120 days, Rb = 100 ohm:**

| policy | delta | top SOC spread | usable Ah | bleed mA | x ideal |
|---|---|---|---|---|---|
| cv | 5 mV | 1.15 % | 4.864 | 19.9 | 20 |
| cv | 2 mV | 0.97 % | 4.868 | 33.3 | 34 |
| charge | 5 mV | 2.06 % | 4.837 | 63.8 | 65 |
| charge | 2 mV | 2.38 % | 4.811 | 89.1 | 91 |
| ocv | 5 mV | 0.55 % | 4.905 | 0.98 | 1.0 |
| ocv | 2 mV | 0.22 % | 4.905 | 58.8 | 60 |
| ocv-cv | 2 mV | 0.22 % | 4.905 | 0.98 | 1.0 |

- **Terminal-voltage balancing balances IR, not charge.** At CV entry 2 A
  across the R0 spread is 22 mV, far over `delta`, so high-R cells bleed early
  in the taper and high-SOC cells late. At 5 mV every cell bleeds for 9-32 %
  of the sunlit time, 20-90x the charge the leak mismatch needs, and the
  string still sits 1-2.4 % apart and loses 37-94 mAh of capacity.
  Tightening `delta` mostly raises the bleed. With all R0 set equal the same
  `cv` balancer bleeds exactly the ideal amount: the IR spread is the whole
  cause.
- **Compensating IR exposes the capacity spread.** Subtracting `R0 I` fixes it
  at 5 mV but the whole-charge `ocv` balancer fights again below
  `W/2 = 4.85 mV` (simulated onset 4.97 mV), because cells of different
  capacity only share a SOC at one point of the charge. Restricting it to the
  taper shrinks the window to 0.42 Ah of charge and the threshold to 1.17 mV
  (onset 1.27 mV). With equal capacities the whole-charge balancer is ideal
  at 1 mV.
- **ocv-cv at 2 mV** bleeds `I_leak,max - I_leak,i` to 1e-6 A, holds the
  spread at 0.216 % against `delta / k = 0.218 %` and delivers the weakest
  cell's capacity. A 5 mV deadband is also ideal in bleed, but 0.54 % of
  spread can land the weakest cell off the top and cost 9 mAh.
- **R0 has to be known per cell.** At 2 mV an R0 estimate off by +-5 %
  (2 mohm, 4 mV at 2 A) already bleeds 28x ideal; +-20 % or a single nominal
  R0 puts it back near the raw `cv` result. Either estimate R0 per cell
  (the eclipse step gives it) or open `delta` past `I dR_est`.
- **Sizing Rb is a recovery question.** Holding balance needs well under 1 mA.
  An 8 % step on one cell clears to 1 % in 7 / 21 / 67 / 216 orbits for
  33 / 100 / 330 / 1000 ohm against 5.5 / 19.4 / 67.0 / 205.7 from the
  full-taper estimate; a low cell takes the same time but all seven others
  bleed. 100 ohm recovers a day and a half and dissipates 0.17 W per cell
  while on.

Step size: between 20, 10 and 5 s updates the ocv-cv spread moves 1.5 %, its
bleed not at all, and the cv bleed 4 % (20 to 10 s) then 0.05 %.

## Run

    pip install numpy scipy numba pytest
    python3 study.py          # sample_output.txt
    python3 -m pytest -q      # 18 tests

Tests: numba OCV kernel vs scipy PCHIP and its inverse; capacity formula vs
a coulomb count; exact unbalanced drift; per-cell charge ledger to 1e-9 Ah
for every policy; equal loss rate in steady state; ideal bleed, `delta / k`
spread and `min C` capacity for `ocv-cv`; the R0-equal control; the `W/2`
threshold bracketing the onset within +-20 %; recovery within 10 % of the
estimate; step-size convergence.

## Sample output

    Balancing policies, steady state after 120 days (Rb = 100 ohm)
    policy   delta   top SOC spread  max top SOC  usable Ah   bleed mA  x ideal   bleed W
    cv         5 mV       1.15%       0.9132     4.8636     19.93    20.3   0.0797
    charge     5 mV       2.06%       0.9178     4.8366     63.81    65.1   0.2552
    ocv        2 mV       0.22%       0.9094     4.9050     58.77    60.0   0.2351
    ocv-cv     2 mV       0.22%       0.9103     4.9050      0.98     1.0   0.0039

    ocv    : predicted delta* = W/2 = 4.851 mV, simulated onset of excess bleed 4.966..4.968 mV
    ocv-cv : predicted delta* = W/2 = 1.169 mV, simulated onset of excess bleed 1.265..1.266 mV

Full run in `sample_output.txt`.
