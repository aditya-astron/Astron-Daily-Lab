# 110 - RTG thermoelectric leg design with temperature-dependent properties

## Problem

An RTG converts about 2 kW of decay heat through a few hundred PbTe/TAGS
unicouples between a hot shoe near 811 K and a radiator-side cold junction
near 483 K. The textbook result

    eta_max = (dT/Th) (M - 1) / (M + Tc/Th),   M = sqrt(1 + Z Tm)

assumes constant properties. Real legs see Seebeck, resistivity and
conductivity change by factors of 2-4 across the leg, which brings in
Thomson heat, shifts the optimal current, and makes segmentation (a
Bi2Te3 cold section under the PbTe/TAGS) worth doing only below some cold
side temperature. How far off are the constant-property estimates, what
does the couple look like at its true optimum, and where should the cold
side run once the radiator mass is counted?

## Approach

Steady 1D leg, current density J, hot end at x = 0:

    q = alpha T J - kappa dT/dx           (energy flux)
    dq/dx = rho J^2 + alpha J dT/dx       (= J E)

Thomson heat is never added by hand; it falls out of `dq/dx` because alpha
depends on T. Two independent solvers:

- **x-domain shooting** on (T, q): guess q at the hot end, integrate with
  DOP853, Brent on T(L) = Tc. Segment interfaces are located by events.
- **Snyder reduced variables**, with T as the coordinate. With
  `u = J / (-kappa T')` and `Phi = alpha T + 1/u` (so `q = J Phi`):

      d(1/u)/dT = -T dalpha/dT - rho kappa u
      J L       = int_Tc^Th kappa u dT
      eta       = (Phi_h - Phi_c) / Phi_h

  Maximum leg efficiency is a 1D search on u at the hot end with no length
  in it. At a segment interface Phi is continuous, so 1/u jumps by
  `(alpha_hot - alpha_cold) T`, which is the interface Peltier heat.

For a couple carrying one current `I = Jp Ap = Jn An`, every flux is
`I Phi`, so

    eta_couple = (dPhi_p + dPhi_n) / (Phi_hp + Phi_hn)

independent of length and areas. The optimum is a 2D search over the two
hot-end u values, and the area ratio follows from `An/Ap = (JL)_p/(JL)_n`.

Material properties are smooth illustrative fits shaped like PbTe-n,
TAGS-p and Bi2Te3-p/n (peak zT about 1.1-1.2 hot, 0.8-0.95 at 300 K, with
bipolar roll-off). They are not vendor data.

## Verification (`test_teg.py`)

- Constant properties: both solvers reproduce the closed-form q_h, q_c,
  voltage and resistance to 1e-10; the maximum efficiency matches the
  `M` formula to 1e-14, and the optimal current to `J L = alpha dT /
  (rho (1 + M))`.
- Variable-property and segmented legs: the u and x formulations agree on
  q_h, q_c, V and resistance to 1.6e-11.
- Energy: `J V = q_h - q_c` to 1e-9 with Thomson and interface Peltier
  heat both present.
- A second-order finite-difference solve of
  `(kappa T')' + rho J^2 - J T alpha' T' = 0` converges to the shooting
  profile at order 2.000 (1.8e-3 K at N = 20 to 2.8e-5 K at N = 160).
- The couple Phi identity matches a full geometry solve (x-domain legs,
  areas from the derived ratio) to 1e-9.
- An interface placed above Th collapses to the single-material leg.

## Results

At 811 / 483 K:

- Constant-property estimates are optimistic by 0.4-4.4 %: zT at the mean
  temperature +2.0 / +1.8 % (p / n), averaged properties +1.7 / +0.4 %,
  averaged zT +2.7 / +4.4 %.
- Couple optimum 6.546 %, between the p leg alone (6.986 %) and n leg
  alone (6.090 %). The constant-property area rule gives An/Ap 0.9023 vs
  0.8978 exact, and the load ratio is 1.340 vs `sqrt(1 + Z Tm)` = 1.312.
- With 5 mm legs and 2000 W through the couples, 425 couples in series
  give 28 V at maximum efficiency (65.9 mV each), Ap 20.6 mm^2,
  An 18.5 mm^2, 4.67 A, 130.9 W. Hot-shoe bypass heat and contact
  resistance are not modelled, so this is an upper bound.

Segmentation: the efficiency-optimal interface sits at 486-495 K (p) and
497-505 K (n), within 5 K and 9-16 K of the zT crossovers (490.3 / 513.8 K). The
compatibility factors at the interface differ by only 0.69-0.76x, well
inside Snyder's factor-of-two limit, which is why the zT rule works here.
The segment adds 2.98 points at Tc = 300 K (9.03 to 12.01 %), 0.88 at
400 K and fades out by 480 K.

Cold-side trade with a 5.7 kg/kWt heat source and a 4 kg/m^2 radiator at
emissivity 0.85: radiator specific power peaks near 650 K (311 W_e/m^2),
but system mass per watt is minimised at Tc = 394 K, 99.7 g/W_e at
8.88 %, against 108.9 g/W_e at the 483 K baseline. The segmented couple
is what makes the colder radiator pay.

## Run

    pip install numpy scipy pytest
    python3 -m pytest -q test_teg.py     # ~2 s
    python3 study.py                     # ~12 s, output in sample_output.txt

## Sample output

```
2. Unicouple at maximum efficiency
   eta = 6.546 %  (p leg alone 6.986 %, n leg alone 6.090 %)
   An/Ap = 0.8978  (constant-property sqrt(rho_n k_p / rho_p k_n) = 0.9023)
   425 couples in series for 28 V at max efficiency, 65.91 mV each
   L = 5.0 mm legs: Ap = 20.59 mm^2, An = 18.48 mm^2, I = 4.674 A
   x-domain check on that geometry: eta = 6.5457 %, P = 130.91 W, Qh = 2000.00 W
   load ratio R_L/R_int = 1.3403  (constant-property sqrt(1 + Z Tm) = 1.3120)

4. Heat source (5.7 kg/kWt) + radiator (4 kg/m^2) mass per W_e
   Tc   300 K: eta 12.009 %,   53.3 W_e/m^2,  122.5 g/W_e
   Tc   400 K: eta  8.679 %,  117.3 W_e/m^2,   99.8 g/W_e
   Tc   483 K: eta  6.546 %,  183.7 W_e/m^2,  108.9 g/W_e
   Tc   650 K: eta  3.488 %,  311.0 W_e/m^2,  176.3 g/W_e
   minimum 99.7 g/W_e at Tc = 394 K (eta 8.88 %, 113 W_e/m^2)
```

## Files

- `teg.py` - materials, both leg solvers, closed forms, couple optimiser
- `study.py` - the design study above
- `test_teg.py` - verification
- `sample_output.txt` - full study output
