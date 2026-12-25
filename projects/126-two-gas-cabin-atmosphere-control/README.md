# 126 - Two-gas atmosphere control for an 8.2 psia / 34 % O2 exploration cabin

Exploration vehicles that support frequent EVA run a reduced-pressure,
O2-enriched cabin (8.2 psia, 34 % O2) so suited crew need little or no
prebreathe. The cabin is held by two makeup loops: an O2 valve keeps ppO2 in
a band, and an N2 valve keeps total pressure in a band. This project models
that controller exactly over a 30-day, 4-crew mission. It checks the
hypoxia margin of the atmosphere, sizes the makeup gas against the leak
rate, and shows why one premixed makeup gas cannot replace the two loops in
a tight cabin.

Baseline: 60 m^3 free volume, 295 K, 4 crew at 0.84 kg O2 per crew-day,
bulk leakage 0.1 % of the gas inventory per day, ppO2 band 19.22 +- 0.30 kPa,
total pressure band 8.2 +- 0.1 psia, 0.25 g/s makeup valves.

## Model

    dnO/dt = vO qO - m - lam nO          P    = k (nO + nN),  k = R T / V
    dnN/dt = vN qN     - lam nN          ppO2 = k nO

Leakage removes gas at cabin composition, so every species decays at the
same rate `lam`. Each mole count, and their sum, therefore follows

    n(t) = a + (n0 - a) e^{-lam t},       a = (inflow - sink) / lam

and each threshold crossing has a closed-form time
`t = -ln((n* - a)/(n0 - a)) / lam`. The simulator jumps from event to event
with no ODE integration. The leak loss over a segment is integrated
analytically too, so the O2 and N2 ledgers close exactly. nO does not depend
on nN, so the O2 limit cycle has a constant period, decay plus injection.

Hypoxia: simplified alveolar gas equation with 47 mmHg water vapour at
37 C, PaCO2 40 mmHg, RQ 0.8:

    PAO2 = FiO2 (PB - 47) - PaCO2 / RQ

The equivalent altitude is the ISA altitude at which air gives the same
PAO2.

Premixed makeup (one gas of O2 fraction f holding total pressure): the
steady-state balances `F = lam n + m` and `f F = lam x n + m` give

    x* = f - (1 - f) m / (lam n),      tau = 1 / lam

In a tight cabin `m / (lam n)` is large (76 here). The premix must then be
almost pure O2, and any error in the leak rate is amplified 76 times into
cabin O2 fraction.

## Verification (`test_atmosphere.py`, 10 tests)

- ISA pressures at 1, 5 and 11 km against the 1976 table (3e-5); the
  altitude inverse round-trips.
- Alveolar gas equation by hand: 99.37 mmHg at sea level (textbook ~100).
- The exact event simulator is checked against an independent DOP853 hybrid
  integration with event location over 6 days of a very leaky cabin
  (10 N2 events). Event times agree to 1e-3 s and the final state to 1e-9.
- Mass balance closes to 1e-7 mol over 30 days. Metabolic O2 is 100.8 kg,
  matching 4 x 0.84 x 30.
- The simulated O2 cycle period equals the closed form to 1e-6 s over 181
  cycles, and matches a hand estimate with leak frozen at the band
  midpoint to 1e-5.
- ppO2 stays inside its band. P never drops below the N2 band and
  overshoots it by at most one ppO2 band width. FiO2 stays below 35 %.
- Premix: the f to x* round trip, and the no-crew limit x* = f. The
  bang-bang premix simulation follows x* at the instantaneous pressure
  within 1e-3 after 6000 days and follows the 1/lam lag at day 300. A
  cabin leaking half the design rate runs out of O2.

## Results (`sample_output.txt`)

- 8.2 psia / 34 % gives PAO2 78.2 mmHg, the same as air at about 1.2 km.
  That is slightly better than the 10.2 psia / 26.5 % staging atmosphere
  (77.3 mmHg). Without O2 enrichment, 8.2 psia would give 29 mmHg (4.6 km
  equivalent). The worst controller corner (ppO2 low at P high) still gives
  76.4 mmHg.
- The O2 loop cycles every 3.956 h (3.34 h decay, 37 min injection). At
  0.1 %/day leak, the N2 loop fires once in 30 days. The envelope is
  P 55.85 to 57.25 kPa and FiO2 33.4 to 34.6 %.
- Makeup for 30 days is 101.3 kg O2, almost all metabolic. N2 is under
  1 kg at 0.1 %/day and 7.4 kg at 1 %/day. Leak-rate uncertainty matters
  for N2, not for O2.
- Premix sized for 34 % needs 99.14 % O2. If the true leak is 2x the
  estimate, the cabin climbs to 44 % O2 by day 180 (flammability). At 0.5x
  it falls to 28 % by day 180 and toward zero after that. The 30-day drift
  is only about 1 point, which hides the problem on short missions.

## Design notes

- Set the N2 upper threshold at least one ppO2 band width below the
  relief or structural limit. An O2 injection that starts just after an
  N2 fill adds its full band on top.
- Two independent loops are robust because nO is decoupled from the leak
  estimate. Leak only changes how much N2 is used.

## Run

    pip install numpy scipy pytest
    python3 study.py
    python3 -m pytest -q

## Files

- `atmosphere.py`: exact hybrid model, hypoxia functions, premix analysis
- `study.py`: design study printing the tables above
- `test_atmosphere.py`: verification
- `sample_output.txt`: output of `study.py`
