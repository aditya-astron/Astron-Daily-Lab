# 127 - Energy-optimal lunar rover traverse with regenerative braking

A 250 kg battery-electric rover has to get from a lander on a 120 m mesa to a
science site at the east foot of a 320 m massif, 3.5 km away. It can climb
straight over the crest on 17-20 deg flanks, or detour 1.25 km north through
a saddle that only reaches 100 m. The drive motors recover part of the energy
on steep descents. This project plans the route that uses the least battery
energy on a 201 x 201 grid. It shows that regen changes which route is best,
and sizes the pack by the charge needed at the crest, not by the net energy
of the trip.

The algorithmic problem is that descents give **negative edge costs**, so
plain Dijkstra and A* are no longer valid. A finite battery also makes the
cost path-dependent: a full pack throws regen away, and an empty one rules
out the edge.

## Energy model

For a segment with horizontal length `d` and rise `dh`, the wheel work is

    W = m g (crr d + dh)

Rolling resistance acts on the normal load `m g cos(theta)` over the slope
length `d / cos(theta)`, so it scales with the horizontal length. The battery
pays `W / eta_d` when `W >= 0` and receives `eta_r |W|` when `W < 0`.
Regeneration therefore starts only below `-atan(crr)` (-8.53 deg for
crr = 0.15). Segments steeper than 20 deg either way are not traversable.
Parameters: lunar g 1.625 m/s^2, crr 0.15 (loose regolith), eta_d 0.80,
eta_r 0.45.

## Potential shifting makes Dijkstra exact

With `P(h) = -eta_r m g h`, define the reduced cost `c' = c + P(v) - P(u) = c - eta_r m g dh`.
There are three cases:

- `W >= 0`, `dh >= 0`: `c' = (F + G)/eta_d - eta_r G >= F/eta_d >= eta_r F`
- `W >= 0`, `dh < 0`: `c' = (F + G)/eta_d - eta_r G >= eta_r (F + G) - eta_r G = eta_r F`
- `W < 0`: `c' = eta_r (F + G) - eta_r G = eta_r F`

Here `F = m g crr d` and `G = m g dh`. So `c' >= eta_r m g crr d >= 0` on every
edge whenever eta_r <= 1 and eta_d <= 1. Along a path the shifted costs
telescope: `E = sum c' + eta_r m g (h_goal - h_start)`. The offset is
constant, so Dijkstra on `c'` returns the true minimum-energy path. The same
bound gives a consistent A* heuristic,
`h(v) = eta_r m g crr * |v - goal|_horizontal`. Because no closed walk has
negative energy, Bellman-Ford on the raw signed costs serves as the reference
answer. This is the same height-potential trick used for electric-vehicle
routing (Eisner, Funke and Storandt, AAAI 2011).

## Finite battery

Driving an edge maps the charge `b -> min(B, b - c)` and is infeasible if
`b - c < 0`. This map is monotone, so the highest charge at each node is all
that needs to be kept. A label-correcting queue search finds the maximum
arrival charge. It converges because a cycle's unclipped sum is >= 0 and
clipping can only lower it. In the tests this search is checked against
enumerating every simple path, and every walk of up to 9 edges, on random
3 x 3 and 4 x 3 grids.

## Files

- `traverse.hpp`: energy model, grid graph, reduced-cost Dijkstra/A*,
  Bellman-Ford, max-arrival-charge search
- `terrain.hpp`: synthetic terrain (massif with saddle, mesa, 45 simple
  craters with d/D = 0.2, value noise)
- `study.cpp`: the traverse study; writes `routes.csv` for plotting
- `test_traverse.cpp`: verification

## Run

    make test     # verification
    make run      # study (about 1 s)

## Verification (`make test`)

- Segment energies match hand calculations: flat, climb, a mild descent that
  still draws power, a regen descent, zero cost at `tan(theta) = crr`, and
  the slope limit.
- `c' - eta_r m g crr d >= 0` on 92 186 edges (22 794 of them negative) from
  200 random rovers and terrains; the worst case is -5e-12 J (rounding).
- Over 118 random reachable cases, Dijkstra and A* on reduced costs equal
  Bellman-Ford on signed costs to 1.3e-13 m of lift, the telescoping
  identity holds to 9e-13 m, and A* never expands more nodes than Dijkstra.
- Max arrival charge equals brute force in 524 feasible cases and 388
  infeasible ones (difference 3e-16). Walks never beat simple paths. In 16
  cases the best-charge path is not the minimum-energy path. With an
  unbounded pack the result reduces to `b0 - E*`.
- Clean under `-fsanitize=address,undefined`, and builds with both g++ and
  clang++.

## Results (`sample_output.txt`)

| route | length m | climb m | energy Wh (regen) | energy Wh (no regen) |
|---|---|---|---|---|
| shortest distance | 3792 | 303.0 | 76.57 | 83.11 |
| min energy, planned without regen | 4421 | 174.6 | 81.56 | 82.78 |
| min energy, regen-aware | 3794 | 305.7 | **76.55** | 83.09 |

- **Regen flips the route.** Planned without regen, the saddle detour wins by
  only 0.31 Wh (0.4 %) over the crest. Each route's energy is linear in
  eta_r: the crest gives back 14.6 Wh per unit of eta_r and the saddle only
  2.7 Wh. The crossover is at eta_r = 0.026, which a bisection on the full
  planner confirms (0.0261). At eta_r = 0.45 the rover takes the crest and
  uses 6.1 % less energy than the no-regen plan driven by the same rover. A
  planner that ignores regen is choosing between near-equal routes and picks
  the one that wastes it.
- **Search cost.** A* pops 14 917 nodes against 23 360 for Dijkstra (-36 %),
  with identical energies. Here the SPFA Bellman-Ford happens to finish in a
  similar time on this grid, but its worst case is O(VE). The reduced-cost
  search keeps the O(E log V) guarantee.
- **Pack sizing.** The minimum-energy route needs only 76.55 Wh net, but the
  charge reaches its lowest point at the crest, 80.99 Wh below the start.
  Sizing the pack on net energy is therefore 4.4 Wh short. Starting full, the
  descent off the mesa clips 0.22 Wh of regen, so the smallest pack that
  works is 81.21 Wh. The label-correcting search finds a slightly different
  line with a lower peak need (80.91 Wh from a large pack). On this terrain
  the capacity effects are small because regen in 1/6 g with crr 0.15
  recovers at most `eta_r m g (1 - crr cot theta)`, which is about 30 Wh per
  km of drop at 20 deg.

Timings in `sample_output.txt` vary from run to run; everything else is
deterministic (fixed seed, own RNG).
