# 099 - Magnetic Momentum Unloading of Reaction Wheels in LEO

## Problem

An inertially pointed LEO spacecraft picks up secular momentum from solar
pressure and the mean of the gravity-gradient torque, and the wheels store it
until they saturate. Magnetorquers can only push perpendicular to the local
field, so at any instant one direction cannot be unloaded; it works only
because B turns round the orbit. Goals:

- get the orbit-averaged unloading dynamics in closed form and see how they
  depend on inclination
- find the true decay rates of the time-periodic loop (Floquet) and
  compare them with the averaged model at low gain and an asymptote at high gain
- see how far the averaged model is off on the steady-state momentum
- choose a gain for a 600 km SSO microsatellite with a 5 A m^2 torquer
  limit, checked against a tilted dipole that rotates with Earth

## Approach and equations

**Control law.** Cross-product law on the stored momentum h (inertial frame):

    m = k (h x B),   tau = m x B = -k (|B|^2 I - B B^T) h = -k S(t) h

When a torquer axis saturates, the whole dipole vector is scaled down, so
the torque stays perpendicular to B.

**Averaged loop.** Centred dipole B = Bs [3 (m.r) r - m], Bs = B0 (Re/r)^3.
On a circular orbit with node vector p, in-plane q and argument of latitude u,
B/Bs = -3 sin i sin u r + z. Averaging over u:

    <B B^T>/Bs^2 = z z^T + (9/8) sin^2 i (p p^T + 3 q q^T) - (3/2) sin i (q z^T + z q^T)
    <|B|^2>/Bs^2 = 1 + (3/2) sin^2 i
    Abar = <|B|^2> I - <B B^T>,   dh/dt = -k Abar h + tau_d

For a polar orbit Abar/Bs^2 = diag(11/8, 5/2, 9/8). In an equatorial orbit B
always lies along the orbit normal, and that axis is never unloaded
(eigenvalue 0).

**Floquet.** With u as the time variable, dh/du = -eps S(u)/Bs^2 h + tau/n, where
eps = k Bs^2 / n. The monodromy matrix comes from a 4th-order Magnus
product. Decay rate = -ln|mu| / 2 pi per radian. Checks: Liouville
det Phi = exp(-4 pi eps <|B|^2>), and 4th-order convergence.

**High-gain limit.** For eps >> 1, h is pinned along B. Write
h = c bhat + d with d perpendicular to B. The fast part settles at
d = -c bhat'/(eps |B|^2), and projecting onto bhat gives
c' = -c |bhat'|^2/(eps |B|^2). So the slowest rate tends to G/eps with
G = <|bhat'|^2/|B|^2>. For a polar orbit, with x = 1 + 3 sin^2 u,
G = <(x+2)^2/x^3> = 171/64. This uses <1/(a + 3 sin^2)> = (a(a+3))^(-1/2)
and its derivatives in a.

**Periodic steady state.** For a constant or orbit-periodic disturbance,
h(0) = (I - Phi)^-1 times the forced response over one orbit. Its orbit mean is
compared with the averaged prediction Abar^-1 tau / k.

## Results (sample_output.txt)

- The closed-form average matches quadrature to 6e-15. Slowest eigenvalue of
  Abar/Bs^2: 0.49 at 28.5 deg, 0.97 at 51.6 deg, 1.119 at 97.8 deg.
  At low inclination the slowest direction is the orbit normal.
- Floquet rates follow eps lambda_min at low gain (0.01119 vs 0.01119 at eps
  0.01). They follow G/eps at high gain (0.05306 vs 0.05299 at eps 50,
  G = 2.6495 for the SSO, 171/64 reproduced to 1e-15 for polar).
  The slowest rate peaks at eps* = 0.963 (1.198/rad, one e-fold in 0.13 orbit),
  exactly where the slow complex pair of multipliers splits into a real
  pair. It is a cusp: 10 % more gain loses 29 % of the rate.
- The averaged model's steady-state mean error is O(eps): 0.47 % at eps 0.01,
  4.7 % at 0.1, 46 % at 1.
- 600 km SSO, J with small products of inertia, 4 uN m solar torque:
  0.42 N m s/day builds up with no control. The exact periodic mean
  (aligned dipole) matches the tilted, Earth-rotating simulation to within
  1 %, while averaging underestimates by 2-49 % as gain grows. The
  steady-state dipole is 0.25-0.33 A m^2 at every gain, because it is set by
  |tau|/|B|, not by k. The gain only sets the residual momentum and
  the transient.
- Dumping 0.08 N m s to 1 % (no disturbance, tilted field, saturation on)
  is fastest at eps = 0.8 (0.75 orbit, matching the Floquet estimate 0.74).
  eps* is slower (0.88 vs 0.61 predicted) because a nearly defective
  multiplier pair adds a secular factor. Above eps 2 the 5 A m^2 limit
  saturates. Recommended: eps = 0.8, k = 1.65e6 /(T^2 s), with a
  2.5 A m^2 peak and 4.6 mN m s mean residual.

## How to run

    python3 study.py          # about 1.5 minutes, writes the tables above
    python3 -m pytest -q      # 10 checks, a few seconds

Needs numpy and scipy (tested with numpy 2.5, scipy 1.18).

## Sample output (excerpt)

    B. Floquet decay rates per radian, i = 97.79 deg
       fastest slowest-mode decay: eps* = 0.963, rate 1.1979/rad = e-fold in 0.133 orbit
       the peak is the point where the slow complex pair splits; 10 % more gain drops the rate to 0.8559/rad (0.71x)

          eps     k [1/(T^2 s)]     avg      floq      sim     max|h| d2  max|m| d1  max|m| d2  1 % dump  Floquet est [orbits]
         0.800     1.6545e+06   0.00408  0.00454  0.00457   0.00609     2.469      0.254      0.75       0.74
         0.963     1.9920e+06   0.00339  0.00387  0.00388   0.00534     2.937      0.248      0.88       0.61
