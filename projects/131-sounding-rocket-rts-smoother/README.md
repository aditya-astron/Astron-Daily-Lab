# 131 - Sounding-rocket trajectory reconstruction across a GPS outage

**Domain:** Kalman filtering and sensor fusion  **Language:** Python (numpy, scipy)

## Problem

A sounding rocket carries an accelerometer and a GPS receiver. The receiver
loses lock at liftoff (jerk, plume, dynamics past its tracking loops) and
needs about a minute to come back, so the whole boost and the first part of
the coast happen with inertial data only. The real-time filter's altitude
error at reacquisition is what the flight computer lives with, but the
science team wants the best trajectory for the full flight afterwards. Questions:

- How large is the real-time error at reacquisition, and which accelerometer
  error drives it?
- How much does a fixed-interval Rauch-Tung-Striebel (RTS) smoother recover
  inside the outage, using the GPS that comes after it?
- What do pad dwell, lock-loss time and outage length change?

## Model

Vertical channel, state z = [h, v, b, s] (altitude, velocity, accelerometer
bias, scale-factor error). The accelerometer reads

    f_meas = (f_true + b + n) / (1 - s)
    h'' = f_true - g(h) = f_meas - s f_meas - b - n - g0 + (2 g0 / Re) h

with the gravity gradient linearised, g(h) = g0 (1 - 2h/Re). Treating f_meas
as a known input, every term is linear in z, so the system is affine
time-varying and the Kalman filter and RTS smoother are exact. The 2 g0/Re
term is the unstable inertial vertical channel, time constant
sqrt(Re / 2 g0) = 570 s, negligible over a one-minute gap (cosh = 1.006).

Noise: velocity random walk 0.3 m/s/sqrt(h), bias random walk 3e-5 m/s^2/sqrt(s),
priors 5 mg bias and 3000 ppm scale factor. GPS at 1 Hz, 8 m and 0.15 m/s.
Flight: 120 s on the pad (f = g0), 12 s boost at 100 m/s^2, ballistic coast to
66.2 km apogee at T+122 s, record ends 40 s after apogee. Truth is drawn from
the same discrete model, so the filter is exactly matched and its covariance
can be checked by Monte Carlo.

Discretization is exact per interval (ZOH input): Van Loan's block matrix
exponential gives Phi and Qd, a second exponential gives the affine term.

Filter: Joseph-form update. Smoother:

    C_k  = Pf_k Phi_k^T Pp_{k+1}^-1
    xs_k = xf_k + C_k (xs_{k+1} - xp_{k+1})
    Ps_k = Pf_k + C_k (Ps_{k+1} - Pp_{k+1}) C_k^T

## Verification (test_rts.py)

- Van Loan Q equals q[[T^3/3, T^2/2],[T^2/2, T]] for a double integrator, and
  the h-v block of Phi equals the cosh/sinh closed form of the vertical channel.
- The RTS smoother equals an independent batch solution (all states stacked,
  dynamics as whitened pseudo-measurements, solved by QR): means agree to
  7e-8 sigma, sigmas to 4e-12.
- Smoother covariance never exceeds the filter's (Pf - Ps is PSD at every step).
- With position and velocity pinned at both ends of a gap of length T, the
  smoothed variances match the integrated Brownian bridge derived with sympy:
  Var h = q t^3 (T-t)^3 / (3 T^3), Var v = q t (T-t)(T^2 - 3Tt + 3t^2)/T^3,
  q T^3 / 192 at mid-gap.
- 300-run Monte Carlo NEES equals 4 within chi-square bounds for both filter
  and smoother at selected epochs.

## Results (study.py)

- Real-time filter: 70.7 m and 0.80 m/s altitude/velocity sigma just before
  reacquisition (Monte Carlo RMS 68.7 m over 500 runs). The smoother's worst
  point inside the outage is 1.01 m (Monte Carlo 1.01 m) and 0.035 m/s, a 70x
  improvement. It is set by the GPS noise at the outage edges, not by the
  inertial drift in the middle (the VRW bridge alone is 0.18 m).
- The pad cannot separate bias from scale factor: it sees only b + g0 s
  (correlation -0.9997 at liftoff), so the scale factor is still 2586 ppm
  when the motor lights. With b + g0 s pinned the acceleration error is
  s (f - g0): positive through boost, -g0 s in coast. Integrating that from
  the last fix with the filter's 1420 ppm gives 62.9 m and 0.67 m/s, against
  the filter's 70.7 m and 0.80 m/s.
- Removing the scale-factor error drops the filter to 3.8 m; removing the
  bias drops it to 6.2 m (either one breaks the confounding); removing the
  random walk changes nothing. A 100 ppm ground calibration gets 6.3 m.
- Every second of GPS under thrust is worth a lot: lock lost at T+0 or T+1
  gives 129.7 m, at T+2 70.7 m, T+4 22.4 m, T+8 7.3 m. The fix at T+0 is at
  ignition and sees no thrust yet.
- The outage error stops growing near T+113 s, where the boost velocity error
  (f - g0) s t_burn is cancelled by -g0 s of coast (90.4 m at T+100,
  92.5 m at T+140). The smoother stays at 0.8-1.9 m throughout.
- Pad dwell barely matters for the filter (73 m at 5 s, 70.7 m at 600 s)
  because the combination b + g0 s is learned in a few seconds; it matters
  more for the smoother (1.54 m vs 1.00 m) through the pre-launch position.

## Run

    pip install numpy scipy pytest
    python3 -m pytest -q test_rts.py     # about 2 s
    python3 study.py                     # about 45 s, output in sample_output.txt

## Sample output

    Nominal: 120 s pad, GPS lost T+2 s, reacquired T+65 s (1 Hz, 8 m / 0.15 m/s)
      filter    sigma_h just before reacquisition    70.73 m   sigma_v  0.802 m/s
      smoother  peak sigma_h inside the outage        1.01 m   at T+4.6 s, peak sigma_v  0.035 m/s
      ...
    Lock-loss time (reacquired T+65 s):
        lost [s]  sigma_s [ppm] filter h end  smoother peak
               0           2586     129.70 m         1.03 m
               2           1420      70.73 m         1.01 m
               8            158       7.25 m         0.95 m
