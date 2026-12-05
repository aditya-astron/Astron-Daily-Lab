# Astron Built this AP
# Project 080 | Rocket propulsion | Hybrid motor port regression and O/F shift
# Author: Aditya (aditya-astron)
# Date: 2026-12-05 IST
"""
Internal ballistics of a single circular-port hybrid grain.

The fuel surface regresses at r = a G^n, where G is a mass flux through the
port. Two closures are common:

  oxidizer-flux law   G = mdot_ox / (pi R^2)            (lumped, no x-dependence)
  total-flux law      G = mdot(x) / (pi R(x)^2)         (fuel added upstream counts)

Oxidizer-flux law, constant mdot_ox. dR/dt = a (mdot_ox/pi)^n R^(-2n) gives

  R(t)^(2n+1) = R0^(2n+1) + (2n+1) a (mdot_ox/pi)^n t                      (1)
  mdot_f      = rho 2 pi R L a (mdot_ox / (pi R^2))^n  ~  R^(1-2n)          (2)
  O/F         = mdot_ox / mdot_f  ~  R^(2n-1) mdot_ox^(1-n)                 (3)

so for n = 1/2 the fuel flow is constant in time and O/F scales with
sqrt(mdot_ox) under throttling; for n > 1/2 the mixture shifts lean in fuel
(O/F rises) as the port opens.

Total-flux law. The port mass flow obeys

  d mdot / dx = 2 pi rho R(x) r(x),   mdot(0) = mdot_ox,
  dR(x)/dt    = a (mdot(x) / (pi R(x)^2))^n

The x-march is solved at every RK4 stage by fixed-point iteration on the
whole station array (trapezoid cumulative sum). The iteration contracts at
roughly n * mdot_f/mdot, so it converges in a handful of sweeps. Fuel
added at station j only flows downstream, so the head end (x = 0) sees
pure oxidizer and follows (1) exactly under either law.

A station that reaches the case radius Rout has burned through to the liner:
its regression stops and it adds no more fuel. The step that crosses Rout is
clipped and the overshoot mass is removed from the fuel counter so the
mass balance stays exact.
"""
import numpy as np

PI = np.pi


def r_closed(t, R0, mdot_ox, a, n):
    """Port radius from (1), oxidizer-flux law, constant oxidizer flow."""
    k = 2.0 * n + 1.0
    return (R0 ** k + k * a * (mdot_ox / PI) ** n * t) ** (1.0 / k)


def mdot_fuel_closed(R, L, rho, mdot_ox, a, n):
    """Fuel flow from (2)."""
    return rho * 2.0 * PI * R * L * a * (mdot_ox / (PI * R * R)) ** n


def r0_for_burnout(Rout, tb, mdot_ox, a, n):
    """Initial radius whose head end reaches Rout exactly at tb, from (1)."""
    k = 2.0 * n + 1.0
    val = Rout ** k - k * a * (mdot_ox / PI) ** n * tb
    if val <= 0.0:
        raise ValueError("web too thin: burns through before tb at any R0")
    return val ** (1.0 / k)


def length_for_of(R0, Rout, tb, mdot_ox, rho, of_target):
    """Grain length giving mean O/F = target when the whole web is consumed
    as a uniform cylinder (the lumped design)."""
    return mdot_ox * tb / (of_target * rho * PI * (Rout ** 2 - R0 ** 2))


class Grain:
    def __init__(self, R0, L, Rout, rho, a, n, law="total", nx=101):
        self.R0, self.L, self.Rout = R0, L, Rout
        self.rho, self.a, self.n, self.law = rho, a, n, law
        self.x = np.linspace(0.0, L, nx)
        self.dx = self.x[1] - self.x[0]
        w = np.full(nx, self.dx)
        w[0] = w[-1] = 0.5 * self.dx
        self.w = w  # trapezoid weights

    def _rate(self, R, mdot_ox, live):
        """Return (dR/dt, fuel mass flow) for station radii R.

        live marks stations that have not burned through; it is fixed over an
        RK4 step so a stage that peeks past Rout does not switch a station off
        mid-step (the clip after the step handles the crossing).
        """
        a, n, rho = self.a, self.n, self.rho
        if self.law == "ox":
            r = a * (mdot_ox / (PI * R * R)) ** n * live
            return r, 2.0 * PI * rho * np.sum(self.w * R * r)
        mdot = np.full_like(R, mdot_ox)
        for _ in range(100):
            r = a * (mdot / (PI * R * R)) ** n * live
            s = 2.0 * PI * rho * R * r
            new = np.empty_like(mdot)
            new[0] = mdot_ox
            new[1:] = mdot_ox + np.cumsum(0.5 * self.dx * (s[1:] + s[:-1]))
            done = np.max(np.abs(new - mdot)) <= 1e-15 * mdot_ox
            mdot = new
            if done:
                break
        r = a * (mdot / (PI * R * R)) ** n * live
        return r, mdot[-1] - mdot_ox

    def _step(self, R, t, dt, mox, live):
        m1, m2, m3 = mox(t), mox(t + 0.5 * dt), mox(t + dt)
        k1, f1 = self._rate(R, m1, live)
        k2, f2 = self._rate(R + 0.5 * dt * k1, m2, live)
        k3, f3 = self._rate(R + 0.5 * dt * k2, m2, live)
        k4, f4 = self._rate(R + dt * k3, m3, live)
        Rn = R + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        mf = dt / 6.0 * (f1 + 2 * f2 + 2 * f3 + f4)
        mo = dt / 6.0 * (m1 + 4 * m2 + m3)
        return Rn, mf, mo, f1

    def burn(self, mox, tb, dt, R_init=None, stop_at_burnthrough=False):
        """Forward burn with RK4 in time.

        mox: callable t -> oxidizer flow [kg/s]. R_init: initial station radii
        (default uniform R0). With stop_at_burnthrough the oxidizer valve closes
        when the first station reaches Rout, leaving an unburned sliver.
        """
        R = np.full_like(self.x, self.R0) if R_init is None else np.array(R_init, float)
        R_start = R.copy()
        steps = int(round(tb / dt))
        dt = tb / steps
        t = mf_total = ox_total = 0.0
        ts, ofs, exposed = [], [], []
        t_bt = None
        for _ in range(steps):
            live = R < self.Rout
            Rn, mf, mo, f_now = self._step(R, t, dt, mox, live)
            ts.append(t)
            ofs.append(mox(t) / f_now if f_now > 0 else np.inf)
            exposed.append(np.sum(self.w[~live]) / self.L)
            over = Rn > self.Rout
            if over.any():
                if t_bt is None:
                    frac = np.min((self.Rout - R[over]) / (Rn[over] - R[over]))
                    t_bt = t + frac * dt
                    if stop_at_burnthrough:
                        # finish the burn at t_bt with a partial step
                        Rn, mf, mo, _ = self._step(R, t, frac * dt, mox, live)
                        mf_total += mf
                        ox_total += mo
                        R = np.minimum(Rn, self.Rout)
                        t = t_bt
                        break
                mf -= self.rho * PI * np.sum(self.w[over] * (Rn[over] ** 2 - self.Rout ** 2))
                Rn[over] = self.Rout
            R = Rn
            mf_total += mf
            ox_total += mo
            t += dt
        consumed = self.rho * PI * np.sum(self.w * (R ** 2 - R_start ** 2))
        loaded = self.rho * PI * np.sum(self.w * (self.Rout ** 2 - R_start ** 2))
        return {
            "R": R, "t": np.array(ts), "of": np.array(ofs), "exposed": np.array(exposed),
            "t_end": t, "fuel_integrated": mf_total, "fuel_geometric": consumed,
            "fuel_loaded": loaded, "ox_total": ox_total,
            "of_mean": ox_total / consumed, "t_burnthrough": t_bt,
        }

    def uniform_burnout_profile(self, mox, tb, dt):
        """Initial port radius R0(x) that reaches Rout at every station at
        exactly tb: integrate the port equations backward from R = Rout."""
        R = np.full_like(self.x, self.Rout)
        steps = int(round(tb / dt))
        h = -tb / steps
        t = tb
        live = np.ones_like(R, dtype=bool)
        for _ in range(steps):
            R, _, _, _ = self._step(R, t, h, mox, live)
            t += h
        return R
