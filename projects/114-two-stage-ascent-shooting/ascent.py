# Astron Built this AP
# Project 114 | Rocket propulsion and staging | Two-stage ascent to a 200 km circular orbit
# Author: Aditya (aditya-astron)
# Date: 2026-12-17 IST
"""
Planar point-mass ascent of a two-stage kerosene/LOX launcher.

Stage 1 flies vertical rise -> constant-attitude pitch-over -> zero-alpha
gravity turn (thrust along the air-relative velocity). Stage 2 flies a
linear-tangent law tan(theta) = a - b*t, theta measured from the local
horizontal. For a given pitch-over angle, (a, b, t_burn2) are solved by
trust-region least-squares shooting so that cutoff lands exactly on a 200 km circular orbit.
Sweeping the pitch-over angle then picks the trajectory that leaves the most
propellant in stage 2.

The equations are integrated in inertial polar coordinates (r, phi, vr, vt, m).
Earth rotation enters through the initial velocity and the co-rotating air,
using the in-plane rate omega*cos(lat) for a due-east launch. Alongside the
state, the integrator carries the velocity-loss integrals, which split the
inertial speed change exactly:

    v_f - v_0 = dv_ideal - L_pressure - L_steering - L_drag - L_gravity

dv_ideal = int Tvac/m dt     (equals the Tsiolkovsky sum)
L_press  = int (Tvac - T)/m dt
L_steer  = int T/m (1 - cos alpha) dt   (alpha: thrust vs inertial velocity)
L_drag   = int (D . V/|V|)/m dt
L_grav   = int g sin(gamma) dt
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

G0 = 9.80665
MU = 3.986004418e14
RE = 6378137.0
OMEGA_E = 7.2921159e-5

# ---------------------------------------------------------------------------
# US Standard Atmosphere 1976, 0 to 86 km (geopotential layers)
# ---------------------------------------------------------------------------
_R_AIR = 8314.32 / 28.9644  # US76: R* / M0
_HB = np.array([0.0, 11e3, 20e3, 32e3, 47e3, 51e3, 71e3, 84.852e3])
_LB = np.array([-6.5e-3, 0.0, 1.0e-3, 2.8e-3, 0.0, -2.8e-3, -2.0e-3, 0.0])
_TB = np.empty(8)
_PB = np.empty(8)
_TB[0], _PB[0] = 288.15, 101325.0
_R0_GEOPOT = 6356766.0
for _i in range(1, 8):
    dh = _HB[_i] - _HB[_i - 1]
    T0, L = _TB[_i - 1], _LB[_i - 1]
    _TB[_i] = T0 + L * dh
    if L == 0.0:
        _PB[_i] = _PB[_i - 1] * np.exp(-G0 * dh / (_R_AIR * T0))
    else:
        _PB[_i] = _PB[_i - 1] * (_TB[_i] / T0) ** (-G0 / (_R_AIR * L))


def atmosphere(z):
    """Return (T [K], p [Pa], rho [kg/m^3]) at geometric altitude z [m].

    Above 84.852 km geopotential the last isothermal layer is extended; the
    density there is below 1e-5 kg/m^3 and drag is negligible for ascent.
    """
    z = max(z, 0.0)
    h = _R0_GEOPOT * z / (_R0_GEOPOT + z)
    i = min(np.searchsorted(_HB, h, side="right") - 1, 7)
    dh = h - _HB[i]
    T0, L, p0 = _TB[i], _LB[i], _PB[i]
    if L == 0.0 or i == 7:
        T = T0
        p = p0 * np.exp(-G0 * dh / (_R_AIR * T0))
    else:
        T = T0 + L * dh
        p = p0 * (T / T0) ** (-G0 / (_R_AIR * L))
    return T, p, p / (_R_AIR * T)


# Zero-lift drag coefficient vs Mach for a slender launcher with a fairing.
_CD_M = np.array([0.0, 0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0])
_CD_V = np.array([0.28, 0.28, 0.32, 0.45, 0.50, 0.48, 0.42, 0.36, 0.30, 0.25, 0.22])


def drag_coefficient(mach):
    return np.interp(mach, _CD_M, _CD_V)


# ---------------------------------------------------------------------------
# Vehicle
# ---------------------------------------------------------------------------
class Stage:
    def __init__(self, m_prop, m_dry, thrust_vac, isp_vac, thrust_sl=None):
        self.m_prop = m_prop
        self.m_dry = m_dry
        self.thrust_vac = thrust_vac
        self.isp_vac = isp_vac
        self.mdot = thrust_vac / (isp_vac * G0)
        self.t_burn = m_prop / self.mdot
        # Nozzle exit area from the sea-level thrust: T(p) = Tvac - p*Ae.
        self.ae = 0.0 if thrust_sl is None else (thrust_vac - thrust_sl) / 101325.0

    def thrust(self, p_amb):
        return max(self.thrust_vac - p_amb * self.ae, 0.0)


class Vehicle:
    def __init__(self, s1, s2, payload, diameter, t_vertical=10.0, t_coast=4.0):
        self.s1, self.s2 = s1, s2
        self.payload = payload
        self.area = np.pi * diameter ** 2 / 4
        self.t_vertical = t_vertical
        self.t_coast = t_coast

    @property
    def m0(self):
        return self.s1.m_prop + self.s1.m_dry + self.s2.m_prop + self.s2.m_dry + self.payload

    def tsiolkovsky(self, t_burn2):
        """Ideal vacuum delta-v for a full stage-1 burn and t_burn2 of stage 2."""
        m_after1 = self.m0 - self.s1.m_prop
        m_ign2 = m_after1 - self.s1.m_dry
        dv1 = self.s1.isp_vac * G0 * np.log(self.m0 / m_after1)
        dv2 = self.s2.isp_vac * G0 * np.log(m_ign2 / (m_ign2 - self.s2.mdot * t_burn2))
        return dv1 + dv2


def reference_vehicle(payload=15000.0):
    """Generic medium two-stage kerosene/LOX launcher (not a specific vehicle)."""
    s1 = Stage(m_prop=395e3, m_dry=26e3, thrust_vac=8.20e6, isp_vac=311.0, thrust_sl=7.55e6)
    s2 = Stage(m_prop=92e3, m_dry=4.5e3, thrust_vac=0.934e6, isp_vac=348.0)
    return Vehicle(s1, s2, payload, diameter=3.7)


# ---------------------------------------------------------------------------
# Equations of motion
# ---------------------------------------------------------------------------
# state: r, phi, vr, vt, m, dv_ideal, L_press, L_steer, L_drag, L_grav
N_STATE = 10


class Launch:
    def __init__(self, vehicle, latitude_deg=28.5, h_target=200e3):
        self.veh = vehicle
        self.w = OMEGA_E * np.cos(np.radians(latitude_deg))
        self.r_target = RE + h_target
        self.v_target = np.sqrt(MU / self.r_target)

    def _air(self, y):
        r, _, vr, vt = y[:4]
        return vr, vt - self.w * r  # air-relative velocity (radial, tangential)

    def _rhs(self, t, y, stage, steer):
        r, _, vr, vt, m = y[:5]
        z = r - RE
        T_air, p, rho = atmosphere(z)
        ur, ut = self._air(y)
        vair = np.hypot(ur, ut)
        mach = vair / np.sqrt(1.4 * _R_AIR * T_air)
        dmag = 0.5 * rho * vair ** 2 * drag_coefficient(mach) * self.veh.area
        if vair > 0:
            dr, dt_ = -dmag * ur / vair, -dmag * ut / vair
        else:
            dr = dt_ = 0.0

        if stage is None:
            thrust = tvac = mdot = 0.0
            er, et = 1.0, 0.0
        else:
            thrust, tvac, mdot = stage.thrust(p), stage.thrust_vac, stage.mdot
            er, et = steer(t, y)

        g = MU / r ** 2
        ar = (thrust * er + dr) / m - g + vt ** 2 / r
        at = (thrust * et + dt_) / m - vr * vt / r

        v = np.hypot(vr, vt)
        cos_alpha = (er * vr + et * vt) / v
        d_along = (dr * vr + dt_ * vt) / v
        sin_gamma = vr / v
        return [vr, vt / r, ar, at, -mdot,
                tvac / m, (tvac - thrust) / m, thrust / m * (1 - cos_alpha),
                -d_along / m, g * sin_gamma]

    # Steering laws return the unit thrust direction in (radial, tangential).
    @staticmethod
    def _vertical(t, y):
        return 1.0, 0.0

    @staticmethod
    def _fixed(delta):
        c, s = np.cos(delta), np.sin(delta)
        return lambda t, y: (c, s)

    def _along_air(self, t, y):
        ur, ut = self._air(y)
        v = np.hypot(ur, ut)
        return ur / v, ut / v

    @staticmethod
    def _linear_tangent(a, b, t0):
        def law(t, y):
            th = np.arctan(a - b * (t - t0))
            return np.sin(th), np.cos(th)
        return law

    def fly(self, kick_deg, a, b, t_burn2, rtol=1e-10, atol=1e-8, dense=False,
            allow_overburn=False):
        """Integrate the full ascent and return the list of (phase, solution).

        allow_overburn lets stage 2 burn past its tank (negative leftover
        propellant). The trajectory is fictitious but continuous in the
        payload, which is what a root-finder on the payload margin needs.
        """
        veh, s1, s2 = self.veh, self.veh.s1, self.veh.s2
        opts = dict(method="DOP853", rtol=rtol, atol=atol, dense_output=dense)
        y0 = np.zeros(N_STATE)
        y0[0], y0[3], y0[4] = RE, self.w * RE, veh.m0
        phases = []

        # 1. Vertical rise.
        sol = solve_ivp(self._rhs, (0, veh.t_vertical), y0, args=(s1, self._vertical), **opts)
        phases.append(("vertical", sol))

        # 2. Pitch-over at fixed attitude until the air-relative velocity has
        #    tilted to the same angle, so alpha is continuous into the turn.
        delta = np.radians(kick_deg)

        def aligned(t, y, *_):
            ur, ut = self._air(y)
            return np.arctan2(ut, ur) - delta
        aligned.terminal, aligned.direction = True, 1
        sol = solve_ivp(self._rhs, (veh.t_vertical, s1.t_burn), sol.y[:, -1],
                        args=(s1, self._fixed(delta)), events=aligned, **opts)
        if sol.status != 1:
            raise RuntimeError("pitch-over never aligned before stage-1 burnout")
        phases.append(("pitch-over", sol))

        # 3. Gravity turn to stage-1 burnout.
        sol = solve_ivp(self._rhs, (sol.t[-1], s1.t_burn), sol.y[:, -1],
                        args=(s1, self._along_air), **opts)
        phases.append(("gravity turn", sol))

        # 4. Separation and coast.
        y = sol.y[:, -1].copy()
        y[4] -= s1.m_dry
        t_sep = sol.t[-1]
        sol = solve_ivp(self._rhs, (t_sep, t_sep + veh.t_coast), y, args=(None, None), **opts)
        phases.append(("coast", sol))

        # 5. Stage 2, linear tangent.
        t2 = sol.t[-1]
        # With overburn, only keep the mass above 10 % of the ignition mass.
        t_cap = 0.9 * sol.y[4, -1] / s2.mdot if allow_overburn else s2.t_burn
        if not 0 < t_burn2 <= t_cap:
            raise ValueError("stage-2 burn time out of range")
        sol = solve_ivp(self._rhs, (t2, t2 + t_burn2), sol.y[:, -1],
                        args=(s2, self._linear_tangent(a, b, t2)), **opts)
        phases.append(("stage 2", sol))
        return phases

    def terminal_error(self, yf):
        r, _, vr, vt = yf[:4]
        return np.array([(r - self.r_target) / 1e4,
                         vr / 100.0,
                         (vt - self.v_target) / 100.0])

    def solve_upper_stage(self, kick_deg, guess=(1.0, 0.004, 330.0), tol=1e-7,
                          allow_overburn=False):
        """Shoot (a, b, t_burn2) onto the target orbit.

        A trust-region least-squares solve with per-variable scaling: plain
        Newton from a poor guess overshoots into trajectories that never
        climb, while the trust region keeps steps in the basin. The burn time
        is bounded by the tank (or by the overburn cap). Returns
        (x, scaled terminal error, function evaluations).
        """
        veh = self.veh
        m_ign2 = veh.m0 - veh.s1.m_prop - veh.s1.m_dry
        t_max = 0.9 * m_ign2 / veh.s2.mdot if allow_overburn else veh.s2.t_burn

        def F(x):
            return self.terminal_error(
                self.fly(kick_deg, *x, allow_overburn=allow_overburn)[-1][1].y[:, -1])

        x0 = np.array(guess, dtype=float)
        x0[2] = np.clip(x0[2], 1.0, t_max * (1 - 1e-9))
        sol = least_squares(F, x0, bounds=([-np.inf, -np.inf, 1.0], [np.inf, np.inf, t_max]),
                            x_scale=[1.0, 0.01, 100.0], diff_step=1e-7,
                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200)
        f = F(sol.x)
        if np.max(np.abs(f)) > tol:
            raise RuntimeError(f"shooting did not converge (|F| = {np.max(np.abs(f)):.1e})")
        return sol.x, f, sol.nfev


def summarize(launch, phases):
    yf = phases[-1][1].y[:, -1]
    y0 = phases[0][1].y[:, 0]
    r, _, vr, vt, m = yf[:5]
    v0, vf = np.hypot(y0[2], y0[3]), np.hypot(vr, vt)
    eps = vf ** 2 / 2 - MU / r
    a = -MU / (2 * eps)
    # Eccentricity vector in the local (radial, tangential) frame:
    # e = (v^2/mu - 1/r) r_vec - (r.v)/mu v_vec
    er = (vf ** 2 / MU - 1 / r) * r - r * vr * vr / MU
    et = -r * vr * vt / MU
    e = np.hypot(er, et)
    steer1 = phases[2][1].y[7, -1]

    qmax, t_qmax = 0.0, 0.0
    for name, sol in phases:
        for t, y in zip(sol.t, sol.y.T):
            _, _, rho = atmosphere(y[0] - RE)
            ur, ut = launch._air(y)
            q = 0.5 * rho * (ur ** 2 + ut ** 2)
            if q > qmax:
                qmax, t_qmax = q, t
    veh = launch.veh
    m_ign2 = veh.m0 - veh.s1.m_prop - veh.s1.m_dry
    return dict(
        v0=v0, vf=vf, ideal=yf[5], press=yf[6], steer=yf[7], drag=yf[8], grav=yf[9],
        steer1=steer1,
        budget_residual=(vf - v0) - (yf[5] - yf[6] - yf[7] - yf[8] - yf[9]),
        perigee=a * (1 - e) - RE, apogee=a * (1 + e) - RE, ecc=e,
        m_final=m, residual_prop=m - veh.payload - veh.s2.m_dry,
        m_ign2=m_ign2, t_final=phases[-1][1].t[-1],
        qmax=qmax, t_qmax=t_qmax,
        h_sep=phases[2][1].y[0, -1] - RE,
        t_align=phases[1][1].t[-1],
    )


# ---------------------------------------------------------------------------
# Closed-form gravity turn (flat Earth, constant g, constant thrust/weight n,
# no drag) used to verify the turn integration.
#   dv/dt = g (n - cos b),  v db/dt = g sin b      (b from vertical)
#   => d ln v / db = (n - cos b)/sin b  =>  v = C tan^n(b/2) / sin b
# ---------------------------------------------------------------------------
def gravity_turn_closed_form(b, n, v0, b0):
    C = v0 * np.sin(b0) / np.tan(b0 / 2) ** n
    return C * np.tan(b / 2) ** n / np.sin(b)


def gravity_turn_numeric(n, v0, b0, b_end, g=G0):
    def rhs(t, s):
        v, b = s
        return [g * (n - np.cos(b)), g * np.sin(b) / v]

    def hit(t, s):
        return s[1] - b_end
    hit.terminal = True
    sol = solve_ivp(rhs, (0, 1e4), [v0, b0], method="DOP853",
                    rtol=1e-12, atol=1e-12, events=hit)
    return sol.t_events[0][0], sol.y_events[0][0]
