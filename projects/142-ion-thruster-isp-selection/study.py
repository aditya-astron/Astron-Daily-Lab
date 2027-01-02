# Astron Built this AP
# Project 142 | Rocket propulsion and staging | Gridded ion thruster Isp selection for a power-limited cargo tug
# Author: Aditya (aditya-astron)
# Date: 2027-01-02 IST
#
# Run: python3 study.py   (a few seconds)

from ion import (Thruster, Mission, sccm_to_kgs, stuhlinger_limit, G0)

YEAR = 3.15576e7


def nstar_check(thr):
    print("1. Thruster model against NSTAR functional-test points")
    print("   (flows: main + cathode + neutralizer, Sovey et al. 1997 Table 3)")
    # ib, vb, total sccm, published values where the source gives them
    pts = [(1.76, 1100, 23.5 + 3.0 + 3.0, "2.31 kW: 92-93 mN, 2.9 mg/s, Isp 3110-3300 s, eta 0.62-0.66"),
           (0.72, 1100, 9.0 + 2.1 + 2.1, "1.00 kW"),
           (0.50, 650, 6.0 + 2.1 + 2.1, "0.49 kW: 21-22 mN, 1.0 mg/s, Isp 2140-2240 s, eta 0.42-0.46")]
    print("   Ib A   Vb V  mdot mg/s  T mN   Isp s  P_in W   eta   published")
    for ib, vb, f, ref in pts:
        op = thr.operate(ib, vb, sccm_to_kgs(f))
        print("   %4.2f  %5d  %8.3f  %5.1f  %6.0f  %6.0f  %5.3f  %s"
              % (ib, vb, op["mdot"] * 1e6, op["thrust"] * 1e3, op["isp"],
                 op["p_in"], op["eta"], ref))
    print("   gamma = %.4f (Xe++/Xe+ %.2f, divergence %.2f)\n"
          % (thr.gamma, thr.r_dd, thr.f_t))


def loss_form(thr):
    print("2. Efficiency vs exhaust velocity (sizing model, eta_m = %.2f)" % thr.eta_m)
    lean = Thruster(p_fixed=0.0)
    vl, em = lean.loss_velocity(), lean.eta_max()
    print("   eta = eta_max/(1 + vL^2/c^2): eta_max %.4f, vL %.0f m/s (Isp %.0f s)"
          % (em, vl, vl / G0))
    print("   Vb V   Isp s  eta(model, p_fixed=0)  eta(closed form)  eta(p_fixed=40 W, Ib max)")
    for vb in (300, 600, 1100, 1800, 3000):
        a = lean.operate(1.0, vb)
        b = thr.full(vb)
        print("   %4d  %6.0f  %21.5f  %16.5f  %24.5f"
              % (vb, a["isp"], a["eta"], em / (1 + (vl / a["c"]) ** 2), b["eta"]))
    knee = (thr.i_dis / thr.perveance) ** (2 / 3) * thr.r_min
    print("   perveance knee (Ib reaches the 1.76 A chamber limit at Vb/V_T = %.2f): "
          "Vb = %.0f V, Isp %.0f s\n" % (thr.r_min, knee, thr.full(knee)["isp"]))
    return knee


def classical():
    g, u = stuhlinger_limit()
    print("3. Stuhlinger limit (constant eta, power plant alpha P only)")
    print("   dv_max / vc = %.4f at c / vc = %.4f (classical 0.805 at 0.505)\n" % (g, u))


def ladder(m, thr, label):
    print("4. Optimum for %s" % label)
    print("   %-44s %7s %6s %6s %8s %8s %8s" %
          ("model", "Vb V", "Isp s", "n", "P kW", "prop kg", "payload"))
    eta_nstar = thr.full(1100.0)["eta"]
    r = m.best_const_eta(eta_nstar)
    print("   %-44s %7s %6.0f %6s %8.2f %8.1f %8.1f" %
          ("constant eta %.3f (NSTAR value), any c" % eta_nstar, "-",
           r["isp"], "-", r["power"] / 1e3, r["mp"], r["mpl"]))
    rows = [("eta(Vb), no thruster mass", dict(integer=False, thruster_mass=False)),
            ("+ 27 kg per string, fractional count", dict(integer=False)),
            ("+ integer string count", dict())]
    out = {}
    for name, kw in rows:
        r = m.best(thr, **kw)
        out[name] = r
        n = "%.2f" % r["n"] if not isinstance(r["n"], int) else "%d" % r["n"]
        print("   %-44s %7.0f %6.0f %6s %8.2f %8.1f %8.1f" %
              (name, r["vb"], r["isp"], n, r["power"] / 1e3, r["mp"], r["mpl"]))
    r = m.best(thr, vb_hi=1800.0)
    out["cap"] = r
    print("   %-44s %7.0f %6.0f %6d %8.2f %8.1f %8.1f" %
          ("integer, Vb <= 1800 V (NEXT-class grids)", r["vb"], r["isp"], r["n"],
           r["power"] / 1e3, r["mp"], r["mpl"]))
    r = m.size(thr, 1100.0)
    print("   %-44s %7.0f %6.0f %6d %8.2f %8.1f %8.1f\n" %
          ("integer, NSTAR 1100 V as flown", 1100, r["isp"], r["n"],
           r["power"] / 1e3, r["mp"], r["mpl"]))
    return out


def sweep(m, thr, knee):
    print("5. Beam-voltage sweep (integer strings)")
    print("   Vb V   Isp s  Ib_max A  n   P kW  strings kg  power kg  prop+tank kg  payload kg")
    for vb in (300, 450, 600, 750, round(knee), 1100, 1400, 1800, 2400, 3000):
        r = m.size(thr, vb)
        print("   %4d  %6.0f  %8.3f  %2d  %5.2f  %10.0f  %8.1f  %12.1f  %10.1f"
              % (vb, r["isp"], r["ib_max"], r["n"], r["power"] / 1e3, r["m_strings"],
                 r["m_power"], r["mp"] * (1 + m.k_tank), r["mpl"]))
    print()


def sensitivity(thr):
    print("6. Optimum Isp vs thrust time (m0 3000 kg, dv 7 km/s, alpha 35 kg/kW)")
    print("   t yr   const-eta Isp   eta(Vb) no strings   integer strings   integer payload")
    for yr in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        m = Mission(3000.0, 7000.0, yr * YEAR, 35e-3)
        a = m.best_const_eta(thr.full(1100.0)["eta"])
        b = m.best(thr, integer=False, thruster_mass=False)
        c = m.best(thr)
        print("   %4.2f  %14.0f  %19.0f  %12.0f (n=%d)  %16.1f"
              % (yr, a["isp"], b["isp"], c["isp"], c["n"], c["mpl"]))
    print()
    print("7. Optimum vs string mass (t = 1 yr, integer count)")
    print("   kg/string   Vb V   Isp s   n   payload kg")
    m = Mission(3000.0, 7000.0, 1.0 * YEAR, 35e-3)
    for ms in (0.0, 15.0, 27.0, 45.0, 70.0):
        t = Thruster(mass=ms)
        r = m.best(t)
        print("   %9.0f  %5.0f  %6.0f  %2d  %10.1f" % (ms, r["vb"], r["isp"], r["n"], r["mpl"]))


def main():
    thr = Thruster()
    nstar_check(thr)
    knee = loss_form(thr)
    classical()
    m = Mission(3000.0, 7000.0, 1.0 * YEAR, 35e-3)
    ladder(m, thr, "m0 3000 kg, dv 7 km/s, 1 yr thrusting, 35 kg/kW, tankage 5 %")
    sweep(m, thr, knee)
    sensitivity(thr)


if __name__ == "__main__":
    main()
