# Astron Built this AP
# Project 091 | Rocket propulsion | LOX/LH2 equilibrium combustion and shifting vs frozen nozzle expansion
# Author: Aditya (aditya-astron)
# Date: 2026-12-10 IST
import numpy as np
import pytest

from equilibrium import (HO, R, P0, Species, State, equilibrate_HP, equilibrate_TP,
                         propellant)
from nozzle import G0, Nozzle
from study import CEA8, with_oh_enthalpy

BAR = 1e5


def gibbs(sp, T, P, n):
    x = n / n.sum()
    return n @ (sp.g_RT(T) + np.log(x) + np.log(P / P0))


@pytest.mark.parametrize("of", [2.0, 6.0, 7.94, 12.0])
@pytest.mark.parametrize("T,P", [(800, 1e5), (2500, 1e5), (3600, 2e7), (5000, 1e3)])
def test_tp_is_constrained_gibbs_minimum(of, T, P):
    b, _ = propellant(of)
    st, _ = equilibrate_TP(HO, T, P, b)
    assert np.allclose(HO.A @ st.n, b, rtol=1e-12)
    g0 = gibbs(HO, T, P, st.n)
    # Any composition change that conserves elements raises G.
    null = np.linalg.svd(HO.A)[2][HO.A.shape[0]:]
    rng = np.random.default_rng(1)
    for _ in range(20):
        d = rng.standard_normal(null.shape[0]) @ null
        t = 1e-3 * st.n.min() / np.max(np.abs(d))
        assert gibbs(HO, T, P, st.n + t * d) >= g0 - 1e-14 * abs(g0)


def test_cold_equilibrium_is_complete_combustion():
    b, _ = propellant(6.0)
    st, _ = equilibrate_TP(HO, 1000.0, 1e5, b)
    n_h2o = b[HO.elements.index("O")]
    assert st.n[HO.index("H2O")] == pytest.approx(n_h2o, rel=1e-8)
    assert st.n[HO.index("H2")] == pytest.approx(b[HO.elements.index("H")] / 2 - n_h2o, rel=1e-7)


@pytest.fixture(scope="module")
def cantera_gas():
    ct = pytest.importorskip("cantera")
    import os
    import yaml
    path = os.path.join(os.path.dirname(ct.__file__), "data", "nasa_gas.yaml")
    with open(path) as f:
        data = yaml.safe_load(f)
    spl = [s for s in data["species"] if s["name"] in HO.names]
    for s in spl:
        # TM-4513 fits are referenced to 1 bar; Cantera's converted file
        # leaves the 1 atm default in place.
        s["thermo"]["reference-pressure"] = P0
    gas = ct.Solution(thermo="ideal-gas", species=[ct.Species.from_dict(s) for s in spl])
    return ct, gas


def test_tp_matches_cantera(cantera_gas):
    ct, gas = cantera_gas
    idx = [gas.species_index(n) for n in HO.names]
    for of in (0.5, 4.0, 7.94, 40.0):
        b, _ = propellant(of)
        for T in (300, 1500, 3500, 6000):
            for P in (1e2, 1e5, 2e7):
                st, _ = equilibrate_TP(HO, T, P, b)
                gas.TPX = T, P, dict(zip(HO.names, st.x))
                gas.equilibrate("TP", rtol=1e-15)
                xc = gas.X[idx]
                m = xc > 1e-14
                assert np.max(np.abs(st.x - xc)[m] / xc[m]) < 1e-9


def test_hp_matches_cantera(cantera_gas):
    ct, gas = cantera_gas
    for of in (4.0, 6.0, 8.0):
        b, h = propellant(of)
        st = equilibrate_HP(HO, h, 206.4 * BAR, b)
        gas.TPX = 3000.0, 206.4 * BAR, dict(zip(HO.names, st.x))
        gas.HP = h / st.N * 1e3 / gas.mean_molecular_weight, 206.4 * BAR
        gas.equilibrate("HP", rtol=1e-12)
        assert st.T == pytest.approx(gas.T, abs=1e-5)


def test_shifting_expansion_matches_cantera_sp(cantera_gas):
    ct, gas = cantera_gas
    nz = Nozzle(6.0, 206.4 * BAR, "shifting")
    for P in (nz.throat.P, 1e5, 2e4):
        st = nz.state(P)
        gas.TPX = st.T, P, dict(zip(HO.names, st.x))
        s_mass = st.s / st.N * 1e3 / gas.mean_molecular_weight
        gas.TPX = 2000.0, P, dict(zip(HO.names, nz.chamber.x))
        gas.SP = s_mass, P
        gas.equilibrate("SP", rtol=1e-12)
        assert st.T == pytest.approx(gas.T, abs=1e-4)


def test_perfect_gas_nozzle_closed_forms():
    """One species with constant cp/R = 4 (gamma = 4/3): every flow model
    must collapse to the textbook isentropic relations."""
    cp_R = 4.0
    sp = Species({"X": ({"H": 2}, [cp_R, 0, 0, 0, 0, -1000.0, 2.0], [cp_R, 0, 0, 0, 0, -1000.0, 2.0])})
    M = sp.molar_mass[0]
    T0, Pc = 3000.0, 50 * BAR
    b = np.array([2.0 / M])
    h0 = State(sp, T0, Pc, np.array([1.0 / M])).h
    g = cp_R / (cp_R - 1)
    pt_ratio = (2 / (g + 1)) ** (g / (g - 1))
    cstar = np.sqrt(R * T0 / M) / (np.sqrt(g) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1))))
    for mode in ("shifting", "frozen"):
        nz = Nozzle(None, Pc, mode, sp=sp, b=b, h0=h0)
        assert nz.chamber.T == pytest.approx(T0, rel=1e-12)
        assert nz.throat.P / Pc == pytest.approx(pt_ratio, rel=1e-7)
        assert nz.cstar == pytest.approx(cstar, rel=1e-9)
        e = nz.exit_for_area_ratio(40.0)
        Me = e.u / e.state.a_frozen
        eps = (1 / Me) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * Me ** 2)) ** ((g + 1) / (2 * (g - 1)))
        assert eps == pytest.approx(40.0, rel=1e-7)
        ue = np.sqrt(2 * cp_R * R / M * T0 * (1 - (e.P / Pc) ** ((g - 1) / g)))
        assert e.u == pytest.approx(ue, rel=1e-10)


@pytest.mark.parametrize("mode", ["shifting", "frozen"])
def test_throat_is_max_mass_flux_and_sonic(mode):
    nz = Nozzle(6.0, 206.4 * BAR, mode)
    Pt, Gt = nz.throat.P, nz.throat.G
    for k in (-1e-3, 1e-3, -1e-2, 1e-2):
        assert nz.station(Pt * (1 + k)).G < Gt
    assert nz.throat.u == pytest.approx(nz.sound_speed(Pt), rel=1e-9)


def test_freezing_at_throat_leaves_frozen_subsonic_flow():
    """Freezing at the equilibrium throat leaves u below the frozen sound
    speed, so G keeps rising briefly downstream: the sudden-freeze model is
    slightly inconsistent, by a few 1e-4 in flux."""
    nz = Nozzle(6.0, 206.4 * BAR, "frozen_throat")
    Pt, Gt = nz.throat.P, nz.throat.G
    assert nz.station(Pt * 1.001).G < Gt
    assert nz.throat.u / nz.throat.state.a_frozen == pytest.approx(0.982, abs=1e-3)
    downstream = max(nz.station(Pt * (1 - k)).G for k in np.linspace(1e-3, 0.05, 50))
    assert 1e-4 < downstream / Gt - 1 < 5e-4


def test_energy_and_entropy_along_expansion():
    nz = Nozzle(6.0, 206.4 * BAR, "shifting")
    for eps in (2.0, 20.0, 69.0):
        e = nz.exit_for_area_ratio(eps)
        assert e.state.s == pytest.approx(nz.s0, rel=1e-12)
        assert e.state.h + e.u ** 2 / 2 == pytest.approx(nz.h0, abs=1e-6 * abs(nz.h0))
        assert nz.throat.G / e.G == pytest.approx(eps, rel=1e-10)


def test_flow_model_ordering():
    isp = {m: Nozzle(5.88, 44.1 * BAR, m).isp_vac(280.0) for m in ("shifting", "frozen", "frozen_throat")}
    assert isp["shifting"] > isp["frozen_throat"] > isp["frozen"]
    c_sh = Nozzle(5.88, 44.1 * BAR, "shifting").cstar
    assert Nozzle(5.88, 44.1 * BAR, "frozen_throat").cstar == pytest.approx(c_sh, rel=1e-12)


def test_cea_example_8():
    nz = Nozzle(5.55157, 53.3172 * BAR, "shifting")
    assert nz.h0 / 1e3 == pytest.approx(-1026.05, abs=0.01)
    assert nz.chamber.T == pytest.approx(CEA8["Tc"], abs=6.0)
    assert nz.cstar == pytest.approx(CEA8["cstar"], rel=6e-4)
    for eps, ref in CEA8["ivac"].items():
        assert nz.isp_vac(eps) * G0 == pytest.approx(ref, rel=2e-4)


def test_cea_example_8_with_revised_oh():
    nz = Nozzle(5.55157, 53.3172 * BAR, "shifting", sp=with_oh_enthalpy(37278.0))
    assert nz.chamber.T == pytest.approx(CEA8["Tc"], abs=0.5)
    assert nz.chamber.M * 1e3 == pytest.approx(CEA8["Mc"], abs=1e-3)
    assert nz.throat.P / BAR == pytest.approx(CEA8["Pt"], abs=2e-3)
    assert nz.cstar == pytest.approx(CEA8["cstar"], rel=1e-4)
    for name in ("H2O", "H2", "OH", "H"):
        assert nz.chamber.mole_fractions()[name] == pytest.approx(CEA8["x"][name], rel=5e-3)
    for eps, ref in CEA8["ivac"].items():
        assert nz.isp_vac(eps) * G0 == pytest.approx(ref, rel=5e-5)
