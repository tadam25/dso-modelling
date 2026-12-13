from dataclasses import dataclass, fields
import numpy as np
import pandapower as pp
import pandapower.networks as nw
import pyomo.environ as pyo
from sklearn.linear_model import LinearRegression


@dataclass
class SimulationConfig:
    """Bemeneti paraméterek és hálózati határok."""
    condition_value: float = 23.0        # külső hőmérséklet [°C]
    v_min_pu: float = 0.95
    v_max_pu: float = 1.05
    max_line_loading_pct: float = 100.0

    def validate(self) -> None:
        if not 0.0 < self.v_min_pu < self.v_max_pu:
            raise ValueError(f"Érvénytelen feszültséghatárok: [{self.v_min_pu}, {self.v_max_pu}] pu.")
        if self.max_line_loading_pct <= 0.0:
            raise ValueError("A maximális vezetékterhelésnek pozitívnak kell lennie.")

def get_user_config_interactive() -> SimulationConfig:
    defaults = SimulationConfig()
    print("\n--- Bemeneti adatok és határok (Enter = alapértelmezett) ---")
    while True:
        try:
            values = {}
            for f in fields(defaults):
                raw = input(f"{f.name} [{getattr(defaults, f.name)}]: ").strip().replace(",", ".")
                values[f.name] = float(raw) if raw else getattr(defaults, f.name)
            cfg = SimulationConfig(**values)
            cfg.validate()
            return cfg
        except ValueError as exc:
            print(f"Hibás bemenet: {exc} Próbáld újra!")

def forecast_total_load(x_train, y_train, current_value: float) -> float:
    """Lineáris regresszióval becsüli az összterhelést [MW]."""
    pred = float(LinearRegression().fit(x_train, y_train).predict([[current_value]])[0])
    if pred <= 0.0:
        raise ValueError(f"Érvénytelen előrejelzett terhelés: {pred:.2f} MW")
    return pred

def scale_network_loads(net: pp.pandapowerNet, target_mw: float) -> float:
    """Arányosan skálázza az összes terhelést a cél összterhelésre."""
    base = float(net.load["p_mw"].sum())
    if base <= 0.0:
        raise ValueError("A kiinduló összterhelés nulla vagy negatív, nem skálázható.")
    factor = target_mw / base
    net.load[["p_mw", "q_mvar"]] *= factor
    return factor

def solve_economic_dispatch(net: pp.pandapowerNet) -> float:
    """Egylépéses gazdaságos teljesítményelosztás (LP); frissíti a net.gen['p_mw']-t."""
    gens = net.gen[net.gen["in_service"]] if "in_service" in net.gen else net.gen
    ids = gens.index.tolist()
    if not ids:
        raise ValueError("Nincs aktív generátor a hálózatban.")

    p_max = gens["max_p_mw"].astype(float).to_dict()
    p_min = {g: max(0.0, min(float(gens.at[g, "min_p_mw"]), p_max[g])) for g in ids}
    cost = {g: 15.0 + (int(g) % 7) * 2.5 for g in ids}
    demand = float(net.load["p_mw"].sum())

    lo, hi = sum(p_min.values()), sum(p_max.values())
    if not lo <= demand <= hi:
        raise ValueError(f"A célterhelés ({demand:.2f} MW) kívül esik a tartományon [{lo:.2f}, {hi:.2f}] MW.")

    m = pyo.ConcreteModel()
    m.p = pyo.Var(ids, bounds=lambda m, g: (p_min[g], p_max[g]))
    m.obj = pyo.Objective(expr=sum(cost[g] * m.p[g] for g in ids))
    m.balance = pyo.Constraint(expr=sum(m.p[g] for g in ids) == demand)

    solver = pyo.SolverFactory("appsi_highs")
    if not solver.available():
        raise RuntimeError("A HiGHS nem elérhető. Telepítsd: python -m pip install highspy")
    res = solver.solve(m)
    if "optimal" not in str(res.solver.termination_condition).lower():
        raise RuntimeError(f"Nem optimális megoldás: {res.solver.termination_condition}")

    for g in ids:
        net.gen.at[g, "p_mw"] = pyo.value(m.p[g])
    return float(pyo.value(m.obj))

def evaluate_ac_power_flow(net: pp.pandapowerNet, cfg: SimulationConfig) -> dict:
    """AC power flow futtatása és határérték-ellenőrzés."""
    pp.runpp(net, calculate_voltage_angles=True)
    if not net.converged:
        raise RuntimeError("Az AC power flow nem konvergált.")

    vm, ld = net.res_bus["vm_pu"], net.res_line["loading_percent"]
    under = vm.index[vm < cfg.v_min_pu].tolist()
    over = vm.index[vm > cfg.v_max_pu].tolist()
    overloaded = ld.index[ld > cfg.max_line_loading_pct].tolist()
    max_load = float(ld.max()) if not ld.empty else 0.0
    stable = not (under or over or overloaded)

    print("\n--- AC Power Flow eredmények ---")
    print(f"Feszültség: [{vm.min():.3f}, {vm.max():.3f}] pu (határ: [{cfg.v_min_pu}, {cfg.v_max_pu}])")
    print(f"Max. vezetékterhelés: {max_load:.1f}% (határ: {cfg.max_line_loading_pct:.1f}%)")
    if stable:
        print("Állapot: STABIL")
    else:
        print("Állapot: FIGYELEM – határsértés:")
        for label, items in (("Alulfeszültség buszok", under),
                             ("Túlfeszültség buszok", over),
                             ("Túlterhelt vezetékek", overloaded)):
            if items:
                print(f"  - {label}: {items}")

    return {"stable": stable, "v_min_pu": float(vm.min()), "v_max_pu": float(vm.max()),
            "max_line_loading_pct": max_load, "undervoltage_buses": under,
            "overvoltage_buses": over, "overloaded_lines": overloaded}

def run_simulation(cfg: SimulationConfig) -> dict:
    """Teljes szimulációs futás (tesztelhető)."""
    cfg.validate()
    net = nw.case118()

    x = np.array([[10.0], [15.0], [20.0], [25.0], [30.0]])
    y = np.array([2500.0, 2400.0, 2300.0, 2450.0, 2700.0])
    predicted = forecast_total_load(x, y, cfg.condition_value)
    factor = scale_network_loads(net, predicted)
    print(f"Prediktált összterhelés: {predicted:.2f} MW (skálázás: {factor:.4f})")

    cost = solve_economic_dispatch(net)
    print(f"Minimális termelési költség: {cost:.2f} EUR/h")

    return {**evaluate_ac_power_flow(net, cfg),
            "predicted_load_mw": predicted, "scale_factor": factor, "min_cost_eur_h": cost}

if __name__ == "__main__":
    run_simulation(get_user_config_interactive())
    # Gyors tesztek: run_simulation(SimulationConfig(30.0, 0.98, 1.02, 80.0))