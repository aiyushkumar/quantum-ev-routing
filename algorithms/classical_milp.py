"""
Exact Classical Mixed-Integer Linear Programming (MILP) solver using SciPy HiGHS,
plus exhaustive enumeration verification for small EV routing instances.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import time
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from models.ev_battery import EVConfig, evaluate_route_battery
from models.road_network import to_directed_graph


@dataclass
class MILPResult:
    route: list[int]
    charging_nodes: list[int]
    total_distance_km: float
    total_energy_kwh: float
    total_energy_charged_kwh: float
    total_travel_time_hr: float
    total_road_cost: float
    feasible: bool
    status_message: str
    min_soc_pct: float
    final_soc_pct: float
    soc_trace: list[dict[str, Any]]
    execution_time_s: float
    objective_value: float
    mode: str
    verified_by_exhaustive: bool | None = None
    exhaustive_match: bool | None = None


def solve_exhaustive_exact(
    graph: nx.Graph | nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
    discretized: bool = False,
    max_hops: int | None = None,
) -> dict[str, Any]:
    """
    Exact brute-force enumeration over all simple s->d paths and charging subsets.
    Used to verify MILP and QUBO solutions on small road networks.
    """
    t0 = time.perf_counter()
    dg = to_directed_graph(graph)
    eligible = set(ev_config.charging_stations) - {destination}

    best_dist = float("inf")
    best_route: list[int] = []
    best_chg: list[int] = []
    best_eval: dict[str, Any] | None = None
    num_feasible_routes = 0

    b0_u = ev_config.quantize_initial_level()
    chg_u = ev_config.quantize_charge_gain()
    L = ev_config.num_battery_levels

    cutoff = max_hops if max_hops is not None else len(dg.nodes) - 1
    for path in nx.all_simple_paths(dg, source=source, target=destination, cutoff=cutoff):
        stations_on_path = [u for u in path[:-1] if u in eligible]
        # Enumerate charging combinations along this path
        for r in range(len(stations_on_path) + 1):
            for combo in itertools.combinations(stations_on_path, r):
                chg_set = set(combo)
                if discretized:
                    # Exact discrete battery simulation matching QUBO rules
                    b = b0_u
                    ok = True
                    dist = 0.0
                    for idx in range(len(path) - 1):
                        u, v = path[idx], path[idx + 1]
                        if u in chg_set:
                            if b + chg_u > L - 1:
                                ok = False
                                break
                            b += chg_u
                        e_u = ev_config.quantize_edge_energy(float(dg[u][v]["energy"]))
                        b -= e_u
                        if b < 0 or b > L - 1:
                            ok = False
                            break
                        dist += float(dg[u][v]["distance"])
                    if not ok:
                        continue
                    eval_res = evaluate_route_battery(dg, path, chg_set, ev_config)
                    num_feasible_routes += 1
                    if dist < best_dist - 1e-9:
                        best_dist = dist
                        best_route = list(path)
                        best_chg = sorted(chg_set)
                        best_eval = eval_res
                else:
                    eval_res = evaluate_route_battery(dg, path, chg_set, ev_config)
                    if eval_res["feasible"]:
                        num_feasible_routes += 1
                        if eval_res["total_distance_km"] < best_dist - 1e-9:
                            best_dist = eval_res["total_distance_km"]
                            best_route = list(path)
                            best_chg = sorted(chg_set)
                            best_eval = eval_res

    elapsed = time.perf_counter() - t0
    return {
        "feasible": best_eval is not None,
        "route": best_route,
        "charging_nodes": best_chg,
        "total_distance_km": best_dist if best_eval is not None else float("inf"),
        "eval": best_eval,
        "num_feasible_combinations": num_feasible_routes,
        "execution_time_s": elapsed,
    }


def solve_classical_milp(
    graph: nx.Graph | nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
    mode: str = "discrete",
    max_hops: int | None = None,
    verify_exhaustive: bool = True,
) -> MILPResult:
    """
    Solve the battery-constrained EV shortest-path problem exactly via SciPy MILP (HiGHS).

    Modes:
    - 'discrete': Uses the exact discrete battery-level & step-indexed model matching
      the QUBO formulation (default baseline for apples-to-apples QAOA benchmarking).
    - 'continuous': Uses continuous battery state variables B_v in [B_min, C_bat] with
      MTZ subtour elimination and partial charging.
    """
    t0 = time.perf_counter()
    dg = to_directed_graph(graph)
    if mode == "discrete":
        res = _solve_discrete_step_milp(dg, source, destination, ev_config, max_hops=max_hops)
    elif mode == "continuous":
        res = _solve_continuous_mtz_milp(dg, source, destination, ev_config)
    else:
        raise ValueError(f"Unknown MILP mode '{mode}'. Use 'discrete' or 'continuous'.")

    res.execution_time_s = time.perf_counter() - t0

    if verify_exhaustive and len(dg.nodes) <= 10:
        ex = solve_exhaustive_exact(
            dg,
            source,
            destination,
            ev_config,
            discretized=(mode == "discrete"),
            max_hops=max_hops,
        )
        res.verified_by_exhaustive = True
        if not res.feasible and not ex["feasible"]:
            res.exhaustive_match = True
        elif res.feasible and ex["feasible"]:
            res.exhaustive_match = abs(res.total_distance_km - ex["total_distance_km"]) < 1e-5
        else:
            res.exhaustive_match = False

    return res


def _solve_discrete_step_milp(
    dg: nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
    max_hops: int | None = None,
) -> MILPResult:
    """
    Exact step-indexed MILP with discrete battery levels matching the QUBO model.
    """
    T = max_hops if max_hops is not None else min(len(dg.nodes) - 1, 5)
    L = ev_config.num_battery_levels
    b0 = ev_config.quantize_initial_level()
    delta_chg = ev_config.quantize_charge_gain()
    eligible = set(ev_config.charging_stations) - {destination}

    dist_from_s = nx.single_source_shortest_path_length(dg, source)
    dist_to_d = nx.single_source_shortest_path_length(dg.reverse(copy=False), destination)

    if destination not in dist_from_s or dist_from_s[destination] > T:
        return _infeasible_milp_result("No path within T_max steps.", "discrete")

    A_t: dict[int, list[tuple[int, int]]] = {}
    for t in range(T):
        edges: list[tuple[int, int]] = []
        for u, v in dg.edges():
            if v == source or u == destination:
                continue
            if t == 0 and u != source:
                continue
            if t > 0 and u == source:
                continue
            if t == T - 1 and v != destination:
                continue
            if dist_from_s.get(u, 999) <= t and dist_to_d.get(v, 999) <= T - 1 - t:
                edges.append((u, v))
        A_t[t] = edges

    min_d = dist_from_s[destination]
    has_w = {t: (t >= min_d) for t in range(T)}
    C_t = {t: sorted(set(u for u, _ in A_t[t]) & eligible) for t in range(T)}

    # Variable indexing
    var_names: list[str] = []
    idx_map: dict[tuple[Any, ...], int] = {}

    def add_var(key: tuple[Any, ...], name: str) -> int:
        idx = len(var_names)
        var_names.append(name)
        idx_map[key] = idx
        return idx

    for t in range(T):
        for u, v in A_t[t]:
            add_var(("x", u, v, t), f"x_{u}_{v}_t{t}")
    for t in range(T):
        if has_w[t]:
            add_var(("w", t), f"w_t{t}")
    for t in range(1, T + 1):
        add_var(("b", t), f"b_t{t}")
    for t in range(T):
        for v in C_t[t]:
            add_var(("c", v, t), f"c_{v}_t{t}")

    n_vars = len(var_names)
    c_obj = np.zeros(n_vars)
    integrality = np.ones(n_vars, dtype=int)
    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)

    for t in range(T):
        for u, v in A_t[t]:
            c_obj[idx_map[("x", u, v, t)]] = float(dg[u][v]["distance"])
    for t in range(1, T + 1):
        ub[idx_map[("b", t)]] = float(L - 1)

    rows: list[np.ndarray] = []
    row_lb: list[float] = []
    row_ub: list[float] = []

    def add_constraint(coeffs: dict[int, float], lower: float, upper: float) -> None:
        r = np.zeros(n_vars)
        for k, val in coeffs.items():
            r[k] += val
        rows.append(r)
        row_lb.append(lower)
        row_ub.append(upper)

    # 1. Exactly one action per step
    for t in range(T):
        coeffs = {idx_map[("x", u, v, t)]: 1.0 for (u, v) in A_t[t]}
        if has_w[t]:
            coeffs[idx_map[("w", t)]] = 1.0
        add_constraint(coeffs, 1.0, 1.0)

    # 2. Flow conservation across steps
    for t in range(T - 1):
        nodes_t = set(v for _, v in A_t[t]) | set(u for u, _ in A_t[t + 1])
        for v in sorted(nodes_t):
            if v == source:
                continue
            coeffs: dict[int, float] = {}
            for u, vv in A_t[t]:
                if vv == v:
                    coeffs[idx_map[("x", u, vv, t)]] = coeffs.get(idx_map[("x", u, vv, t)], 0.0) + 1.0
            if v == destination:
                if has_w[t]:
                    coeffs[idx_map[("w", t)]] = coeffs.get(idx_map[("w", t)], 0.0) + 1.0
                if has_w[t + 1]:
                    coeffs[idx_map[("w", t + 1)]] = coeffs.get(idx_map[("w", t + 1)], 0.0) - 1.0
            else:
                for uu, vv in A_t[t + 1]:
                    if uu == v:
                        coeffs[idx_map[("x", uu, vv, t + 1)]] = (
                            coeffs.get(idx_map[("x", uu, vv, t + 1)], 0.0) - 1.0
                        )
            if coeffs:
                add_constraint(coeffs, 0.0, 0.0)

    # 3. Simple path: visit intermediate node at most once
    for v in dg.nodes():
        if v in (source, destination):
            continue
        coeffs = {}
        for t in range(T):
            for u, vv in A_t[t]:
                if vv == v:
                    coeffs[idx_map[("x", u, vv, t)]] = 1.0
        if coeffs:
            add_constraint(coeffs, 0.0, 1.0)

    # 4. Charging eligibility and capacity guard
    for t in range(T):
        for v in C_t[t]:
            coeffs = {idx_map[("c", v, t)]: 1.0}
            for u, vv in A_t[t]:
                if u == v:
                    coeffs[idx_map[("x", u, vv, t)]] = -1.0
            add_constraint(coeffs, -np.inf, 0.0)

        if C_t[t]:
            cap_coeffs: dict[int, float] = {}
            for v in C_t[t]:
                cap_coeffs[idx_map[("c", v, t)]] = float(delta_chg)
            if t == 0:
                add_constraint(cap_coeffs, -np.inf, float(L - 1 - b0))
            else:
                cap_coeffs[idx_map[("b", t)]] = 1.0
                add_constraint(cap_coeffs, -np.inf, float(L - 1))

    # 5. Battery state transitions
    for t in range(T):
        coeffs = {idx_map[("b", t + 1)]: 1.0}
        if t > 0:
            coeffs[idx_map[("b", t)]] = -1.0
        for v in C_t[t]:
            coeffs[idx_map[("c", v, t)]] = -float(delta_chg)
        for u, v in A_t[t]:
            e_u = float(ev_config.quantize_edge_energy(float(dg[u][v]["energy"])))
            coeffs[idx_map[("x", u, v, t)]] = e_u
        rhs = float(b0) if t == 0 else 0.0
        add_constraint(coeffs, rhs, rhs)

    A_mat = np.vstack(rows)
    result = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A_mat, row_lb, row_ub),
    )

    if not result.success or result.x is None:
        return _infeasible_milp_result(f"MILP infeasible: {result.message}", "discrete")

    sol = result.x
    route = [source]
    charging_nodes: list[int] = []
    for t in range(T):
        for v in C_t[t]:
            if sol[idx_map[("c", v, t)]] > 0.5:
                charging_nodes.append(v)
        for u, v in A_t[t]:
            if sol[idx_map[("x", u, v, t)]] > 0.5:
                route.append(v)
                break

    eval_res = evaluate_route_battery(dg, route, set(charging_nodes), ev_config)
    return MILPResult(
        route=route,
        charging_nodes=sorted(set(charging_nodes)),
        total_distance_km=eval_res["total_distance_km"],
        total_energy_kwh=eval_res["total_energy_consumed_kwh"],
        total_energy_charged_kwh=eval_res["total_energy_charged_kwh"],
        total_travel_time_hr=eval_res["total_travel_time_hr"],
        total_road_cost=eval_res["total_road_cost"],
        feasible=eval_res["feasible"],
        status_message=result.message,
        min_soc_pct=eval_res["min_soc_pct"],
        final_soc_pct=eval_res["final_soc_pct"],
        soc_trace=eval_res["soc_trace"],
        execution_time_s=0.0,
        objective_value=float(result.fun),
        mode="discrete",
    )


def _solve_continuous_mtz_milp(
    dg: nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
) -> MILPResult:
    """
    Exact continuous-battery MILP with MTZ subtour elimination and explicit charging sessions.
    """
    nodes = sorted(dg.nodes())
    edges = [(u, v) for u, v in dg.edges() if v != source and u != destination]
    N = len(nodes)
    eligible = sorted(set(ev_config.charging_stations) & set(nodes) - {destination})

    cap = ev_config.battery_capacity_kwh
    b_min = ev_config.min_reserve_kwh
    b_init = ev_config.initial_energy_kwh
    delta_chg = ev_config.charge_gain_kwh
    M_bat = cap + delta_chg + max((float(dg[u][v]["energy"]) for u, v in edges), default=0.0)

    idx_map: dict[tuple[Any, ...], int] = {}
    n_vars = 0

    def reg(key: tuple[Any, ...]) -> int:
        nonlocal n_vars
        idx_map[key] = n_vars
        n_vars += 1
        return idx_map[key]

    for u, v in edges:
        reg(("x", u, v))
    for v in nodes:
        reg(("p", v))  # MTZ order
        reg(("B", v))  # Arrival battery (kWh)
    for v in eligible:
        reg(("c", v))  # Charging binary decision

    c_obj = np.zeros(n_vars)
    integrality = np.zeros(n_vars, dtype=int)
    lb = np.zeros(n_vars)
    ub = np.zeros(n_vars)

    for u, v in edges:
        i = idx_map[("x", u, v)]
        c_obj[i] = float(dg[u][v]["distance"])
        integrality[i] = 1
        ub[i] = 1.0

    for v in nodes:
        ip = idx_map[("p", v)]
        integrality[ip] = 1
        if v == source:
            lb[ip] = 0.0
            ub[ip] = 0.0
        else:
            lb[ip] = 1.0
            ub[ip] = float(N - 1)

        ib = idx_map[("B", v)]
        integrality[ib] = 0
        if v == source:
            lb[ib] = b_init
            ub[ib] = b_init
        else:
            lb[ib] = b_min
            ub[ib] = cap

    for v in eligible:
        ic = idx_map[("c", v)]
        integrality[ic] = 1
        ub[ic] = 1.0

    rows: list[np.ndarray] = []
    row_lb: list[float] = []
    row_ub: list[float] = []

    def add_c(coeffs: dict[int, float], lo: float, hi: float) -> None:
        r = np.zeros(n_vars)
        for k, val in coeffs.items():
            r[k] += val
        rows.append(r)
        row_lb.append(lo)
        row_ub.append(hi)

    # Flow conservation
    for v in nodes:
        coeffs: dict[int, float] = {}
        for u, vv in edges:
            if u == v:
                coeffs[idx_map[("x", u, vv)]] = coeffs.get(idx_map[("x", u, vv)], 0.0) + 1.0
            if vv == v:
                coeffs[idx_map[("x", u, vv)]] = coeffs.get(idx_map[("x", u, vv)], 0.0) - 1.0
        if v == source:
            add_c(coeffs, 1.0, 1.0)
        elif v == destination:
            add_c(coeffs, -1.0, -1.0)
        else:
            add_c(coeffs, 0.0, 0.0)

    # Visit at most once
    for v in nodes:
        if v in (source, destination):
            continue
        coeffs = {idx_map[("x", u, vv)]: 1.0 for u, vv in edges if vv == v}
        if coeffs:
            add_c(coeffs, 0.0, 1.0)

    # MTZ subtour elimination: p_v - p_u - N x_{uv} >= 1 - N
    for u, v in edges:
        add_c(
            {
                idx_map[("p", v)]: 1.0,
                idx_map[("p", u)]: -1.0,
                idx_map[("x", u, v)]: -float(N),
            },
            1.0 - float(N),
            np.inf,
        )

    # Charging eligibility & capacity guard: c_v <= sum out-edges(v), B_v + delta*c_v <= cap
    for v in eligible:
        coeffs = {idx_map[("c", v)]: 1.0}
        for u, vv in edges:
            if u == v:
                coeffs[idx_map[("x", u, vv)]] = -1.0
        add_c(coeffs, -np.inf, 0.0)
        add_c({idx_map[("B", v)]: 1.0, idx_map[("c", v)]: delta_chg}, -np.inf, cap)

    # Battery transitions along selected edges
    eligible_set = set(eligible)
    for u, v in edges:
        e_uv = float(dg[u][v]["energy"])
        # B_v - B_u - delta*c_u - M*x_{uv} >= -e_uv - M
        c1: dict[int, float] = {
            idx_map[("B", v)]: 1.0,
            idx_map[("B", u)]: -1.0,
            idx_map[("x", u, v)]: -M_bat,
        }
        if u in eligible_set:
            c1[idx_map[("c", u)]] = -delta_chg
        add_c(c1, -e_uv - M_bat, np.inf)

        # B_v - B_u - delta*c_u + M*x_{uv} <= -e_uv + M
        c2: dict[int, float] = {
            idx_map[("B", v)]: 1.0,
            idx_map[("B", u)]: -1.0,
            idx_map[("x", u, v)]: M_bat,
        }
        if u in eligible_set:
            c2[idx_map[("c", u)]] = -delta_chg
        add_c(c2, -np.inf, -e_uv + M_bat)

    result = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows), row_lb, row_ub),
    )

    if not result.success or result.x is None:
        return _infeasible_milp_result(f"Continuous MILP infeasible: {result.message}", "continuous")

    sol = result.x
    next_node = {}
    for u, v in edges:
        if sol[idx_map[("x", u, v)]] > 0.5:
            next_node[u] = v

    route = [source]
    cur = source
    visited = {source}
    while cur != destination and cur in next_node:
        nxt = next_node[cur]
        if nxt in visited:
            break
        route.append(nxt)
        visited.add(nxt)
        cur = nxt

    charging_nodes = [v for v in eligible if sol[idx_map[("c", v)]] > 0.5 and v in route[:-1]]
    eval_res = evaluate_route_battery(dg, route, set(charging_nodes), ev_config)
    return MILPResult(
        route=route,
        charging_nodes=sorted(charging_nodes),
        total_distance_km=eval_res["total_distance_km"],
        total_energy_kwh=eval_res["total_energy_consumed_kwh"],
        total_energy_charged_kwh=eval_res["total_energy_charged_kwh"],
        total_travel_time_hr=eval_res["total_travel_time_hr"],
        total_road_cost=eval_res["total_road_cost"],
        feasible=eval_res["feasible"],
        status_message=result.message,
        min_soc_pct=eval_res["min_soc_pct"],
        final_soc_pct=eval_res["final_soc_pct"],
        soc_trace=eval_res["soc_trace"],
        execution_time_s=0.0,
        objective_value=eval_res["total_distance_km"],
        mode="continuous",
    )


def _infeasible_milp_result(message: str, mode: str) -> MILPResult:
    return MILPResult(
        route=[],
        charging_nodes=[],
        total_distance_km=float("inf"),
        total_energy_kwh=0.0,
        total_energy_charged_kwh=0.0,
        total_travel_time_hr=0.0,
        total_road_cost=0.0,
        feasible=False,
        status_message=message,
        min_soc_pct=0.0,
        final_soc_pct=0.0,
        soc_trace=[],
        execution_time_s=0.0,
        objective_value=float("inf"),
        mode=mode,
    )
