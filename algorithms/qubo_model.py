"""
Exact QUBO and Ising Hamiltonian formulation for Battery-Constrained EV Routing.

Implements a step-indexed explicit binary formulation with:
- Road-edge selection variables x_{u,v,t}
- Destination absorbing-wait variables w_t
- Binary-encoded discrete battery-state variables b_{t,j}
- Charging decision variables c_{v,t} at eligible stations
- Automatic exact capacity guard (zero-slack when Delta == L/2 or L-1, minimal slack otherwise)
- Exact Ising conversion via Qiskit Optimization (QuadraticProgram.to_ising())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo

from models.ev_battery import EVConfig, evaluate_route_battery
from models.road_network import to_directed_graph


@dataclass
class BitstringEvaluation:
    bitstring: str
    qubo_energy: float
    ising_energy: float
    discrete_feasible: bool
    continuous_feasible: bool
    feasible: bool
    route: list[int]
    charging_nodes: list[int]
    battery_levels_discrete: list[int]
    total_distance_km: float
    total_energy_kwh: float
    total_energy_charged_kwh: float
    min_soc_pct: float
    final_soc_pct: float
    soc_trace: list[dict[str, Any]]
    constraint_violations: list[str]


@dataclass
class EVQuboModel:
    qp: QuadraticProgram
    qubo: QuadraticProgram
    ising_op: SparsePauliOp
    ising_offset: float
    num_qubits: int
    full_num_qubits: int
    reduction_applied: bool
    reduction_note: str
    penalty_weight: float
    d_max_bound: float
    source: int
    destination: int
    t_max: int
    m_bits: int
    b0_units: int
    delta_chg_units: int
    eliminate_b1: bool
    A_t: dict[int, list[tuple[int, int]]]
    C_t: dict[int, list[int]]
    has_w: dict[int, bool]
    var_names: list[str]
    var_index: dict[str, int]
    graph: nx.DiGraph
    ev_config: EVConfig
    variable_breakdown: dict[str, int] = field(default_factory=dict)

    def bitstring_to_vector(self, bitstring: str) -> np.ndarray:
        """Convert Qiskit little-endian measurement bitstring to variable vector x[0..n-1]."""
        clean = bitstring.replace(" ", "")
        if len(clean) != self.num_qubits:
            raise ValueError(f"Expected bitstring length {self.num_qubits}, got {len(clean)}.")
        return np.array([int(clean[self.num_qubits - 1 - i]) for i in range(self.num_qubits)], dtype=float)

    def vector_to_bitstring(self, x: np.ndarray) -> str:
        """Convert variable vector x[0..n-1] to Qiskit little-endian bitstring."""
        return "".join(str(int(round(x[self.num_qubits - 1 - i]))) for i in range(self.num_qubits))

    def evaluate_bitstring(self, bitstring: str) -> BitstringEvaluation:
        """Decode a bitstring, check all discrete & continuous constraints, and compute energies."""
        x = self.bitstring_to_vector(bitstring)
        qubo_val = float(self.qubo.objective.evaluate(x))
        ising_val = float(qubo_val - self.ising_offset)

        def val(name: str) -> int:
            idx = self.var_index.get(name)
            return int(round(x[idx])) if idx is not None else 0

        violations: list[str] = []
        L = 2 ** self.m_bits

        # 1. Step selection & route reconstruction
        selected_per_step: list[tuple[str, Any]] = []
        for t in range(self.t_max):
            chosen_edges = [(u, v) for (u, v) in self.A_t[t] if val(f"x_{u}_{v}_t{t}") == 1]
            chosen_wait = self.has_w[t] and val(f"w_t{t}") == 1
            count = len(chosen_edges) + (1 if chosen_wait else 0)
            if count != 1:
                violations.append(f"Step {t}: selected {count} actions (expected 1).")
            if len(chosen_edges) == 1 and not chosen_wait:
                selected_per_step.append(("edge", chosen_edges[0]))
            elif chosen_wait and len(chosen_edges) == 0:
                selected_per_step.append(("wait", self.destination))
            else:
                selected_per_step.append(("invalid", None))

        # 2. Flow conservation & route extraction
        route: list[int] = [self.source]
        cur = self.source
        arrived = False
        route_ok = all(kind != "invalid" for kind, _ in selected_per_step)
        visited = {self.source}

        if route_ok:
            for t, (kind, payload) in enumerate(selected_per_step):
                if kind == "wait":
                    if cur != self.destination:
                        violations.append(f"Step {t}: parked at destination while at node {cur}.")
                        route_ok = False
                    arrived = True
                elif kind == "edge":
                    u, v = payload
                    if arrived:
                        violations.append(f"Step {t}: left destination after arriving.")
                        route_ok = False
                    elif u != cur:
                        violations.append(f"Step {t}: disconnected edge ({u}->{v}) from node {cur}.")
                        route_ok = False
                    elif v in visited and v != self.destination:
                        violations.append(f"Step {t}: revisited node {v} (subtour).")
                        route_ok = False
                    else:
                        route.append(v)
                        visited.add(v)
                        cur = v
                        if v == self.destination:
                            arrived = True

            if cur != self.destination:
                violations.append(f"Route ended at node {cur} instead of destination {self.destination}.")
                route_ok = False

        # 3. Charging decisions & eligibility
        charging_nodes: list[int] = []
        charging_at_step: dict[int, int] = {}
        for t in range(self.t_max):
            chg_here = [v for v in self.C_t[t] if val(f"c_{v}_t{t}") == 1]
            if len(chg_here) > 1:
                violations.append(f"Step {t}: multiple charging flags {chg_here}.")
            for v in chg_here:
                kind, payload = selected_per_step[t]
                if kind != "edge" or payload[0] != v:
                    violations.append(f"Step {t}: charged at station {v} without departing from {v}.")
                else:
                    charging_nodes.append(v)
                    charging_at_step[t] = v

        # 4. Discrete battery state checks
        b_levels: list[int] = [self.b0_units]
        for t in range(1, self.t_max + 1):
            if t == 1 and self.eliminate_b1:
                # Reconstruct b1 algebraically
                e0 = sum(
                    self.ev_config.quantize_edge_energy(float(self.graph[u][v]["energy"]))
                    for (u, v) in self.A_t[0]
                    if val(f"x_{u}_{v}_t0") == 1
                )
                c0 = self.delta_chg_units if 0 in charging_at_step else 0
                b1_val = self.b0_units + c0 - e0
                b_levels.append(b1_val)
            else:
                b_val = sum((2 ** j) * val(f"b_t{t}_{j}") for j in range(self.m_bits))
                b_levels.append(b_val)

        for t in range(self.t_max):
            b_curr = b_levels[t]
            b_next = b_levels[t + 1]
            c_gain = self.delta_chg_units if t in charging_at_step else 0
            if b_curr < 0 or b_curr > L - 1:
                violations.append(f"Step {t}: arrival battery {b_curr} out of bounds [0, {L-1}].")
            if b_curr + c_gain > L - 1:
                violations.append(f"Step {t}: charging exceeds battery capacity ({b_curr}+{c_gain} > {L-1}).")
            kind, payload = selected_per_step[t]
            e_step = (
                self.ev_config.quantize_edge_energy(float(self.graph[payload[0]][payload[1]]["energy"]))
                if kind == "edge"
                else 0
            )
            if b_next != b_curr + c_gain - e_step:
                violations.append(
                    f"Step {t}: battery transition mismatch ({b_next} != {b_curr}+{c_gain}-{e_step})."
                )
            if b_next < 0 or b_next > L - 1:
                violations.append(f"Step {t+1}: battery {b_next} violates reserve/capacity [0, {L-1}].")

        discrete_feasible = len(violations) == 0

        # 5. Continuous physics evaluation if route is topologically valid
        if route_ok and len(route) >= 2:
            phys = evaluate_route_battery(self.graph, route, set(charging_nodes), self.ev_config)
            continuous_feasible = bool(phys["feasible"])
            if not continuous_feasible and phys["violation_reason"]:
                violations.append(f"Continuous check: {phys['violation_reason']}")
            total_dist = phys["total_distance_km"]
            total_energy = phys["total_energy_consumed_kwh"]
            total_charged = phys["total_energy_charged_kwh"]
            min_soc = phys["min_soc_pct"]
            final_soc = phys["final_soc_pct"]
            soc_trace = phys["soc_trace"]
        else:
            continuous_feasible = False
            total_dist = float("inf")
            total_energy = 0.0
            total_charged = 0.0
            min_soc = 0.0
            final_soc = 0.0
            soc_trace = []

        feasible = discrete_feasible and continuous_feasible
        return BitstringEvaluation(
            bitstring=bitstring.replace(" ", ""),
            qubo_energy=qubo_val,
            ising_energy=ising_val,
            discrete_feasible=discrete_feasible,
            continuous_feasible=continuous_feasible,
            feasible=feasible,
            route=route if route_ok else [],
            charging_nodes=sorted(set(charging_nodes)),
            battery_levels_discrete=b_levels,
            total_distance_km=total_dist,
            total_energy_kwh=total_energy,
            total_energy_charged_kwh=total_charged,
            min_soc_pct=min_soc,
            final_soc_pct=final_soc,
            soc_trace=soc_trace,
            constraint_violations=violations,
        )

    def exact_qubo_ground_state(self, max_enum_qubits: int = 19) -> BitstringEvaluation | None:
        """
        Compute the exact global minimum of the QUBO over all 2^n bitstrings
        (for small n <= max_enum_qubits) to verify QUBO-MILP equivalence.
        """
        if self.num_qubits > max_enum_qubits:
            return None
        n = self.num_qubits
        Q_mat = self.qubo.objective.quadratic.to_array()
        L_vec = self.qubo.objective.linear.to_array()
        c_val = float(self.qubo.objective.constant)

        # Vectorized chunked evaluation to stay memory-light
        best_val = float("inf")
        best_idx = 0
        chunk = 1 << min(n, 14)
        total = 1 << n
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            ints = np.arange(start, end, dtype=np.int64)[:, None]
            bits = ((ints >> np.arange(n, dtype=np.int64)) & 1).astype(float)
            vals = np.sum((bits @ Q_mat) * bits, axis=1) + bits @ L_vec + c_val
            local_idx = int(np.argmin(vals))
            if vals[local_idx] < best_val:
                best_val = float(vals[local_idx])
                best_idx = start + local_idx

        x_best = np.array([(best_idx >> b) & 1 for b in range(n)], dtype=float)
        bs = self.vector_to_bitstring(x_best)
        return self.evaluate_bitstring(bs)


def _compute_step_reachability(
    dg: nx.DiGraph,
    source: int,
    destination: int,
    t_max: int,
) -> tuple[dict[int, list[tuple[int, int]]], dict[int, bool]]:
    dist_from_s = nx.single_source_shortest_path_length(dg, source)
    dist_to_d = nx.single_source_shortest_path_length(dg.reverse(copy=False), destination)
    if destination not in dist_from_s or dist_from_s[destination] > t_max:
        raise ValueError(f"Destination {destination} not reachable from {source} within T={t_max} steps.")

    A_t: dict[int, list[tuple[int, int]]] = {}
    for t in range(t_max):
        edges: list[tuple[int, int]] = []
        for u, v in sorted(dg.edges()):
            if v == source or u == destination:
                continue
            if t == 0 and u != source:
                continue
            if t > 0 and u == source:
                continue
            if t == t_max - 1 and v != destination:
                continue
            if dist_from_s.get(u, 999) <= t and dist_to_d.get(v, 999) <= t_max - 1 - t:
                edges.append((u, v))
        A_t[t] = edges

    min_d = dist_from_s[destination]
    has_w = {t: (t >= min_d) for t in range(t_max)}
    return A_t, has_w


def _estimate_qubit_count(
    dg: nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
    t_max: int,
    eliminate_b1: bool,
) -> int:
    A_t, has_w = _compute_step_reachability(dg, source, destination, t_max)
    eligible = set(ev_config.charging_stations) - {destination}
    C_t = {t: sorted(set(u for u, _ in A_t[t]) & eligible) for t in range(t_max)}
    m = ev_config.battery_bits
    L = 2 ** m
    delta = ev_config.quantize_charge_gain()
    needs_slack = delta not in (0, L // 2, L - 1) and delta < L

    n_edge = sum(len(v) for v in A_t.values())
    n_wait = sum(1 for v in has_w.values() if v)
    n_bat = (t_max - 1 if eliminate_b1 else t_max) * m
    n_chg = sum(len(v) for v in C_t.values())
    n_slack = sum(m for t in range(1, t_max) if C_t[t] and needs_slack)
    return n_edge + n_wait + n_bat + n_chg + n_slack


def _extract_corridor_subgraph(
    dg: nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
    t_max: int,
    max_qubits: int,
    eliminate_b1: bool,
) -> tuple[nx.DiGraph, str]:
    """
    If the full graph exceeds max_qubits, extract the union of top-K simple paths
    (combining shortest-distance and charging-station-visiting paths) so the QUBO
    fits within the classical Aer simulation budget while preserving optimal detours.
    """
    eligible = set(ev_config.charging_stations) - {destination}
    selected_edges: set[tuple[int, int]] = set()
    kept_paths: list[list[int]] = []

    # Candidate simple paths sorted by distance
    candidates = list(nx.shortest_simple_paths(dg, source, destination, weight="distance"))
    # Ensure at least shortest path + charging-station paths are prioritized
    prioritized: list[list[int]] = []
    other: list[list[int]] = []
    for p in candidates[:25]:
        if len(p) - 1 > t_max:
            continue
        if any(n in eligible for n in p[:-1]) or len(prioritized) < 2:
            prioritized.append(p)
        else:
            other.append(p)

    ordered = prioritized + other
    for p in ordered:
        trial_edges = selected_edges | {(p[i], p[i + 1]) for i in range(len(p) - 1)}
        sub = nx.DiGraph()
        for n, attrs in dg.nodes(data=True):
            sub.add_node(n, **attrs)
        for u, v in trial_edges:
            sub.add_edge(u, v, **dg[u][v])
        try:
            nq = _estimate_qubit_count(sub, source, destination, ev_config, t_max, eliminate_b1)
        except ValueError:
            continue
        if nq <= max_qubits:
            selected_edges = trial_edges
            kept_paths.append(p)
        if len(kept_paths) >= 6 and nq >= max_qubits - 2:
            break

    sub = nx.DiGraph()
    for n, attrs in dg.nodes(data=True):
        if any(n in e for e in selected_edges):
            sub.add_node(n, **attrs)
    for u, v in selected_edges:
        sub.add_edge(u, v, **dg[u][v])
    note = f"Corridor reduction kept {len(kept_paths)} candidate s->d paths ({len(selected_edges)} directed arcs) to fit <= {max_qubits} qubits."
    return sub, note


def build_ev_qubo(
    graph: nx.Graph | nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
    t_max: int | None = None,
    penalty_multiplier: float = 1.05,
    max_qubits: int = 20,
    allow_corridor_reduction: bool = True,
    eliminate_b1: bool | None = None,
) -> EVQuboModel:
    """
    Construct the exact QUBO and Ising Hamiltonian for battery-constrained EV routing.
    """
    dg_full = to_directed_graph(graph)
    sp_len = nx.shortest_path_length(dg_full, source=source, target=destination)
    if t_max is None:
        # Default horizon: minimum hops needed for shortest or 1-detour feasible route
        t_max = min(len(dg_full.nodes) - 1, max(3, sp_len))

    eligible = set(ev_config.charging_stations) - {destination}
    if eliminate_b1 is None:
        # Lossless algebraic substitution of step-1 battery when source has no charger
        eliminate_b1 = source not in eligible
    elif eliminate_b1 and (source in eligible):
        eliminate_b1 = False

    full_nq = _estimate_qubit_count(
        dg_full, source, destination, ev_config, t_max, eliminate_b1=eliminate_b1
    )

    dg = dg_full
    reduction_applied = False
    reduction_note = "Full exact graph (no subgraph reduction applied)."
    if full_nq > max_qubits and allow_corridor_reduction:
        dg, reduction_note = _extract_corridor_subgraph(
            dg_full, source, destination, ev_config, t_max, max_qubits, eliminate_b1
        )
        reduction_applied = True

    A_t, has_w = _compute_step_reachability(dg, source, destination, t_max)
    C_t = {t: sorted(set(u for u, _ in A_t[t]) & eligible) for t in range(t_max)}

    m_bits = ev_config.battery_bits
    L = 2 ** m_bits
    b0 = ev_config.quantize_initial_level()
    delta_chg = ev_config.quantize_charge_gain()

    qp = QuadraticProgram(name="ev_battery_routing")

    # 1. Decision variables
    x_vars: dict[tuple[int, int, int], str] = {}
    for t in range(t_max):
        for (u, v) in A_t[t]:
            name = f"x_{u}_{v}_t{t}"
            qp.binary_var(name)
            x_vars[(u, v, t)] = name

    w_vars: dict[int, str] = {}
    for t in range(t_max):
        if has_w[t]:
            name = f"w_t{t}"
            qp.binary_var(name)
            w_vars[t] = name

    b_vars: dict[tuple[int, int], str] = {}
    b_start_t = 2 if eliminate_b1 else 1
    for t in range(b_start_t, t_max + 1):
        for j in range(m_bits):
            name = f"b_t{t}_{j}"
            qp.binary_var(name)
            b_vars[(t, j)] = name

    c_vars: dict[tuple[int, int], str] = {}
    for t in range(t_max):
        for v in C_t[t]:
            name = f"c_{v}_t{t}"
            qp.binary_var(name)
            c_vars[(v, t)] = name

    # Penalty weight P > D_max guarantees exact separation of feasible vs infeasible states
    d_max_bound = sum(
        max((float(dg[u][v]["distance"]) for u, v in A_t[t]), default=0.0)
        for t in range(t_max)
    )
    P = penalty_multiplier * d_max_bound + 5.0

    # 2. Objective: minimize total distance
    obj_lin: dict[str, float] = {}
    obj_quad: dict[tuple[str, str], float] = {}

    def add_lin(vname: str, coeff: float) -> None:
        obj_lin[vname] = obj_lin.get(vname, 0.0) + coeff

    def add_quad(v1: str, v2: str, coeff: float) -> None:
        key = (v1, v2) if v1 <= v2 else (v2, v1)
        obj_quad[key] = obj_quad.get(key, 0.0) + coeff

    for (u, v, t), name in x_vars.items():
        add_lin(name, float(dg[u][v]["distance"]))

    # 3. Linear equality constraints (converted cleanly to quadratic penalties by QuadraticProgramToQubo)
    # 3a. One action per step t
    for t in range(t_max):
        lin = {x_vars[(u, v, t)]: 1.0 for (u, v) in A_t[t]}
        if t in w_vars:
            lin[w_vars[t]] = 1.0
        qp.linear_constraint(lin, "==", 1.0, name=f"step_{t}")

    # 3b. Flow conservation across steps t -> t+1
    for t in range(t_max - 1):
        nodes_t = set(v for _, v in A_t[t]) | set(u for u, _ in A_t[t + 1])
        for v in sorted(nodes_t):
            if v == source:
                continue
            lin: dict[str, float] = {}
            for u, vv in A_t[t]:
                if vv == v:
                    lin[x_vars[(u, vv, t)]] = lin.get(x_vars[(u, vv, t)], 0.0) + 1.0
            if v == destination:
                if t in w_vars:
                    lin[w_vars[t]] = lin.get(w_vars[t], 0.0) + 1.0
                if (t + 1) in w_vars:
                    lin[w_vars[t + 1]] = lin.get(w_vars[t + 1], 0.0) - 1.0
            else:
                for uu, vv in A_t[t + 1]:
                    if uu == v:
                        lin[x_vars[(uu, vv, t + 1)]] = lin.get(x_vars[(uu, vv, t + 1)], 0.0) - 1.0
            if lin:
                qp.linear_constraint(lin, "==", 0.0, name=f"flow_{v}_t{t}")

    # 3c. Battery state transitions
    for t in range(t_max):
        if t == 0 and eliminate_b1:
            # b1 = b0 - sum_{a in A_0} e_a x_{a,0}; penalize edges out of source exceeding b0
            for (u, v) in A_t[0]:
                e0 = ev_config.quantize_edge_energy(float(dg[u][v]["energy"]))
                if b0 - e0 < 0:
                    add_lin(x_vars[(u, v, 0)], P * float((e0 - b0) ** 2))
            continue

        lin_bat: dict[str, float] = {}
        for j in range(m_bits):
            lin_bat[b_vars[(t + 1, j)]] = float(2 ** j)

        rhs = 0.0
        if t == 0:
            rhs = float(b0)
        elif t == 1 and eliminate_b1:
            # Substitute b1 = b0 - sum_{a in A_0} e_a x_{a,0}
            rhs = float(b0)
            for (u, v) in A_t[0]:
                e0 = float(ev_config.quantize_edge_energy(float(dg[u][v]["energy"])))
                lin_bat[x_vars[(u, v, 0)]] = lin_bat.get(x_vars[(u, v, 0)], 0.0) + e0
        else:
            for j in range(m_bits):
                lin_bat[b_vars[(t, j)]] = lin_bat.get(b_vars[(t, j)], 0.0) - float(2 ** j)

        for v in C_t[t]:
            lin_bat[c_vars[(v, t)]] = -float(delta_chg)
        for (u, v) in A_t[t]:
            e_u = float(ev_config.quantize_edge_energy(float(dg[u][v]["energy"])))
            lin_bat[x_vars[(u, v, t)]] = lin_bat.get(x_vars[(u, v, t)], 0.0) + e_u

        qp.linear_constraint(lin_bat, "==", rhs, name=f"bat_t{t}")

    # 4. Quadratic penalties (zero-slack exact penalties)
    # 4a. Simple path (prevent node revisit / subtours)
    for v in dg.nodes():
        if v in (source, destination):
            continue
        inc = [x_vars[(u, vv, t)] for t in range(t_max) for (u, vv) in A_t[t] if vv == v]
        for i in range(len(inc)):
            for j in range(i + 1, len(inc)):
                add_quad(inc[i], inc[j], P)

    # 4b. Charging eligibility and capacity guard
    for t in range(t_max):
        # At most one charging flag per step
        c_list = [c_vars[(v, t)] for v in C_t[t]]
        for i in range(len(c_list)):
            for j in range(i + 1, len(c_list)):
                add_quad(c_list[i], c_list[j], P)

        for v in C_t[t]:
            cname = c_vars[(v, t)]
            if not (t == 0 and v == source):
                add_lin(cname, P)
                for (u, vv) in A_t[t]:
                    if u == v:
                        add_quad(cname, x_vars[(u, vv, t)], -P)

            # Capacity guard: b_t + delta_chg * c_{v,t} <= L - 1
            if delta_chg > 0:
                if t == 0:
                    if b0 + delta_chg > L - 1:
                        add_lin(cname, P)
                elif t == 1 and eliminate_b1:
                    # b1 = b0 - sum e_a x_{a,0}
                    for (u, vv) in A_t[0]:
                        e0 = ev_config.quantize_edge_energy(float(dg[u][vv]["energy"]))
                        if b0 - e0 + delta_chg > L - 1:
                            add_quad(cname, x_vars[(u, vv, 0)], P)
                else:
                    if delta_chg == L // 2:
                        # Exact zero-slack penalty: c_{v,t} * b_{t, m-1} == 0
                        add_quad(cname, b_vars[(t, m_bits - 1)], P)
                    elif delta_chg >= L - 1:
                        for j in range(m_bits):
                            add_quad(cname, b_vars[(t, j)], P)

        # General inequality fallback when delta_chg requires slack bits
        if C_t[t] and delta_chg not in (0, L // 2, L - 1) and delta_chg < L:
            if t >= 2 or (t == 1 and not eliminate_b1):
                cap_lin = {c_vars[(v, t)]: float(delta_chg) for v in C_t[t]}
                for j in range(m_bits):
                    cap_lin[b_vars[(t, j)]] = float(2 ** j)
                qp.linear_constraint(cap_lin, "<=", float(L - 1), name=f"cap_t{t}")

    qp.minimize(linear=obj_lin, quadratic=obj_quad)
    qubo = QuadraticProgramToQubo(penalty=P).convert(qp)
    ising_op, ising_offset = qubo.to_ising()

    var_names = [v.name for v in qubo.variables]
    var_index = {name: i for i, name in enumerate(var_names)}

    breakdown = {
        "edge_selection_vars": len(x_vars),
        "wait_state_vars": len(w_vars),
        "battery_state_vars": len(b_vars),
        "charging_decision_vars": len(c_vars),
        "slack_vars": max(0, len(var_names) - (len(x_vars) + len(w_vars) + len(b_vars) + len(c_vars))),
    }

    return EVQuboModel(
        qp=qp,
        qubo=qubo,
        ising_op=ising_op,
        ising_offset=float(ising_offset),
        num_qubits=ising_op.num_qubits,
        full_num_qubits=full_nq,
        reduction_applied=reduction_applied,
        reduction_note=reduction_note,
        penalty_weight=float(P),
        d_max_bound=float(d_max_bound),
        source=source,
        destination=destination,
        t_max=t_max,
        m_bits=m_bits,
        b0_units=b0,
        delta_chg_units=delta_chg,
        eliminate_b1=eliminate_b1,
        A_t=A_t,
        C_t=C_t,
        has_w=has_w,
        var_names=var_names,
        var_index=var_index,
        graph=dg,
        ev_config=ev_config,
        variable_breakdown=breakdown,
    )
