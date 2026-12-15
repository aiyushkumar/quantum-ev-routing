"""
Classical Dijkstra shortest-path solver with EV battery feasibility diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import time
from typing import Any

import networkx as nx

from models.ev_battery import EVConfig, evaluate_route_battery


@dataclass
class DijkstraResult:
    route: list[int]
    total_distance_km: float
    total_energy_kwh: float
    total_travel_time_hr: float
    total_road_cost: float
    feasible: bool
    feasible_with_enroute_charging: bool
    enroute_charging_nodes: list[int]
    violation_reason: str | None
    min_soc_pct: float
    final_soc_pct: float
    soc_trace: list[dict[str, Any]]
    execution_time_s: float
    objective_value: float


def solve_dijkstra(
    graph: nx.Graph | nx.DiGraph,
    source: int,
    destination: int,
    ev_config: EVConfig,
    weight: str = "distance",
) -> DijkstraResult:
    """
    Find the minimum-distance route via NetworkX Dijkstra and assess EV battery feasibility.

    Naive Dijkstra minimizes distance without battery constraints or charging decisions.
    For diagnostic transparency, we also check if charging at stations that happen to lie
    on the shortest-distance path could salvage feasibility.
    """
    t0 = time.perf_counter()
    route = nx.shortest_path(graph, source=source, target=destination, weight=weight)
    elapsed = time.perf_counter() - t0

    eval_naive = evaluate_route_battery(graph, route, charging_decisions=set(), ev_config=ev_config)

    # Diagnostic check: if any eligible stations sit on the Dijkstra path, could charging help?
    eligible_on_path = [
        u for u in route[:-1] if u in set(ev_config.charging_stations)
    ]
    best_assisted = eval_naive
    best_chg_nodes: list[int] = []
    if not eval_naive["feasible"] and eligible_on_path:
        for r in range(1, len(eligible_on_path) + 1):
            for combo in itertools.combinations(eligible_on_path, r):
                cand = evaluate_route_battery(graph, route, set(combo), ev_config)
                if cand["feasible"]:
                    best_assisted = cand
                    best_chg_nodes = list(combo)
                    break
            if best_chg_nodes:
                break

    return DijkstraResult(
        route=[int(n) for n in route],
        total_distance_km=eval_naive["total_distance_km"],
        total_energy_kwh=eval_naive["total_energy_consumed_kwh"],
        total_travel_time_hr=eval_naive["total_travel_time_hr"],
        total_road_cost=eval_naive["total_road_cost"],
        feasible=eval_naive["feasible"],
        feasible_with_enroute_charging=best_assisted["feasible"],
        enroute_charging_nodes=best_chg_nodes,
        violation_reason=eval_naive["violation_reason"],
        min_soc_pct=eval_naive["min_soc_pct"],
        final_soc_pct=eval_naive["final_soc_pct"],
        soc_trace=eval_naive["soc_trace"],
        execution_time_s=elapsed,
        objective_value=eval_naive["total_distance_km"],
    )
