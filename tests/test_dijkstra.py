"""Tests for Dijkstra classical shortest-path and battery feasibility checks."""

from algorithms.dijkstra import solve_dijkstra
from models.ev_battery import EVConfig
from models.road_network import load_sample_network


def test_dijkstra_shortest_path_and_infeasibility_detection():
    for n, expected_route, expected_dist in [
        (5, [0, 2, 4], 11.0),
        (6, [0, 2, 3, 5], 15.0),
        (8, [0, 1, 3, 5, 7], 20.0),
    ]:
        spec = load_sample_network(n)
        ev = EVConfig(charging_stations=spec.default_charging_stations)
        res = solve_dijkstra(spec.graph, spec.default_source, spec.default_destination, ev)
        assert res.route == expected_route
        assert abs(res.total_distance_km - expected_dist) < 1e-6
        assert res.feasible is False
        assert res.violation_reason is not None


def test_dijkstra_feasible_with_large_battery():
    spec = load_sample_network(5)
    ev = EVConfig(
        battery_capacity_kwh=80.0,
        initial_soc_pct=80.0,
        min_reserve_pct=20.0,
        charging_stations=spec.default_charging_stations,
    )
    res = solve_dijkstra(spec.graph, spec.default_source, spec.default_destination, ev)
    assert res.route == [0, 2, 4]
    assert res.feasible is True
    assert res.violation_reason is None
