"""Tests for EV battery state updates, reserve checks, capacity capping, and charging decisions."""

from models.ev_battery import EVConfig, evaluate_route_battery
from models.road_network import load_sample_network


def test_battery_charging_explicit_partial_gain():
    spec = load_sample_network(5)
    ev = EVConfig(
        battery_capacity_kwh=40.0,
        initial_soc_pct=50.0,
        min_reserve_pct=25.0,
        charging_stations=[1, 3],
        charging_power_kw=50.0,
        charging_efficiency=0.80,
        charging_duration_hr=0.50,
    )
    assert abs(ev.charge_gain_kwh - 20.0) < 1e-6

    # Without charging on 0->1->2->4: 20 - 10 - 10 - 10 = -10 kWh -> infeasible
    no_chg = evaluate_route_battery(spec.graph, [0, 1, 2, 4], charging_decisions=set(), ev_config=ev)
    assert no_chg["feasible"] is False

    # With charging at node 1: 20 - 10 = 10 (+20 -> 30) - 10 = 20 - 10 = 10 kWh (25% reserve) -> feasible
    with_chg = evaluate_route_battery(spec.graph, [0, 1, 2, 4], charging_decisions={1}, ev_config=ev)
    assert with_chg["feasible"] is True
    assert abs(with_chg["total_distance_km"] - 14.0) < 1e-6
    assert abs(with_chg["total_energy_charged_kwh"] - 20.0) < 1e-6
    assert abs(with_chg["final_soc_pct"] - 25.0) < 1e-6


def test_battery_does_not_auto_fill_to_100_and_respects_capacity():
    spec = load_sample_network(5)
    # Small partial charge (+12 kWh) from 10 kWh -> 22 kWh (55% SoC, NOT 100%)
    ev = EVConfig(
        battery_capacity_kwh=40.0,
        initial_soc_pct=50.0,
        min_reserve_pct=25.0,
        charging_stations=[1],
        charging_power_kw=30.0,
        charging_efficiency=0.80,
        charging_duration_hr=0.50,
    )
    res = evaluate_route_battery(spec.graph, [0, 1, 2, 4], charging_decisions={1}, ev_config=ev)
    assert res["feasible"] is False  # 22 - 10 - 10 = 2 kWh < 10 kWh reserve!
    assert abs(res["soc_trace"][1]["departure_soc_pct"] - 55.0) < 1e-4

    # Large charge (+36 kWh) capped at capacity (40 kWh)
    ev_cap = EVConfig(
        battery_capacity_kwh=40.0,
        initial_soc_pct=50.0,
        min_reserve_pct=25.0,
        charging_stations=[1],
        charging_power_kw=90.0,
        charging_efficiency=0.80,
        charging_duration_hr=0.50,
    )
    res_cap = evaluate_route_battery(spec.graph, [0, 1, 2, 4], charging_decisions={1}, ev_config=ev_cap)
    assert res_cap["feasible"] is True
    assert res_cap["soc_trace"][1]["departure_kwh"] <= 40.0 + 1e-6


def test_ineligible_charging_node_rejected():
    spec = load_sample_network(5)
    ev = EVConfig(charging_stations=[3])  # node 1 is NOT a charging station
    res = evaluate_route_battery(spec.graph, [0, 1, 2, 4], charging_decisions={1}, ev_config=ev)
    assert res["feasible"] is False
