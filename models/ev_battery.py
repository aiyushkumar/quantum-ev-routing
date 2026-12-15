"""
EV battery configuration, discretization helpers, and route feasibility evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import networkx as nx


@dataclass
class EVConfig:
    """Configuration for the Electric Vehicle battery and charging model."""

    battery_capacity_kwh: float = 40.0
    initial_soc_pct: float = 50.0
    min_reserve_pct: float = 25.0
    energy_per_km: float = 1.5
    charging_stations: list[int] = field(default_factory=lambda: [1, 3])
    charging_power_kw: float = 50.0
    charging_efficiency: float = 0.80
    charging_duration_hr: float = 0.50
    battery_bits: int = 2  # m bits => L = 2^m discrete levels

    def __post_init__(self) -> None:
        if self.battery_capacity_kwh <= 0:
            raise ValueError("Battery capacity must be positive.")
        if not (0.0 < self.initial_soc_pct <= 100.0):
            raise ValueError("Initial SoC must be in (0, 100].")
        if not (0.0 <= self.min_reserve_pct < 100.0):
            raise ValueError("Minimum reserve SoC must be in [0, 100).")
        if self.min_reserve_pct > self.initial_soc_pct:
            raise ValueError("Initial SoC cannot be below minimum reserve SoC.")
        if self.charging_power_kw < 0:
            raise ValueError("Charging power must be non-negative.")
        if not (0.0 < self.charging_efficiency <= 1.0):
            raise ValueError("Charging efficiency must be in (0, 1].")
        if self.charging_duration_hr < 0:
            raise ValueError("Charging duration must be non-negative.")
        if self.battery_bits < 1 or self.battery_bits > 4:
            raise ValueError("battery_bits must be between 1 and 4.")

    @property
    def initial_energy_kwh(self) -> float:
        return self.battery_capacity_kwh * (self.initial_soc_pct / 100.0)

    @property
    def min_reserve_kwh(self) -> float:
        return self.battery_capacity_kwh * (self.min_reserve_pct / 100.0)

    @property
    def usable_span_kwh(self) -> float:
        return max(1e-6, self.battery_capacity_kwh - self.min_reserve_kwh)

    @property
    def charge_gain_kwh(self) -> float:
        """Explicit partial charging gain: Delta_B = eta * P_chg * Delta_t."""
        return self.charging_efficiency * self.charging_power_kw * self.charging_duration_hr

    @property
    def num_battery_levels(self) -> int:
        return 2 ** self.battery_bits

    @property
    def discretization_step_kwh(self) -> float:
        """Energy per discrete battery unit above reserve."""
        return self.usable_span_kwh / (self.num_battery_levels - 1)

    def quantize_initial_level(self) -> int:
        """Conservative floor quantization of initial usable battery units."""
        usable_init = max(0.0, self.initial_energy_kwh - self.min_reserve_kwh)
        val = int(math.floor((usable_init + 1e-9) / self.discretization_step_kwh))
        return min(self.num_battery_levels - 1, max(0, val))

    def quantize_charge_gain(self) -> int:
        """Conservative floor quantization of one charging session in discrete units."""
        val = int(math.floor((self.charge_gain_kwh + 1e-9) / self.discretization_step_kwh))
        return max(0, min(self.num_battery_levels - 1, val))

    def quantize_edge_energy(self, energy_kwh: float) -> int:
        """Conservative ceiling quantization of edge energy consumption in discrete units."""
        if energy_kwh <= 0:
            return 0
        # Use exact division check with tolerance so exact multiples aren't bumped up
        ratio = energy_kwh / self.discretization_step_kwh
        if abs(ratio - round(ratio)) < 1e-7:
            return max(1, int(round(ratio)))
        return max(1, int(math.ceil(ratio)))

    def level_to_kwh(self, level: int) -> float:
        return self.min_reserve_kwh + level * self.discretization_step_kwh

    def level_to_soc_pct(self, level: int) -> float:
        return 100.0 * self.level_to_kwh(level) / self.battery_capacity_kwh

    def to_dict(self) -> dict[str, Any]:
        return {
            "battery_capacity_kwh": self.battery_capacity_kwh,
            "initial_soc_pct": self.initial_soc_pct,
            "min_reserve_pct": self.min_reserve_pct,
            "energy_per_km": self.energy_per_km,
            "charging_stations": list(self.charging_stations),
            "charging_power_kw": self.charging_power_kw,
            "charging_efficiency": self.charging_efficiency,
            "charging_duration_hr": self.charging_duration_hr,
            "battery_bits": self.battery_bits,
            "charge_gain_kwh": self.charge_gain_kwh,
            "discretization_step_kwh": self.discretization_step_kwh,
        }


def evaluate_route_battery(
    graph: nx.Graph,
    route: list[int],
    charging_decisions: set[int] | list[int] | None,
    ev_config: EVConfig,
) -> dict[str, Any]:
    """
    Evaluate exact continuous-physics battery trajectory along a route.

    Charging model:
    At any visited node u (except destination) where u in charging_decisions and
    u in ev_config.charging_stations, the EV may initiate a charging session
    before traversing the outgoing edge, gaining:
        Delta_B = min(C_bat - B_arr, eta * P_chg * Delta_t)
    (strictly respecting battery capacity and never blindly resetting to 100%).
    """
    if not route or len(route) < 2:
        return {
            "feasible": False,
            "violation_reason": "Route must contain at least source and destination.",
            "total_distance_km": 0.0,
            "total_energy_consumed_kwh": 0.0,
            "total_energy_charged_kwh": 0.0,
            "total_travel_time_hr": 0.0,
            "total_road_cost": 0.0,
            "min_soc_pct": ev_config.initial_soc_pct,
            "final_soc_pct": ev_config.initial_soc_pct,
            "soc_trace": [],
        }

    chg_set = set(charging_decisions or [])
    eligible = set(ev_config.charging_stations)

    cap = ev_config.battery_capacity_kwh
    reserve = ev_config.min_reserve_kwh
    current_kwh = ev_config.initial_energy_kwh

    total_dist = 0.0
    total_energy = 0.0
    total_charged = 0.0
    total_time = 0.0
    total_cost = 0.0
    min_kwh = current_kwh
    feasible = True
    violation_reason: str | None = None
    soc_trace: list[dict[str, Any]] = []

    for idx, u in enumerate(route):
        is_dest = idx == len(route) - 1
        arr_kwh = current_kwh
        arr_soc = 100.0 * arr_kwh / cap
        charged_here = 0.0

        if not is_dest and u in chg_set:
            if u not in eligible:
                feasible = False
                violation_reason = f"Node {u} is not an eligible charging station."
            elif arr_kwh + ev_config.charge_gain_kwh > cap + 1e-6:
                # Cap physical charge to battery capacity (or flag if strict)
                charged_here = max(0.0, cap - arr_kwh)
                current_kwh = arr_kwh + charged_here
                total_charged += charged_here
                total_time += ev_config.charging_duration_hr * (
                    charged_here / max(1e-9, ev_config.charge_gain_kwh)
                )
            else:
                charged_here = ev_config.charge_gain_kwh
                current_kwh = arr_kwh + charged_here
                total_charged += charged_here
                total_time += ev_config.charging_duration_hr

        dep_kwh = current_kwh
        dep_soc = 100.0 * dep_kwh / cap
        step_ok = arr_kwh >= reserve - 1e-6 and dep_kwh <= cap + 1e-6
        if arr_kwh < reserve - 1e-6 and violation_reason is None:
            feasible = False
            violation_reason = (
                f"Battery dropped below minimum reserve ({ev_config.min_reserve_pct:.1f}%) "
                f"at node {u} ({arr_soc:.1f}%)."
            )

        node_name = graph.nodes[u].get("name", str(u)) if u in graph.nodes else str(u)
        soc_trace.append(
            {
                "step": idx,
                "node": u,
                "node_name": node_name,
                "arrival_kwh": round(arr_kwh, 4),
                "arrival_soc_pct": round(arr_soc, 2),
                "charged_kwh": round(charged_here, 4),
                "departure_kwh": round(dep_kwh, 4),
                "departure_soc_pct": round(dep_soc, 2),
                "feasible_step": step_ok,
            }
        )

        if not is_dest:
            v = route[idx + 1]
            if not graph.has_edge(u, v):
                feasible = False
                violation_reason = f"Disconnected edge ({u} -> {v})."
                break
            edge_data = graph[u][v]
            d_uv = float(edge_data.get("distance", 0.0))
            e_uv = float(edge_data.get("energy", d_uv * ev_config.energy_per_km))
            t_uv = float(edge_data.get("travel_time", d_uv / 50.0))
            c_uv = float(edge_data.get("road_cost", 0.0))

            total_dist += d_uv
            total_energy += e_uv
            total_time += t_uv
            total_cost += c_uv

            current_kwh = dep_kwh - e_uv
            min_kwh = min(min_kwh, current_kwh)
            if current_kwh < reserve - 1e-6 and feasible:
                feasible = False
                violation_reason = (
                    f"Battery fell below minimum reserve ({reserve:.1f} kWh / "
                    f"{ev_config.min_reserve_pct:.1f}%) on edge ({u}->{v}): "
                    f"{current_kwh:.2f} kWh remaining."
                )

    return {
        "feasible": feasible,
        "violation_reason": violation_reason,
        "total_distance_km": round(total_dist, 4),
        "total_energy_consumed_kwh": round(total_energy, 4),
        "total_energy_charged_kwh": round(total_charged, 4),
        "total_travel_time_hr": round(total_time, 4),
        "total_road_cost": round(total_cost, 4),
        "min_soc_pct": round(100.0 * min_kwh / cap, 2),
        "final_soc_pct": round(100.0 * current_kwh / cap, 2),
        "soc_trace": soc_trace,
    }
