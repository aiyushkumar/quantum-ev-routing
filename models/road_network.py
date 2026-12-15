"""
Road network modelling using NetworkX for EV routing optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import networkx as nx


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_networks"

SAMPLE_NETWORK_FILES = {
    "5-Node Urban Corridor": DATA_DIR / "network_5_nodes.json",
    "6-Node Metro Grid": DATA_DIR / "network_6_nodes.json",
    "8-Node Highway Network": DATA_DIR / "network_8_nodes.json",
}


@dataclass
class RoadNetworkSpec:
    name: str
    description: str
    graph: nx.Graph | nx.DiGraph
    directed: bool
    default_source: int
    default_destination: int
    default_charging_stations: list[int]


def load_sample_network(key_or_nodes: str | int) -> RoadNetworkSpec:
    """Load one of the predefined sample road networks (5, 6, or 8 nodes)."""
    if isinstance(key_or_nodes, int):
        mapping = {
            5: "5-Node Urban Corridor",
            6: "6-Node Metro Grid",
            8: "8-Node Highway Network",
        }
        if key_or_nodes not in mapping:
            raise ValueError(f"Unsupported sample node count: {key_or_nodes}. Choose 5, 6, or 8.")
        key = mapping[key_or_nodes]
    else:
        key = key_or_nodes

    if key not in SAMPLE_NETWORK_FILES:
        raise ValueError(f"Unknown sample network '{key}'. Available: {list(SAMPLE_NETWORK_FILES.keys())}")

    path = SAMPLE_NETWORK_FILES[key]
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return network_from_dict(data)


def network_from_dict(data: dict[str, Any]) -> RoadNetworkSpec:
    """Construct a RoadNetworkSpec from a JSON-serializable dictionary."""
    directed = bool(data.get("directed", False))
    G: nx.Graph | nx.DiGraph = nx.DiGraph() if directed else nx.Graph()

    charging_default = set(data.get("default_charging_stations", []))
    for n in data["nodes"]:
        nid = int(n["id"])
        G.add_node(
            nid,
            name=str(n.get("name", f"N{nid}")),
            pos=(float(n.get("x", nid)), float(n.get("y", 0.0))),
            is_charging_station=(nid in charging_default),
        )

    for e in data["edges"]:
        u, v = int(e["u"]), int(e["v"])
        dist = float(e["distance"])
        energy = float(e.get("energy", dist * 1.5))
        ttime = float(e.get("travel_time", dist / 50.0))
        cost = float(e.get("road_cost", 0.0))
        G.add_edge(
            u,
            v,
            distance=dist,
            energy=energy,
            travel_time=ttime,
            road_cost=cost,
        )

    return RoadNetworkSpec(
        name=str(data.get("name", "Custom Network")),
        description=str(data.get("description", "")),
        graph=G,
        directed=directed,
        default_source=int(data.get("default_source", min(G.nodes()))),
        default_destination=int(data.get("default_destination", max(G.nodes()))),
        default_charging_stations=sorted(charging_default),
    )


def build_custom_network(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    directed: bool = False,
    charging_stations: list[int] | None = None,
    name: str = "Custom Road Network",
    default_source: int | None = None,
    default_destination: int | None = None,
) -> RoadNetworkSpec:
    """Build a custom RoadNetworkSpec from node and edge dictionaries."""
    if not nodes:
        raise ValueError("Custom network must contain at least 2 nodes.")
    node_ids = [int(n["id"]) for n in nodes]
    src = default_source if default_source is not None else node_ids[0]
    dst = default_destination if default_destination is not None else node_ids[-1]
    payload = {
        "name": name,
        "description": "User-configured custom road network.",
        "directed": directed,
        "default_source": src,
        "default_destination": dst,
        "default_charging_stations": list(charging_stations or []),
        "nodes": nodes,
        "edges": edges,
    }
    return network_from_dict(payload)


def to_directed_graph(graph: nx.Graph | nx.DiGraph) -> nx.DiGraph:
    """Return a directed view/copy of the road network preserving all node & edge attributes."""
    if isinstance(graph, nx.DiGraph):
        return graph.copy()
    dg = nx.DiGraph()
    for nid, attrs in graph.nodes(data=True):
        dg.add_node(nid, **attrs)
    for u, v, attrs in graph.edges(data=True):
        dg.add_edge(u, v, **attrs)
        dg.add_edge(v, u, **attrs)
    return dg


def validate_network(graph: nx.Graph | nx.DiGraph, source: int, destination: int) -> tuple[bool, str]:
    """Check basic structural validity and s->d connectivity."""
    if source not in graph.nodes:
        return False, f"Source node {source} is not in the graph."
    if destination not in graph.nodes:
        return False, f"Destination node {destination} is not in the graph."
    if source == destination:
        return False, "Source and destination must be different nodes."
    if not nx.has_path(graph, source, destination):
        return False, f"No path exists from node {source} to node {destination}."
    for u, v, data in graph.edges(data=True):
        if float(data.get("distance", 0.0)) <= 0:
            return False, f"Edge ({u}, {v}) must have positive distance."
        if float(data.get("energy", 0.0)) < 0:
            return False, f"Edge ({u}, {v}) cannot have negative energy consumption."
    return True, "OK"
