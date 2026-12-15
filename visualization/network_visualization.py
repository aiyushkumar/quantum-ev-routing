"""
Road network visualization using Plotly (interactive) and Matplotlib (publication PNG).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
import plotly.graph_objects as go


def _get_positions(graph: nx.Graph | nx.DiGraph) -> dict[int, tuple[float, float]]:
    pos = {}
    missing = False
    for n, data in graph.nodes(data=True):
        if "pos" in data and data["pos"] is not None:
            pos[n] = (float(data["pos"][0]), float(data["pos"][1]))
        else:
            missing = True
    if missing or len(pos) < len(graph.nodes):
        pos = nx.spring_layout(graph, seed=42)
    return pos


def plot_road_network_plotly(
    graph: nx.Graph | nx.DiGraph,
    source: int,
    destination: int,
    charging_stations: list[int] | set[int],
    routes: dict[str, list[int]] | None = None,
    title: str = "EV Road Network Topology",
) -> go.Figure:
    """Create an interactive Plotly visualization of the road network and selected routes."""
    pos = _get_positions(graph)
    chg_set = set(charging_stations)
    fig = go.Figure()

    # Base road edges
    drawn_undirected = set()
    edge_label_x, edge_label_y, edge_label_text = [], [], []
    for u, v, data in graph.edges(data=True):
        if not isinstance(graph, nx.DiGraph):
            key = tuple(sorted((u, v)))
            if key in drawn_undirected:
                continue
            drawn_undirected.add(key)

        x0, y0 = pos[u]
        x1, y1 = pos[v]
        dist = float(data.get("distance", 0.0))
        eng = float(data.get("energy", 0.0))
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(width=2, color="#94a3b8"),
                hoverinfo="text",
                text=f"Edge ({u} - {v}): {dist:.1f} km | {eng:.1f} kWh",
                showlegend=False,
            )
        )
        edge_label_x.append(0.5 * (x0 + x1))
        edge_label_y.append(0.5 * (y0 + y1))
        edge_label_text.append(f"{dist:.1f} km<br>({eng:.0f} kWh)")

    fig.add_trace(
        go.Scatter(
            x=edge_label_x,
            y=edge_label_y,
            mode="text",
            text=edge_label_text,
            textfont=dict(size=10, color="#334155"),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Overlay selected routes
    palette = {
        "Dijkstra (Shortest)": ("#ef4444", "dash", 4, 0.06),
        "Classical MILP": ("#10b981", "solid", 5, 0.0),
        "Ideal QAOA": ("#2563eb", "dot", 4, -0.06),
        "Noisy QAOA": ("#f59e0b", "dashdot", 3, -0.10),
    }
    if routes:
        for idx, (label, route) in enumerate(routes.items()):
            if not route or len(route) < 2:
                continue
            color, dash, width, offset = palette.get(
                label, ("#6366f1", "solid", 3, 0.03 * (idx + 1))
            )
            rx, ry = [], []
            for k in range(len(route) - 1):
                x0, y0 = pos[route[k]]
                x1, y1 = pos[route[k + 1]]
                dx, dy = x1 - x0, y1 - y0
                norm = max(1e-6, (dx * dx + dy * dy) ** 0.5)
                ox, oy = -dy / norm * offset, dx / norm * offset
                rx.extend([x0 + ox, x1 + ox, None])
                ry.extend([y0 + oy, y1 + oy, None])
            fig.add_trace(
                go.Scatter(
                    x=rx,
                    y=ry,
                    mode="lines",
                    line=dict(color=color, width=width, dash=dash),
                    name=f"{label}: {' → '.join(map(str, route))}",
                )
            )

    # Plot nodes grouped by role
    role_groups: dict[str, dict[str, Any]] = {
        "Source": {"nodes": [], "color": "#2563eb", "symbol": "circle", "size": 24},
        "Destination": {"nodes": [], "color": "#dc2626", "symbol": "star", "size": 26},
        "Charging Station": {"nodes": [], "color": "#16a34a", "symbol": "diamond", "size": 22},
        "Transit Node": {"nodes": [], "color": "#475569", "symbol": "circle", "size": 19},
    }
    for n in graph.nodes():
        if n == source:
            role_groups["Source"]["nodes"].append(n)
        elif n == destination:
            role_groups["Destination"]["nodes"].append(n)
        elif n in chg_set:
            role_groups["Charging Station"]["nodes"].append(n)
        else:
            role_groups["Transit Node"]["nodes"].append(n)

    for role, cfg in role_groups.items():
        if not cfg["nodes"]:
            continue
        nx_list = [pos[n][0] for n in cfg["nodes"]]
        ny_list = [pos[n][1] for n in cfg["nodes"]]
        labels = [
            f"{n}: {graph.nodes[n].get('name', f'N{n}')}"
            + (" ⚡" if n in chg_set else "")
            for n in cfg["nodes"]
        ]
        fig.add_trace(
            go.Scatter(
                x=nx_list,
                y=ny_list,
                mode="markers+text",
                marker=dict(
                    size=cfg["size"],
                    color=cfg["color"],
                    symbol=cfg["symbol"],
                    line=dict(width=2, color="white"),
                ),
                text=labels,
                textposition="top center",
                textfont=dict(size=11, color="#0f172a"),
                name=role,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=title,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
        plot_bgcolor="#f8fafc",
        paper_bgcolor="white",
        height=470,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def plot_road_network_matplotlib(
    graph: nx.Graph | nx.DiGraph,
    source: int,
    destination: int,
    charging_stations: list[int] | set[int],
    routes: dict[str, list[int]] | None = None,
    title: str = "EV Road Network & Selected Routes",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Create a publication-quality Matplotlib figure of the road network."""
    pos = _get_positions(graph)
    chg_set = set(charging_stations)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    ax.set_facecolor("#f8fafc")

    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#94a3b8", width=1.8, alpha=0.8)

    edge_labels = {
        (u, v): f"{d.get('distance', 0):.0f}km / {d.get('energy', 0):.0f}kWh"
        for u, v, d in graph.edges(data=True)
    }
    nx.draw_networkx_edge_labels(
        graph, pos, edge_labels=edge_labels, ax=ax, font_size=7.5, font_color="#334155", rotate=False
    )

    # Highlight routes
    style_map = {
        "Dijkstra (Shortest)": ("#ef4444", "--", 3.0, 0.07),
        "Classical MILP": ("#10b981", "-", 3.6, 0.0),
        "Ideal QAOA": ("#2563eb", ":", 2.8, -0.07),
        "Noisy QAOA": ("#f59e0b", "-.", 2.4, -0.12),
    }
    legend_handles = []
    if routes:
        for label, route in routes.items():
            if not route or len(route) < 2:
                continue
            color, ls, lw, offset = style_map.get(label, ("#6366f1", "-", 2.5, 0.05))
            for i in range(len(route) - 1):
                x0, y0 = pos[route[i]]
                x1, y1 = pos[route[i + 1]]
                dx, dy = x1 - x0, y1 - y0
                norm = max(1e-6, float(np.hypot(dx, dy)))
                ox, oy = -dy / norm * offset, dx / norm * offset
                ax.plot([x0 + ox, x1 + ox], [y0 + oy, y1 + oy], color=color, linestyle=ls, linewidth=lw, zorder=3)
            legend_handles.append(mpatches.Patch(color=color, label=f"{label}: {'->'.join(map(str, route))}"))

    node_colors = []
    for n in graph.nodes():
        if n == source:
            node_colors.append("#2563eb")
        elif n == destination:
            node_colors.append("#dc2626")
        elif n in chg_set:
            node_colors.append("#16a34a")
        else:
            node_colors.append("#475569")

    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=node_colors, node_size=580, edgecolors="white", linewidths=2.0)
    node_labels = {
        n: f"{n}: {graph.nodes[n].get('name', f'N{n}')}" + (" [CHG]" if n in chg_set else "")
        for n in graph.nodes()
    }
    for n, (x, y) in pos.items():
        ax.text(x, y + 0.16, node_labels[n], fontsize=8.5, fontweight="bold", ha="center", color="#0f172a")

    legend_handles.extend([
        mpatches.Patch(color="#2563eb", label="Source"),
        mpatches.Patch(color="#dc2626", label="Destination"),
        mpatches.Patch(color="#16a34a", label="Charging Station"),
        mpatches.Patch(color="#475569", label="Transit Node"),
    ])
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.8, frameon=True)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    ax.axis("off")
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
