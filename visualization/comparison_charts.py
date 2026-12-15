"""
Research-grade interactive Plotly charts and Matplotlib publication figures
for comparing Dijkstra, Classical MILP, Ideal QAOA, and Noisy QAOA.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


METHOD_COLORS = {
    "Dijkstra": "#ef4444",
    "Classical MILP": "#10b981",
    "Ideal QAOA": "#2563eb",
    "Noisy QAOA": "#f59e0b",
}


def plot_metric_comparison_plotly(
    comparison_df: pd.DataFrame,
    metric_col: str,
    title: str,
    y_label: str,
    log_y: bool = False,
) -> go.Figure:
    """Bar chart comparing methods on a numeric metric (distance, energy, or execution time)."""
    df = comparison_df.copy()
    colors = [METHOD_COLORS.get(m, "#6366f1") for m in df["Method"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Method"],
                y=df[metric_col],
                marker_color=colors,
                text=[
                    f"{v:.4f}" if metric_col == "Execution Time (s)" else (f"{v:.2f}" if pd.notna(v) else "N/A")
                    for v in df[metric_col]
                ],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Optimization Method",
        yaxis_title=y_label,
        yaxis_type="log" if log_y else "linear",
        template="plotly_white",
        height=390,
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def plot_soc_trajectory_plotly(
    traces: dict[str, list[dict[str, Any]]],
    min_reserve_pct: float,
    title: str = "Battery State of Charge (SoC) Along Route",
) -> go.Figure:
    """Plot step-by-step SoC trajectory (showing arrival, charging jump, and departure)."""
    fig = go.Figure()
    palette = {
        "Dijkstra": ("#ef4444", "dash"),
        "Classical MILP": ("#10b981", "solid"),
        "Ideal QAOA": ("#2563eb", "dot"),
        "Noisy QAOA": ("#f59e0b", "dashdot"),
    }
    for label, trace in traces.items():
        if not trace:
            continue
        x_vals, y_vals, text_vals = [], [], []
        for row in trace:
            step = row["step"]
            node_lbl = f"S{step}: {row['node_name']} ({row['node']})"
            x_vals.append(node_lbl)
            y_vals.append(row["arrival_soc_pct"])
            text_vals.append(f"Arrival: {row['arrival_soc_pct']:.1f}%")
            if row["charged_kwh"] > 1e-6:
                x_vals.append(f"{node_lbl} [CHG]")
                y_vals.append(row["departure_soc_pct"])
                text_vals.append(f"After +{row['charged_kwh']:.1f} kWh: {row['departure_soc_pct']:.1f}%")

        color, dash = palette.get(label, ("#6366f1", "solid"))
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=3, dash=dash),
                marker=dict(size=8),
                text=text_vals,
            )
        )

    fig.add_hline(
        y=min_reserve_pct,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Min Reserve ({min_reserve_pct:.0f}%)",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=100.0,
        line_dash="dot",
        line_color="#16a34a",
        annotation_text="Battery Capacity (100%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        xaxis_title="Route Step / Node",
        yaxis_title="State of Charge (%)",
        yaxis=dict(range=[-5, 110]),
        template="plotly_white",
        height=420,
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def plot_bitstring_distribution_plotly(
    top_bitstrings: list[dict[str, Any]],
    title: str = "QAOA Measurement Probability Distribution (Top Bitstrings)",
) -> go.Figure:
    """Bar chart of top measured QAOA bitstrings colored by EV route feasibility."""
    if not top_bitstrings:
        return go.Figure()
    df = pd.DataFrame(top_bitstrings)
    colors = ["#10b981" if f else "#94a3b8" for f in df["feasible"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["bitstring"],
                y=df["probability"],
                marker_color=colors,
                text=[
                    f"Route: {r}<br>E={e:.1f}" for r, e in zip(df["route"], df["qubo_energy"])
                ],
                hovertemplate="Bitstring: %{x}<br>Prob: %{y:.4f}<br>%{text}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Measured Bitstring (Green = Battery-Feasible EV Route)",
        yaxis_title="Measurement Probability",
        xaxis_tickangle=-40,
        template="plotly_white",
        height=420,
        margin=dict(l=40, r=20, t=55, b=90),
    )
    return fig


def plot_convergence_plotly(
    cost_history: list[float],
    title: str = "QAOA Classical Optimizer Convergence",
) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Scatter(
                x=list(range(1, len(cost_history) + 1)),
                y=cost_history,
                mode="lines+markers",
                line=dict(color="#2563eb", width=2.5),
                marker=dict(size=5),
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Optimizer Evaluation",
        yaxis_title="QUBO Objective / CVaR Energy",
        template="plotly_white",
        height=350,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_depth_comparison_plotly(depth_df: pd.DataFrame) -> go.Figure:
    """Plot QAOA depth p vs approximation ratio and feasible probability."""
    if depth_df.empty:
        return go.Figure()
    agg = (
        depth_df.groupby("p_reps", as_index=False)
        .agg(
            mean_ar=("approximation_ratio", "mean"),
            std_ar=("approximation_ratio", "std"),
            mean_feas=("feasible_probability", "mean"),
            std_feas=("feasible_probability", "std"),
        )
        .fillna(0.0)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[f"p={int(p)}" for p in agg["p_reps"]],
            y=agg["mean_ar"],
            error_y=dict(type="data", array=agg["std_ar"]),
            name="Approximation Ratio",
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[f"p={int(p)}" for p in agg["p_reps"]],
            y=agg["mean_feas"] * 100.0,
            error_y=dict(type="data", array=agg["std_feas"] * 100.0),
            name="Feasible Prob (%)",
            marker_color="#10b981",
            yaxis="y2",
        )
    )
    fig.update_layout(
        title="QAOA Depth (p) vs. Solution Quality & Feasible Probability",
        xaxis_title="Circuit Depth (p layers)",
        yaxis=dict(title="Approximation Ratio (D* / D_QAOA)", range=[0, 1.15]),
        yaxis2=dict(title="Feasible Sample Prob (%)", overlaying="y", side="right"),
        barmode="group",
        template="plotly_white",
        height=400,
    )
    return fig


def plot_ideal_vs_noisy_plotly(noise_df: pd.DataFrame) -> go.Figure:
    """Plot Ideal vs Noisy QAOA feasible probability and approximation ratio across noise levels."""
    if noise_df.empty:
        return go.Figure()
    agg = (
        noise_df.groupby("noise_label", as_index=False)
        .agg(
            mean_feas=("feasible_probability", "mean"),
            mean_ar=("approximation_ratio", "mean"),
            mean_opt=("optimal_probability", "mean"),
        )
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=agg["noise_label"],
            y=agg["mean_ar"],
            name="Approximation Ratio",
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            x=agg["noise_label"],
            y=agg["mean_feas"] * 100.0,
            name="Feasible Prob (%)",
            marker_color="#f59e0b",
        )
    )
    fig.update_layout(
        title="Ideal vs. Noisy QAOA Performance Sensitivity",
        xaxis_title="Simulation Noise Regime",
        yaxis_title="Metric Value",
        barmode="group",
        template="plotly_white",
        height=400,
    )
    return fig


# ---------- Publication-quality Matplotlib PNG exporters ----------

def save_distance_energy_time_png(
    comparison_df: pd.DataFrame,
    save_dir: str | Path,
) -> dict[str, Path]:
    """Export Distance, Energy Consumption, and Execution Time bar charts as PNGs."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    specs = [
        ("distance_comparison.png", "Distance (km)", "Route Distance Comparison", "Distance (km)", False),
        ("energy_comparison.png", "Energy Consumed (kWh)", "Energy Consumption Comparison", "Energy Consumed (kWh)", False),
        ("execution_time_comparison.png", "Execution Time (s)", "Execution Time Comparison (Log Scale)", "Execution Time (s)", True),
    ]
    for fname, col, title, ylabel, log_y in specs:
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=180)
        vals = comparison_df[col].fillna(0.0).astype(float).tolist()
        methods = comparison_df["Method"].tolist()
        colors = [METHOD_COLORS.get(m, "#6366f1") for m in methods]
        bars = ax.bar(methods, vals, color=colors, edgecolor="#1e293b", linewidth=0.8)
        if log_y:
            ax.set_yscale("log")
        for bar, v in zip(bars, comparison_df[col]):
            if pd.notna(v):
                lbl = f"{v:.4f}" if col == "Execution Time (s)" else f"{v:.1f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() * (1.12 if log_y else 1.02),
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        out = save_dir / fname
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths[fname] = out
    return paths


def save_soc_trajectory_png(
    traces: dict[str, list[dict[str, Any]]],
    min_reserve_pct: float,
    save_path: str | Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=180)
    styles = {
        "Dijkstra": ("#ef4444", "--", "o"),
        "Classical MILP": ("#10b981", "-", "s"),
        "Ideal QAOA": ("#2563eb", ":", "^"),
        "Noisy QAOA": ("#f59e0b", "-.", "D"),
    }
    for label, trace in traces.items():
        if not trace:
            continue
        xs, ys = [], []
        idx = 0
        for row in trace:
            xs.append(idx)
            ys.append(row["arrival_soc_pct"])
            idx += 1
            if row["charged_kwh"] > 1e-6:
                xs.append(idx - 0.5)
                ys.append(row["departure_soc_pct"])
        c, ls, mk = styles.get(label, ("#6366f1", "-", "o"))
        ax.plot(xs, ys, color=c, linestyle=ls, marker=mk, linewidth=2.2, label=label)

    ax.axhline(min_reserve_pct, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Min Reserve ({min_reserve_pct:.0f}%)")
    ax.axhline(100.0, color="#16a34a", linestyle=":", linewidth=1.2, label="Capacity (100%)")
    ax.set_title("Battery State of Charge (SoC) Trajectory Along Route", fontsize=11, fontweight="bold")
    ax.set_xlabel("Route Step Index", fontsize=9.5)
    ax.set_ylabel("State of Charge (%)", fontsize=9.5)
    ax.set_ylim(-5, 110)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="best")
    plt.tight_layout()
    out = Path(save_path)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def save_qaoa_experiment_pngs(
    exp_df: pd.DataFrame,
    save_dir: str | Path,
    top_bitstrings: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Save QAOA depth, ideal vs noisy, feasible probability, and bitstring distribution PNGs."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Depth vs solution quality
    d_df = exp_df[exp_df["experiment"] == "Exp4_Depth_Comparison"]
    if not d_df.empty:
        agg = d_df.groupby("p_reps", as_index=False).agg(
            mean_ar=("approximation_ratio", "mean"),
            std_ar=("approximation_ratio", "std"),
            mean_feas=("feasible_probability", "mean"),
            std_feas=("feasible_probability", "std"),
        ).fillna(0.0)
        fig, ax1 = plt.subplots(figsize=(7.0, 4.2), dpi=180)
        x = np.arange(len(agg))
        w = 0.35
        ax1.bar(x - w / 2, agg["mean_ar"], w, yerr=agg["std_ar"], color="#2563eb", label="Approximation Ratio", capsize=4)
        ax1.set_ylabel("Approximation Ratio", color="#2563eb", fontsize=9.5)
        ax1.set_ylim(0, 1.2)
        ax2 = ax1.twinx()
        ax2.bar(x + w / 2, agg["mean_feas"] * 100.0, w, yerr=agg["std_feas"] * 100.0, color="#10b981", label="Feasible Prob (%)", capsize=4)
        ax2.set_ylabel("Feasible Sample Probability (%)", color="#10b981", fontsize=9.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"p = {int(p)}" for p in agg["p_reps"]])
        ax1.set_title("QAOA Depth (p) vs. Solution Quality & Feasible Probability", fontsize=11, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        out = save_dir / "qaoa_depth_comparison.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths["qaoa_depth_comparison.png"] = out

    # 2. Ideal vs Noisy QAOA
    n_df = exp_df[exp_df["experiment"] == "Exp5_Ideal_vs_Noisy"]
    if not n_df.empty:
        agg = n_df.groupby("noise_label", as_index=False, sort=False).agg(
            mean_ar=("approximation_ratio", "mean"),
            mean_feas=("feasible_probability", "mean"),
        )
        fig, ax1 = plt.subplots(figsize=(7.2, 4.2), dpi=180)
        x = np.arange(len(agg))
        w = 0.35
        ax1.bar(x - w / 2, agg["mean_ar"], w, color="#2563eb", label="Approximation Ratio")
        ax1.set_ylabel("Approximation Ratio", color="#2563eb", fontsize=9.5)
        ax1.set_ylim(0, 1.2)
        ax2 = ax1.twinx()
        ax2.bar(x + w / 2, agg["mean_feas"] * 100.0, w, color="#f59e0b", label="Feasible Prob (%)")
        ax2.set_ylabel("Feasible Sample Probability (%)", color="#b45309", fontsize=9.5)
        ax1.set_xticks(x)
        ax1.set_xticklabels(agg["noise_label"])
        ax1.set_title("Ideal vs. Noisy QAOA Performance", fontsize=11, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        out = save_dir / "ideal_vs_noisy_qaoa.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths["ideal_vs_noisy_qaoa.png"] = out

    # 3. Feasible probability across network sizes (Exp 1-3)
    net_df = exp_df[exp_df["experiment"].isin(["Exp1_5Node", "Exp2_6Node", "Exp3_8Node"])]
    if not net_df.empty:
        agg = net_df.groupby(["network_name", "method"], as_index=False, sort=False).agg(
            mean_feas=("feasible_probability", "mean")
        )
        fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=180)
        nets = list(dict.fromkeys(agg["network_name"]))
        x = np.arange(len(nets))
        w = 0.35
        ideal_vals = [float(agg[(agg["network_name"] == n) & (agg["method"] == "Ideal QAOA")]["mean_feas"].mean() * 100.0) for n in nets]
        noisy_vals = [float(agg[(agg["network_name"] == n) & (agg["method"] == "Noisy QAOA")]["mean_feas"].mean() * 100.0) for n in nets]
        ax.bar(x - w / 2, ideal_vals, w, color="#2563eb", label="Ideal QAOA")
        ax.bar(x + w / 2, noisy_vals, w, color="#f59e0b", label="Noisy QAOA")
        ax.set_xticks(x)
        ax.set_xticklabels(nets, fontsize=8.5)
        ax.set_ylabel("Feasible Sample Probability (%)")
        ax.set_title("Feasible-Solution Sampling Probability Across Network Sizes", fontsize=11, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        out = save_dir / "feasible_probability.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths["feasible_probability.png"] = out

    # 4. Measurement bitstring distribution
    if top_bitstrings:
        df_b = pd.DataFrame(top_bitstrings[:12])
        fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=180)
        cols = ["#10b981" if f else "#94a3b8" for f in df_b["feasible"]]
        ax.bar(range(len(df_b)), df_b["probability"], color=cols, edgecolor="#1e293b", linewidth=0.6)
        ax.set_xticks(range(len(df_b)))
        ax.set_xticklabels(df_b["bitstring"], rotation=35, ha="right", fontsize=7.5)
        ax.set_ylabel("Measurement Probability")
        ax.set_title("QAOA Measurement Probability Distribution (Green = Feasible)", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        plt.tight_layout()
        out = save_dir / "qaoa_bitstring_distribution.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        paths["qaoa_bitstring_distribution.png"] = out

    return paths
