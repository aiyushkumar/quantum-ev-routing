"""
Comparison table builders and consolidated PDF research report generation via ReportLab.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from algorithms.classical_milp import MILPResult
from algorithms.dijkstra import DijkstraResult
from algorithms.qaoa_solver import QAOAResult
from experiments.experiment_config import ExperimentConfig


def build_comparison_table(
    dijkstra_res: DijkstraResult | None,
    milp_res: MILPResult | None,
    qaoa_ideal_res: QAOAResult | None,
    qaoa_noisy_res: QAOAResult | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build both:
    1. Matrix table matching Section 10: Metric | Dijkstra | Classical MILP | Ideal QAOA | Noisy QAOA
    2. Tidy table (one row per method) for plotting and CSV export.
    """
    rows_tidy: list[dict[str, Any]] = []

    if dijkstra_res is not None:
        rows_tidy.append(
            {
                "Method": "Dijkstra",
                "Route": " -> ".join(map(str, dijkstra_res.route)),
                "Charging Stops": "None",
                "Distance (km)": round(dijkstra_res.total_distance_km, 3),
                "Energy Consumed (kWh)": round(dijkstra_res.total_energy_kwh, 3),
                "Battery Feasibility": "Feasible" if dijkstra_res.feasible else "Infeasible",
                "Execution Time (s)": round(dijkstra_res.execution_time_s, 6),
                "Objective Value": round(dijkstra_res.objective_value, 3),
                "Solution Quality (AR)": None,
                "Feasible Sample Prob": None,
            }
        )

    if milp_res is not None:
        rows_tidy.append(
            {
                "Method": "Classical MILP",
                "Route": " -> ".join(map(str, milp_res.route)) if milp_res.feasible else "Infeasible",
                "Charging Stops": ", ".join(map(str, milp_res.charging_nodes)) or "None",
                "Distance (km)": round(milp_res.total_distance_km, 3) if milp_res.feasible else None,
                "Energy Consumed (kWh)": round(milp_res.total_energy_kwh, 3) if milp_res.feasible else None,
                "Battery Feasibility": "Feasible" if milp_res.feasible else "Infeasible",
                "Execution Time (s)": round(milp_res.execution_time_s, 6),
                "Objective Value": round(milp_res.objective_value, 3) if milp_res.feasible else None,
                "Solution Quality (AR)": 1.0 if milp_res.feasible else 0.0,
                "Feasible Sample Prob": 1.0 if milp_res.feasible else 0.0,
            }
        )

    for label, qres in [("Ideal QAOA", qaoa_ideal_res), ("Noisy QAOA", qaoa_noisy_res)]:
        if qres is None:
            continue
        rows_tidy.append(
            {
                "Method": label,
                "Route": " -> ".join(map(str, qres.best_feasible_route)) if qres.feasible else "No feasible sample",
                "Charging Stops": ", ".join(map(str, qres.best_feasible_charging)) or "None",
                "Distance (km)": round(qres.best_feasible_distance_km, 3) if qres.best_feasible_distance_km is not None else None,
                "Energy Consumed (kWh)": round(qres.best_feasible_energy_kwh, 3) if qres.best_feasible_energy_kwh is not None else None,
                "Battery Feasibility": "Feasible" if qres.feasible else "Infeasible",
                "Execution Time (s)": round(qres.execution_time_s, 6),
                "Objective Value": round(qres.objective_value, 3),
                "Solution Quality (AR)": round(qres.approximation_ratio, 4),
                "Feasible Sample Prob": round(qres.feasible_probability, 4),
            }
        )

    tidy_df = pd.DataFrame(rows_tidy)

    # Build wide comparison matrix
    def _val(method: str, col: str, default: str = "N/A") -> str:
        if tidy_df.empty or "Method" not in tidy_df.columns:
            return default
        sub = tidy_df[tidy_df["Method"] == method]
        if sub.empty:
            return default
        v = sub.iloc[0][col]
        if pd.isna(v) or v is None:
            return default
        if method == "Classical MILP" and col == "Solution Quality (AR)":
            return "Baseline (1.0000)"
        return str(v)

    metrics = [
        ("Selected Route", "Route"),
        ("Charging Stops", "Charging Stops"),
        ("Distance (km)", "Distance (km)"),
        ("Energy consumption (kWh)", "Energy Consumed (kWh)"),
        ("Battery feasibility", "Battery Feasibility"),
        ("Execution time (s)", "Execution Time (s)"),
        ("Objective value", "Objective Value"),
        ("Solution quality (Approx. Ratio)", "Solution Quality (AR)"),
        ("Feasible sample probability", "Feasible Sample Prob"),
    ]
    matrix_rows = []
    for m_label, col in metrics:
        matrix_rows.append(
            {
                "Metric": m_label,
                "Dijkstra": "N/A" if col == "Solution Quality (AR)" else _val("Dijkstra", col),
                "Classical MILP": _val("Classical MILP", col),
                "Ideal QAOA": _val("Ideal QAOA", col),
                "Noisy QAOA": _val("Noisy QAOA", col),
            }
        )
    matrix_df = pd.DataFrame(matrix_rows)
    return matrix_df, tidy_df


def generate_pdf_report(
    config: ExperimentConfig,
    summary_matrix_df: pd.DataFrame,
    exp_df: pd.DataFrame | None = None,
    figure_paths: list[str | Path] | None = None,
    run_metadata: dict[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> bytes:
    """
    Generate a consolidated conference-style PDF research report distinguishing
    measured simulation results from theoretical discussion and limitations.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=16,
        leading=20,
        spaceAfter=10,
        textColor=colors.HexColor("#0f172a"),
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        spaceBefore=10,
        spaceAfter=6,
        textColor=colors.HexColor("#1e3a8a"),
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=9.2,
        leading=13,
        spaceAfter=6,
    )

    story: list[Any] = []
    story.append(
        Paragraph(
            "Performance Analysis of QAOA-Based Shortest Path Optimization for Electric Vehicles Using Quantum Simulation",
            title_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Quantum EV Route Optimizer</b> — Automated Experimental Report (Classical Simulation via Qiskit Aer)",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    # 1. Experimental Metadata & Environment
    story.append(Paragraph("1. Experimental Configuration & Environment Metadata", h2_style))
    meta = run_metadata or {}
    meta_rows = [
        ["Parameter", "Measured / Configured Value"],
        ["Experiment Date", config.experiment_date],
        ["Random Seed(s)", str(meta.get("seeds", config.seeds))],
        ["Graph Size (Nodes / Edges)", str(meta.get("graph_size", "5, 6, 8 nodes"))],
        ["Number of Qubits", str(meta.get("num_qubits", "13 - 18 qubits"))],
        ["QAOA Depth (p)", str(meta.get("p_reps", config.qaoa_depths))],
        ["Mixer / Objective", f"{config.mixer_type}, CVaR alpha = {config.cvar_alpha}"],
        ["Classical Optimizer", f"{config.optimizer_method} (maxiter={config.maxiter})"],
        ["Shot Count", f"Ideal={config.ideal_shots}, Noisy={config.noisy_shots}"],
        ["Noise Configuration", str(meta.get("noise_summary", "1Q/2Q depolarizing + readout error"))],
    ]
    t_meta = Table(meta_rows, colWidths=[2.3 * inch, 4.7 * inch])
    t_meta.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(t_meta)
    story.append(Spacer(1, 8))

    # Package versions table
    pkg_rows = [["Software Package", "Installed Version"]] + [
        [k, str(v)] for k, v in config.package_versions.items()
    ]
    t_pkg = Table(pkg_rows, colWidths=[2.3 * inch, 4.7 * inch])
    t_pkg.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    story.append(t_pkg)
    story.append(Spacer(1, 10))

    # 2. Measured Results
    story.append(Paragraph("2. Measured Experimental Results", h2_style))
    story.append(
        Paragraph(
            "All values below were directly measured from NetworkX Dijkstra, SciPy HiGHS MILP, "
            "and classical Qiskit Aer quantum circuit simulations (no fabricated hardware metrics).",
            body_style,
        )
    )

    if not summary_matrix_df.empty:
        data_mat = [summary_matrix_df.columns.tolist()] + summary_matrix_df.astype(str).values.tolist()
        col_w = [1.8 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch]
        t_res = Table(data_mat, colWidths=col_w)
        t_res.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        story.append(t_res)
        story.append(Spacer(1, 10))

    if exp_df is not None and not exp_df.empty:
        story.append(Paragraph("2.1 Multi-Experiment Aggregated Measurements", h2_style))
        agg = (
            exp_df.groupby(["experiment", "network_name", "method"], as_index=False, sort=False)
            .agg(
                qubits=("num_qubits", "first"),
                p=("p_reps", "first"),
                mean_dist=("distance_km", "mean"),
                feas_rate=("feasible", "mean"),
                mean_feas_prob=("feasible_probability", "mean"),
                mean_ar=("approximation_ratio", "mean"),
                mean_time_s=("execution_time_s", "mean"),
            )
        )
        headers = ["Experiment", "Network", "Method", "Qubits", "p", "Mean Dist", "Feas Prob", "Mean AR", "Time (s)"]
        agg_rows = [headers]
        for _, r in agg.head(24).iterrows():
            agg_rows.append(
                [
                    str(r["experiment"]),
                    str(r["network_name"])[:18],
                    str(r["method"]),
                    str(int(r["qubits"])) if pd.notna(r["qubits"]) else "-",
                    str(int(r["p"])) if pd.notna(r["p"]) else "-",
                    f"{r['mean_dist']:.2f}" if pd.notna(r["mean_dist"]) else "N/A",
                    f"{r['mean_feas_prob']:.4f}" if pd.notna(r["mean_feas_prob"]) else "N/A",
                    f"{r['mean_ar']:.3f}" if pd.notna(r["mean_ar"]) else "N/A",
                    f"{r['mean_time_s']:.3f}" if pd.notna(r["mean_time_s"]) else "N/A",
                ]
            )
        t_agg = Table(
            agg_rows,
            colWidths=[1.05 * inch, 1.15 * inch, 0.9 * inch, 0.5 * inch, 0.35 * inch, 0.7 * inch, 0.75 * inch, 0.7 * inch, 0.7 * inch],
        )
        t_agg.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.0),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ]
            )
        )
        story.append(t_agg)
        story.append(Spacer(1, 10))

    # 3. Figures
    if figure_paths:
        story.append(Paragraph("2.2 Measured Visualization Figures", h2_style))
        for fp in figure_paths:
            p = Path(fp)
            if p.exists():
                img = Image(str(p), width=6.4 * inch, height=3.6 * inch, kind="proportional")
                story.append(img)
                story.append(Spacer(1, 6))

    # 4. Theoretical Discussion & Limitations (explicitly separated!)
    story.append(Paragraph("3. Theoretical Discussion & Study Limitations", h2_style))
    discussion_points = [
        "<b>Classical vs. Quantum Exactness:</b> The discrete step-indexed MILP and the QUBO Hamiltonian share identical binary variables, battery transition equations, and distance objective. Differences observed between MILP and QAOA arise solely from finite QAOA circuit depth (p), heuristic variational optimization (COBYLA), finite shot noise, and simulated NISQ gate/readout errors.",
        "<b>Constrained Subspace Preservation:</b> In ideal simulation, the W-state + XY ring mixer strictly preserves the one-action-per-step Hamming-weight-1 subspace. Under depolarizing gate noise and readout bit-flips, probability leaks outside the valid subspace, lowering feasible-route sampling probability.",
        "<b>Qubit Scaling & Simulation Limits:</b> Representing explicit road-edge steps, discrete battery levels, and charging variables scales as O(|E|*T + T*m). Graphs beyond ~20 qubits exceed practical full-statevector and noisy Monte Carlo Aer simulation on classical hardware.",
        "<b>No Demonstrated Quantum Advantage:</b> Classical Dijkstra and HiGHS MILP solve 5–8 node instances in milliseconds, whereas classical simulation of quantum circuits takes seconds. This study evaluates algorithmic behavior, constraint handling, and noise sensitivity rather than claiming quantum runtime speedup.",
        "<b>Noise Model Assumptions:</b> The Aer NoiseModel assumes Markovian uniform depolarizing 1Q/2Q gate errors and symmetric readout bit-flips, omitting hardware connectivity SWAP overhead, crosstalk, and non-Markovian drift.",
    ]
    for pt in discussion_points:
        story.append(Paragraph(f"• {pt}", body_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)

    return pdf_bytes
