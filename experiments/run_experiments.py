"""
Reproducible experimental benchmark suite (Experiments 1 through 6).
Runs actual NetworkX Dijkstra, SciPy MILP, and Qiskit Aer QAOA simulations
across multiple random seeds and writes CSV, JSON, PNG, and PDF outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pandas as pd

from algorithms.classical_milp import solve_classical_milp
from algorithms.dijkstra import solve_dijkstra
from algorithms.noise_simulator import NoiseConfig
from algorithms.qaoa_solver import run_qaoa
from algorithms.qubo_model import build_ev_qubo
from experiments.evaluation import build_comparison_table, generate_pdf_report
from experiments.experiment_config import ExperimentConfig
from models.ev_battery import EVConfig
from models.road_network import load_sample_network
from visualization.comparison_charts import (
    save_distance_energy_time_png,
    save_qaoa_experiment_pngs,
    save_soc_trajectory_png,
)
from visualization.network_visualization import plot_road_network_matplotlib


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _record_row(
    experiment: str,
    network_name: str,
    num_nodes: int,
    num_edges: int,
    method: str,
    seed: int | None,
    num_qubits: int | None,
    p_reps: int | None,
    noise_label: str,
    shots: int | None,
    battery_capacity_kwh: float,
    route: list[int],
    charging_nodes: list[int],
    distance_km: float | None,
    energy_kwh: float | None,
    feasible: bool,
    feasible_probability: float | None,
    optimal_probability: float | None,
    approximation_ratio: float | None,
    feasible_sample_count: int | None,
    execution_time_s: float,
    objective_value: float | None,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "network_name": network_name,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "method": method,
        "seed": seed,
        "num_qubits": num_qubits,
        "p_reps": p_reps,
        "noise_label": noise_label,
        "shots": shots,
        "battery_capacity_kwh": battery_capacity_kwh,
        "route": " -> ".join(map(str, route)) if route else "",
        "charging_nodes": ",".join(map(str, charging_nodes)),
        "distance_km": distance_km,
        "energy_kwh": energy_kwh,
        "feasible": feasible,
        "feasible_probability": feasible_probability,
        "optimal_probability": optimal_probability,
        "approximation_ratio": approximation_ratio,
        "feasible_sample_count": feasible_sample_count,
        "execution_time_s": execution_time_s,
        "objective_value": objective_value,
    }


def run_all_experiments(
    config: ExperimentConfig | None = None,
    output_dir: str | Path = RESULTS_DIR,
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Run all 6 experiments and export CSV, JSON, PNG, and consolidated PDF."""
    cfg = config or ExperimentConfig()
    out_dir = Path(output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    total_steps = 6
    last_top_bitstrings = None
    last_5node_objs = None

    def notify(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(msg, min(1.0, max(0.0, frac)))

    # ---------------- Experiments 1, 2, 3: 5-node, 6-node, 8-node ----------------
    net_experiments = [
        ("Exp1_5Node", 5, 0.0 / total_steps),
        ("Exp2_6Node", 6, 1.0 / total_steps),
        ("Exp3_8Node", 8, 2.0 / total_steps),
    ]
    for exp_name, n_nodes, base_frac in net_experiments:
        notify(f"Running {exp_name} ({n_nodes}-node network)...", base_frac + 0.02)
        spec = load_sample_network(n_nodes)
        ev = EVConfig(charging_stations=spec.default_charging_stations)
        G = spec.graph
        s, d = spec.default_source, spec.default_destination

        dijk = solve_dijkstra(G, s, d, ev)
        milp_res = solve_classical_milp(G, s, d, ev, mode="discrete", verify_exhaustive=True)
        qm = build_ev_qubo(G, s, d, ev, penalty_multiplier=cfg.penalty_multiplier)

        rows.append(
            _record_row(
                exp_name, spec.name, G.number_of_nodes(), G.number_of_edges(),
                "Dijkstra", None, None, None, "Classical", None, ev.battery_capacity_kwh,
                dijk.route, [], dijk.total_distance_km, dijk.total_energy_kwh,
                dijk.feasible, 1.0 if dijk.feasible else 0.0, None, None, None,
                dijk.execution_time_s, dijk.objective_value,
            )
        )
        rows.append(
            _record_row(
                exp_name, spec.name, G.number_of_nodes(), G.number_of_edges(),
                "Classical MILP", None, None, None, "Classical", None, ev.battery_capacity_kwh,
                milp_res.route, milp_res.charging_nodes, milp_res.total_distance_km,
                milp_res.total_energy_kwh, milp_res.feasible,
                1.0 if milp_res.feasible else 0.0, 1.0 if milp_res.feasible else 0.0, 1.0, None,
                milp_res.execution_time_s, milp_res.objective_value,
            )
        )

        noisy_shots = cfg.noisy_shots_large if qm.num_qubits >= 17 else cfg.noisy_shots
        noise_cfg = NoiseConfig.from_preset("Moderate NISQ")
        for seed in cfg.seeds:
            qi = run_qaoa(
                qm,
                p_reps=cfg.default_p_reps,
                shots=cfg.ideal_shots,
                maxiter=cfg.maxiter,
                seed=seed,
                optimizer_method=cfg.optimizer_method,
                mixer_type=cfg.mixer_type,
                cvar_alpha=cfg.cvar_alpha,
                reference_optimal_distance=milp_res.total_distance_km,
            )
            rows.append(
                _record_row(
                    exp_name, spec.name, G.number_of_nodes(), G.number_of_edges(),
                    "Ideal QAOA", seed, qm.num_qubits, cfg.default_p_reps, "Ideal",
                    cfg.ideal_shots, ev.battery_capacity_kwh,
                    qi.best_feasible_route, qi.best_feasible_charging,
                    qi.best_feasible_distance_km, qi.best_feasible_energy_kwh,
                    qi.feasible, qi.feasible_probability, qi.optimal_probability,
                    qi.approximation_ratio, qi.feasible_sample_count,
                    qi.execution_time_s, qi.objective_value,
                )
            )
            qn = run_qaoa(
                qm,
                p_reps=cfg.default_p_reps,
                shots=noisy_shots,
                seed=seed,
                mixer_type=cfg.mixer_type,
                cvar_alpha=cfg.cvar_alpha,
                noise_config=noise_cfg,
                ideal_optimal_params=qi.optimal_params,
                reference_optimal_distance=milp_res.total_distance_km,
            )
            rows.append(
                _record_row(
                    exp_name, spec.name, G.number_of_nodes(), G.number_of_edges(),
                    "Noisy QAOA", seed, qm.num_qubits, cfg.default_p_reps, noise_cfg.preset,
                    noisy_shots, ev.battery_capacity_kwh,
                    qn.best_feasible_route, qn.best_feasible_charging,
                    qn.best_feasible_distance_km, qn.best_feasible_energy_kwh,
                    qn.feasible, qn.feasible_probability, qn.optimal_probability,
                    qn.approximation_ratio, qn.feasible_sample_count,
                    qn.execution_time_s, qn.objective_value,
                )
            )
            if n_nodes == 5 and seed == cfg.seeds[-1]:
                last_top_bitstrings = qi.top_bitstrings
                last_5node_objs = (spec, ev, dijk, milp_res, qi, qn)

    # ---------------- Experiment 4: QAOA Depth Comparison (p=1, 2, 3) ----------------
    notify("Running Exp4_Depth_Comparison (p=1, 2, 3)...", 3.0 / total_steps)
    spec5 = load_sample_network(5)
    ev5 = EVConfig(charging_stations=spec5.default_charging_stations)
    milp5 = solve_classical_milp(spec5.graph, spec5.default_source, spec5.default_destination, ev5, mode="discrete")
    qm5 = build_ev_qubo(spec5.graph, spec5.default_source, spec5.default_destination, ev5, penalty_multiplier=cfg.penalty_multiplier)
    for p_val in cfg.qaoa_depths:
        for seed in cfg.seeds:
            qi = run_qaoa(
                qm5,
                p_reps=p_val,
                shots=cfg.ideal_shots,
                maxiter=cfg.maxiter,
                seed=seed,
                optimizer_method=cfg.optimizer_method,
                mixer_type=cfg.mixer_type,
                cvar_alpha=cfg.cvar_alpha,
                reference_optimal_distance=milp5.total_distance_km,
            )
            rows.append(
                _record_row(
                    "Exp4_Depth_Comparison", spec5.name, 5, spec5.graph.number_of_edges(),
                    "Ideal QAOA", seed, qm5.num_qubits, p_val, "Ideal",
                    cfg.ideal_shots, ev5.battery_capacity_kwh,
                    qi.best_feasible_route, qi.best_feasible_charging,
                    qi.best_feasible_distance_km, qi.best_feasible_energy_kwh,
                    qi.feasible, qi.feasible_probability, qi.optimal_probability,
                    qi.approximation_ratio, qi.feasible_sample_count,
                    qi.execution_time_s, qi.objective_value,
                )
            )

    # ---------------- Experiment 5: Ideal vs Noisy QAOA ----------------
    notify("Running Exp5_Ideal_vs_Noisy...", 4.0 / total_steps)
    for seed in cfg.seeds:
        qi = run_qaoa(
            qm5,
            p_reps=cfg.default_p_reps,
            shots=cfg.ideal_shots,
            maxiter=cfg.maxiter,
            seed=seed,
            optimizer_method=cfg.optimizer_method,
            mixer_type=cfg.mixer_type,
            cvar_alpha=cfg.cvar_alpha,
            reference_optimal_distance=milp5.total_distance_km,
        )
        rows.append(
            _record_row(
                "Exp5_Ideal_vs_Noisy", spec5.name, 5, spec5.graph.number_of_edges(),
                "Ideal QAOA", seed, qm5.num_qubits, cfg.default_p_reps, "Ideal",
                cfg.ideal_shots, ev5.battery_capacity_kwh,
                qi.best_feasible_route, qi.best_feasible_charging,
                qi.best_feasible_distance_km, qi.best_feasible_energy_kwh,
                qi.feasible, qi.feasible_probability, qi.optimal_probability,
                qi.approximation_ratio, qi.feasible_sample_count,
                qi.execution_time_s, qi.objective_value,
            )
        )
        for preset in cfg.noise_presets:
            nc = NoiseConfig.from_preset(preset)
            qn = run_qaoa(
                qm5,
                p_reps=cfg.default_p_reps,
                shots=cfg.noisy_shots,
                seed=seed,
                mixer_type=cfg.mixer_type,
                cvar_alpha=cfg.cvar_alpha,
                noise_config=nc,
                ideal_optimal_params=qi.optimal_params,
                reference_optimal_distance=milp5.total_distance_km,
            )
            rows.append(
                _record_row(
                    "Exp5_Ideal_vs_Noisy", spec5.name, 5, spec5.graph.number_of_edges(),
                    "Noisy QAOA", seed, qm5.num_qubits, cfg.default_p_reps, preset,
                    cfg.noisy_shots, ev5.battery_capacity_kwh,
                    qn.best_feasible_route, qn.best_feasible_charging,
                    qn.best_feasible_distance_km, qn.best_feasible_energy_kwh,
                    qn.feasible, qn.feasible_probability, qn.optimal_probability,
                    qn.approximation_ratio, qn.feasible_sample_count,
                    qn.execution_time_s, qn.objective_value,
                )
            )

    # ---------------- Experiment 6: Battery Capacity Sensitivity ----------------
    notify("Running Exp6_Battery_Sensitivity...", 5.0 / total_steps)
    for cap in cfg.battery_capacities_kwh:
        ev_cap = EVConfig(
            battery_capacity_kwh=cap,
            initial_soc_pct=50.0,
            min_reserve_pct=25.0,
            charging_stations=spec5.default_charging_stations,
        )
        dijk_c = solve_dijkstra(spec5.graph, spec5.default_source, spec5.default_destination, ev_cap)
        milp_c = solve_classical_milp(spec5.graph, spec5.default_source, spec5.default_destination, ev_cap, mode="discrete")
        rows.append(
            _record_row(
                "Exp6_Battery_Sensitivity", spec5.name, 5, spec5.graph.number_of_edges(),
                "Dijkstra", None, None, None, "Classical", None, cap,
                dijk_c.route, [], dijk_c.total_distance_km, dijk_c.total_energy_kwh,
                dijk_c.feasible, 1.0 if dijk_c.feasible else 0.0, None, None, None,
                dijk_c.execution_time_s, dijk_c.objective_value,
            )
        )
        rows.append(
            _record_row(
                "Exp6_Battery_Sensitivity", spec5.name, 5, spec5.graph.number_of_edges(),
                "Classical MILP", None, None, None, "Classical", None, cap,
                milp_c.route, milp_c.charging_nodes,
                milp_c.total_distance_km if milp_c.feasible else None,
                milp_c.total_energy_kwh if milp_c.feasible else None,
                milp_c.feasible, 1.0 if milp_c.feasible else 0.0,
                1.0 if milp_c.feasible else 0.0, 1.0 if milp_c.feasible else 0.0, None,
                milp_c.execution_time_s, milp_c.objective_value if milp_c.feasible else None,
            )
        )
        qm_c = build_ev_qubo(spec5.graph, spec5.default_source, spec5.default_destination, ev_cap, penalty_multiplier=cfg.penalty_multiplier)
        qi_c = run_qaoa(
            qm_c,
            p_reps=cfg.default_p_reps,
            shots=cfg.ideal_shots,
            maxiter=cfg.maxiter,
            seed=cfg.seeds[0],
            optimizer_method=cfg.optimizer_method,
            mixer_type=cfg.mixer_type,
            cvar_alpha=cfg.cvar_alpha,
            reference_optimal_distance=milp_c.total_distance_km if milp_c.feasible else None,
        )
        rows.append(
            _record_row(
                "Exp6_Battery_Sensitivity", spec5.name, 5, spec5.graph.number_of_edges(),
                "Ideal QAOA", cfg.seeds[0], qm_c.num_qubits, cfg.default_p_reps, "Ideal",
                cfg.ideal_shots, cap,
                qi_c.best_feasible_route, qi_c.best_feasible_charging,
                qi_c.best_feasible_distance_km, qi_c.best_feasible_energy_kwh,
                qi_c.feasible, qi_c.feasible_probability, qi_c.optimal_probability,
                qi_c.approximation_ratio, qi_c.feasible_sample_count,
                qi_c.execution_time_s, qi_c.objective_value,
            )
        )

    exp_df = pd.DataFrame(rows)
    exp_csv_path = out_dir / "experiment_results.csv"
    exp_df.to_csv(exp_csv_path, index=False)

    # Summary comparison table on 5-node
    spec5, ev5, d5, m5, qi5, qn5 = last_5node_objs
    matrix_df, tidy_df = build_comparison_table(d5, m5, qi5, qn5)
    summary_csv_path = out_dir / "comparison_summary.csv"
    matrix_df.to_csv(summary_csv_path, index=False)

    cfg_path = cfg.save_json(out_dir / "experiment_config.json")

    # Export PNG figures
    saved_figs: list[Path] = []
    net_png = fig_dir / "road_network_routes.png"
    plot_road_network_matplotlib(
        spec5.graph,
        spec5.default_source,
        spec5.default_destination,
        ev5.charging_stations,
        routes={
            "Dijkstra (Shortest)": d5.route,
            "Classical MILP": m5.route,
            "Ideal QAOA": qi5.best_feasible_route,
            "Noisy QAOA": qn5.best_feasible_route,
        },
        title=f"{spec5.name}: Route Comparison",
        save_path=net_png,
    )
    saved_figs.append(net_png)

    det_paths = save_distance_energy_time_png(tidy_df, fig_dir)
    saved_figs.extend(det_paths.values())

    soc_png = save_soc_trajectory_png(
        {
            "Dijkstra": d5.soc_trace,
            "Classical MILP": m5.soc_trace,
            "Ideal QAOA": qi5.best_feasible_soc_trace,
            "Noisy QAOA": qn5.best_feasible_soc_trace,
        },
        min_reserve_pct=ev5.min_reserve_pct,
        save_path=fig_dir / "soc_trajectory.png",
    )
    saved_figs.append(soc_png)

    exp_pngs = save_qaoa_experiment_pngs(exp_df, fig_dir, top_bitstrings=last_top_bitstrings)
    saved_figs.extend(exp_pngs.values())

    pdf_path = out_dir / "research_report.pdf"
    generate_pdf_report(
        config=cfg,
        summary_matrix_df=matrix_df,
        exp_df=exp_df,
        figure_paths=saved_figs,
        run_metadata={
            "seeds": cfg.seeds,
            "graph_size": "5, 6, 8 nodes (sample benchmarks)",
            "num_qubits": "13 (6-node), 14 (5-node), 18 (8-node)",
            "p_reps": cfg.qaoa_depths,
            "noise_summary": "Low (0.05%/0.3%/0.5%), Moderate (0.1%/1.0%/2.0%), High (0.3%/3.0%/5.0%)",
        },
        output_path=pdf_path,
    )

    notify("All 6 experiments and exports completed!", 1.0)
    return {
        "experiment_df": exp_df,
        "summary_matrix_df": matrix_df,
        "tidy_df": tidy_df,
        "exp_csv_path": exp_csv_path,
        "summary_csv_path": summary_csv_path,
        "config_path": cfg_path,
        "pdf_path": pdf_path,
        "figure_paths": saved_figs,
    }


if __name__ == "__main__":
    def _cli_progress(msg: str, frac: float) -> None:
        print(f"[{frac*100:5.1f}%] {msg}")

    out = run_all_experiments(progress_cb=_cli_progress)
    print("Saved CSV:", out["exp_csv_path"])
    print("Saved PDF:", out["pdf_path"])
