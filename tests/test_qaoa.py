"""Tests for QAOA solver (p=1,2,3), constrained XY-mixer preservation, noisy simulation, and CSV/PDF export."""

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


def test_qaoa_depths_and_constrained_xy_mixer_preservation():
    spec = load_sample_network(6)
    ev = EVConfig(charging_stations=spec.default_charging_stations)
    milp_res = solve_classical_milp(spec.graph, spec.default_source, spec.default_destination, ev, mode="discrete")
    qm = build_ev_qubo(spec.graph, spec.default_source, spec.default_destination, ev)

    for p in [1, 2, 3]:
        q_res = run_qaoa(
            qm,
            p_reps=p,
            shots=1024,
            maxiter=60,
            seed=42,
            mixer_type="xy_constrained",
            reference_optimal_distance=milp_res.total_distance_km,
        )
        assert q_res.num_qubits == qm.num_qubits
        assert q_res.p_reps == p
        assert len(q_res.gammas) == p and len(q_res.betas) == p
        assert q_res.num_evaluations > 0
        # Constrained XY-mixer strictly preserves one-action-per-step in ideal simulation
        assert abs(q_res.constraint_preserved_fraction - 1.0) < 1e-6
        assert sum(q_res.counts.values()) == 1024


def test_qaoa_ideal_finds_feasible_and_noisy_executes():
    spec = load_sample_network(5)
    ev = EVConfig(charging_stations=spec.default_charging_stations)
    milp_res = solve_classical_milp(spec.graph, spec.default_source, spec.default_destination, ev, mode="discrete")
    qm = build_ev_qubo(spec.graph, spec.default_source, spec.default_destination, ev)

    q_ideal = run_qaoa(
        qm,
        p_reps=2,
        shots=4096,
        maxiter=120,
        seed=42,
        reference_optimal_distance=milp_res.total_distance_km,
    )
    assert q_ideal.feasible is True
    assert abs(q_ideal.best_feasible_distance_km - milp_res.total_distance_km) < 1e-6

    nc = NoiseConfig.from_preset("Moderate NISQ")
    q_noisy = run_qaoa(
        qm,
        p_reps=2,
        shots=256,
        seed=42,
        noise_config=nc,
        ideal_optimal_params=q_ideal.optimal_params,
        reference_optimal_distance=milp_res.total_distance_km,
    )
    assert q_noisy.mode == "Noisy"
    assert sum(q_noisy.counts.values()) == 256
    # Under noise, step-block subspace leakage occurs (< 100%)
    assert q_noisy.constraint_preserved_fraction < 1.0
    # If noisy returns infeasible, feasible_sample_count == 0 and feasible == False
    if not q_noisy.feasible:
        assert q_noisy.feasible_sample_count == 0
        assert q_noisy.best_feasible_route == []


def test_csv_and_pdf_export(tmp_path):
    spec = load_sample_network(6)
    ev = EVConfig(charging_stations=spec.default_charging_stations)
    dijk = solve_dijkstra(spec.graph, spec.default_source, spec.default_destination, ev)
    milp_res = solve_classical_milp(spec.graph, spec.default_source, spec.default_destination, ev, mode="discrete")
    qm = build_ev_qubo(spec.graph, spec.default_source, spec.default_destination, ev)
    q_ideal = run_qaoa(
        qm,
        p_reps=2,
        shots=2048,
        maxiter=80,
        seed=1,
        reference_optimal_distance=milp_res.total_distance_km,
    )
    matrix_df, tidy_df = build_comparison_table(dijk, milp_res, q_ideal, None)
    assert not matrix_df.empty
    assert not tidy_df.empty

    csv_out = tmp_path / "summary.csv"
    matrix_df.to_csv(csv_out, index=False)
    assert csv_out.exists()
    loaded = pd.read_csv(csv_out)
    assert "Metric" in loaded.columns

    cfg = ExperimentConfig()
    pdf_out = tmp_path / "report.pdf"
    pdf_bytes = generate_pdf_report(cfg, matrix_df, output_path=pdf_out)
    assert pdf_out.exists()
    assert pdf_bytes.startswith(b"%PDF")
