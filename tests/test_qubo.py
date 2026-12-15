"""Tests for QUBO energy, QUBO-to-Ising equivalence, bitstring decoding, and MILP match."""

import numpy as np
from qiskit.quantum_info import Statevector

from algorithms.classical_milp import solve_classical_milp, solve_exhaustive_exact
from algorithms.qubo_model import build_ev_qubo
from models.ev_battery import EVConfig
from models.road_network import load_sample_network


def test_qubo_to_ising_exact_energy_equivalence():
    spec = load_sample_network(5)
    ev = EVConfig(charging_stations=spec.default_charging_stations)
    qm = build_ev_qubo(spec.graph, spec.default_source, spec.default_destination, ev)

    # Verify QUBO energy == <z|H_C|z> + ising_offset on sampled bitstrings + ground state
    gs = qm.exact_qubo_ground_state()
    assert gs is not None
    rng = np.random.default_rng(7)
    test_bitstrings = [gs.bitstring]
    for _ in range(12):
        bits = "".join(str(b) for b in rng.integers(0, 2, size=qm.num_qubits))
        test_bitstrings.append(bits)

    for bs in test_bitstrings:
        x = qm.bitstring_to_vector(bs)
        e_qubo = float(qm.qubo.objective.evaluate(x))
        sv = Statevector.from_label(bs)
        e_ising = float(np.real(sv.expectation_value(qm.ising_op))) + qm.ising_offset
        assert abs(e_qubo - e_ising) < 1e-6


def test_qubo_ground_state_matches_milp_and_exhaustive_across_networks():
    for n in [5, 6, 8]:
        spec = load_sample_network(n)
        ev = EVConfig(charging_stations=spec.default_charging_stations)
        ex = solve_exhaustive_exact(
            spec.graph, spec.default_source, spec.default_destination, ev, discretized=True
        )
        milp_res = solve_classical_milp(
            spec.graph, spec.default_source, spec.default_destination, ev, mode="discrete", verify_exhaustive=True
        )
        qm = build_ev_qubo(spec.graph, spec.default_source, spec.default_destination, ev)
        gs = qm.exact_qubo_ground_state()

        assert ex["feasible"] is True
        assert milp_res.feasible is True
        assert milp_res.exhaustive_match is True
        assert gs is not None and gs.feasible is True
        assert gs.route == milp_res.route
        assert gs.charging_nodes == milp_res.charging_nodes
        assert abs(gs.total_distance_km - milp_res.total_distance_km) < 1e-6
        assert abs(gs.qubo_energy - milp_res.total_distance_km) < 1e-6


def test_infeasible_bitstring_reported_explicitly():
    spec = load_sample_network(5)
    ev = EVConfig(charging_stations=spec.default_charging_stations)
    qm = build_ev_qubo(spec.graph, spec.default_source, spec.default_destination, ev)
    all_zero = "0" * qm.num_qubits
    ev_res = qm.evaluate_bitstring(all_zero)
    assert ev_res.feasible is False
    assert ev_res.route == []
    assert len(ev_res.constraint_violations) > 0
    assert ev_res.qubo_energy >= qm.penalty_weight
