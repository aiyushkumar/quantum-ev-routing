"""
QAOA solver implemented with Qiskit (QAOAAnsatz / Constrained XY-Mixer)
and Qiskit Aer for ideal and noisy quantum circuit simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import PauliEvolutionGate, QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from algorithms.noise_simulator import NoiseConfig, build_noise_model
from algorithms.qubo_model import BitstringEvaluation, EVQuboModel


@dataclass
class QAOAResult:
    mode: str  # "Ideal" or "Noisy"
    mixer_type: str  # "xy_constrained" or "standard"
    p_reps: int
    num_qubits: int
    circuit_depth: int
    transpiled_depth: int
    gate_counts: dict[str, int]
    gammas: list[float]
    betas: list[float]
    optimal_params: list[float]
    operator_scale: float
    cvar_alpha: float
    num_evaluations: int
    cost_history: list[float]
    shots: int
    seed: int
    counts: dict[str, int]
    top_bitstrings: list[dict[str, Any]]
    best_measured_bitstring: str
    best_measured_energy: float
    best_measured_feasible: bool
    best_feasible_bitstring: str | None
    best_feasible_route: list[int]
    best_feasible_charging: list[int]
    best_feasible_distance_km: float | None
    best_feasible_energy_kwh: float | None
    best_feasible_charged_kwh: float | None
    best_feasible_qubo_energy: float | None
    best_feasible_soc_trace: list[dict[str, Any]]
    feasible: bool
    feasible_sample_count: int
    feasible_probability: float
    optimal_sample_count: int
    optimal_probability: float
    approximation_ratio: float
    mean_feasible_distance_km: float | None
    execution_time_s: float
    objective_value: float
    constraint_preserved_fraction: float = 1.0
    noise_config: NoiseConfig | None = None
    circuit: QuantumCircuit | None = field(default=None, repr=False)


def _extract_param_index(name: str) -> int:
    if "[" in name and "]" in name:
        return int(name.split("[")[-1].split("]")[0])
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else 0


def _prep_w_state(qc: QuantumCircuit, qubits: list[int]) -> None:
    """Prepare equal-superposition W-state |W_k> (Hamming weight = 1) on `qubits`."""
    k = len(qubits)
    if k == 0:
        return
    if k == 1:
        qc.x(qubits[0])
        return
    qc.x(qubits[0])
    for i in range(k - 1):
        theta = 2.0 * np.arccos(np.sqrt(1.0 / (k - i)))
        qc.cry(theta, qubits[i], qubits[i + 1])
        qc.cx(qubits[i + 1], qubits[i])


def build_qaoa_circuit(
    qubo_model: EVQuboModel,
    p_reps: int,
    mixer_type: str = "xy_constrained",
) -> tuple[QuantumCircuit, float, list[list[int]]]:
    """
    Build parameterized QAOA circuit (Standard X-Mixer or Constrained XY-Mixer).

    In 'xy_constrained' mode:
    - Each step-action block S_t = {x_{a,t}} U {w_t} is initialized in |W_{|S_t|}>
      and evolved under the XY ring mixer sum (X_i X_j + Y_i Y_j), preserving the
      one-action-per-step constraint (Hamming weight = 1) exactly.
    - Remaining battery and charging qubits use Hadamard |+> and standard X mixer.
    """
    nq = qubo_model.num_qubits
    coeffs = np.abs(qubo_model.ising_op.coeffs.real)
    scale = float(np.mean(coeffs)) if len(coeffs) > 0 and np.mean(coeffs) > 1e-9 else 1.0
    op_scaled = qubo_model.ising_op / scale

    step_blocks: list[list[int]] = []
    for t in range(qubo_model.t_max):
        blk = [qubo_model.var_index[f"x_{u}_{v}_t{t}"] for (u, v) in qubo_model.A_t[t]]
        if qubo_model.has_w[t]:
            blk.append(qubo_model.var_index[f"w_t{t}"])
        step_blocks.append(blk)

    if mixer_type == "standard":
        ansatz = QAOAAnsatz(cost_operator=op_scaled, reps=p_reps)
        return ansatz, scale, step_blocks

    if mixer_type != "xy_constrained":
        raise ValueError(f"Unknown mixer_type '{mixer_type}'. Use 'xy_constrained' or 'standard'.")

    other_qubits = sorted(set(range(nq)) - set(q for blk in step_blocks for q in blk))
    mixer_terms: list[tuple[str, float]] = []
    for blk in step_blocks:
        k = len(blk)
        if k <= 1:
            continue
        pairs = [(blk[0], blk[1])] if k == 2 else [(blk[i], blk[(i + 1) % k]) for i in range(k)]
        for i, j in pairs:
            for pchar in ("X", "Y"):
                s = ["I"] * nq
                s[nq - 1 - i] = pchar
                s[nq - 1 - j] = pchar
                mixer_terms.append(("".join(s), 0.5))
    for q in other_qubits:
        s = ["I"] * nq
        s[nq - 1 - q] = "X"
        mixer_terms.append(("".join(s), 1.0))

    mixer_op = SparsePauliOp.from_list(mixer_terms)
    qc = QuantumCircuit(nq)
    for blk in step_blocks:
        _prep_w_state(qc, blk)
    for q in other_qubits:
        qc.h(q)

    betas = ParameterVector("beta", p_reps)
    gammas = ParameterVector("gamma", p_reps)
    for layer in range(p_reps):
        qc.append(PauliEvolutionGate(op_scaled, time=gammas[layer]), range(nq))
        qc.append(PauliEvolutionGate(mixer_op, time=betas[layer]), range(nq))

    return qc, scale, step_blocks


def _precompute_qubo_energies(qubo_model: EVQuboModel) -> np.ndarray | None:
    """Precompute exact QUBO objective vector E[0..2^n-1] for fast statevector CVaR."""
    nq = qubo_model.num_qubits
    if nq > 19:
        return None
    Q_mat = qubo_model.qubo.objective.quadratic.to_array()
    L_vec = qubo_model.qubo.objective.linear.to_array()
    c_val = float(qubo_model.qubo.objective.constant)

    total = 1 << nq
    energies = np.empty(total, dtype=np.float64)
    chunk = 1 << min(nq, 14)
    bit_shifts = np.arange(nq, dtype=np.int64)
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        ints = np.arange(start, end, dtype=np.int64)[:, None]
        bits = ((ints >> bit_shifts) & 1).astype(np.float64)
        energies[start:end] = np.sum((bits @ Q_mat) * bits, axis=1) + bits @ L_vec + c_val
    return energies


def _cvar_from_probs(energies: np.ndarray, probs: np.ndarray, alpha: float) -> float:
    if alpha >= 0.999:
        return float(np.dot(energies, probs))
    order = np.argsort(energies)
    sorted_p = probs[order]
    sorted_e = energies[order]
    cum_p = np.cumsum(sorted_p)
    cutoff_idx = int(np.searchsorted(cum_p, alpha, side="right"))
    if cutoff_idx == 0:
        return float(sorted_e[0])
    # Exact fractional CVaR integral up to alpha
    prev_p = cum_p[cutoff_idx - 1]
    if cutoff_idx < len(sorted_e):
        rem = max(0.0, alpha - prev_p)
        ws = float(np.dot(sorted_e[:cutoff_idx], sorted_p[:cutoff_idx]) + sorted_e[cutoff_idx] * rem)
        return ws / max(1e-12, prev_p + rem)
    return float(np.dot(sorted_e, sorted_p) / max(1e-12, cum_p[-1]))


def _fast_counts_cvar(
    counts: dict[str, int],
    qubo_model: EVQuboModel,
    Q_mat: np.ndarray,
    L_vec: np.ndarray,
    c_val: float,
    alpha: float,
) -> float:
    nq = qubo_model.num_qubits
    total = sum(counts.values())
    if total == 0:
        return 1e9
    bss = list(counts.keys())
    X = np.array([[int(bs[nq - 1 - i]) for i in range(nq)] for bs in bss], dtype=float)
    energies = np.sum((X @ Q_mat) * X, axis=1) + X @ L_vec + c_val
    probs = np.array([counts[bs] / total for bs in bss], dtype=float)
    return _cvar_from_probs(energies, probs, alpha)


def run_qaoa(
    qubo_model: EVQuboModel,
    p_reps: int = 1,
    shots: int = 4096,
    maxiter: int = 120,
    seed: int = 42,
    optimizer_method: str = "COBYLA",
    mixer_type: str = "xy_constrained",
    cvar_alpha: float = 0.05,
    noise_config: NoiseConfig | None = None,
    optimize_under_noise: bool = False,
    ideal_optimal_params: list[float] | None = None,
    reference_optimal_distance: float | None = None,
) -> QAOAResult:
    """
    Execute QAOA on Qiskit Aer (ideal or noisy simulation).
    """
    t0 = time.perf_counter()
    nq = qubo_model.num_qubits
    is_noisy = noise_config is not None
    mode_label = "Noisy" if is_noisy else "Ideal"

    qc_base, scale, step_blocks = build_qaoa_circuit(
        qubo_model, p_reps=p_reps, mixer_type=mixer_type
    )
    qc_decomposed = qc_base.decompose().copy()
    qc_meas = qc_decomposed.copy()
    qc_meas.measure_all()

    if is_noisy:
        nm = build_noise_model(noise_config)
        sim_method = "density_matrix" if nq <= 10 else "statevector"
        sim_exec = AerSimulator(noise_model=nm, method=sim_method)
    else:
        sim_exec = AerSimulator(method="statevector")

    t_qc_meas = transpile(qc_meas, sim_exec, optimization_level=1, seed_transpiler=seed)

    Q_mat = qubo_model.qubo.objective.quadratic.to_array()
    L_vec = qubo_model.qubo.objective.linear.to_array()
    c_val = float(qubo_model.qubo.objective.constant)

    cost_history: list[float] = []
    eval_count = 0
    opt_params: list[float]

    if is_noisy and (not optimize_under_noise) and (ideal_optimal_params is not None):
        opt_params = list(ideal_optimal_params)
        eval_count = 1
        bound = t_qc_meas.assign_parameters(opt_params)
        counts = sim_exec.run(bound, shots=shots, seed_simulator=seed).result().get_counts()
        cost_history.append(
            _fast_counts_cvar(counts, qubo_model, Q_mat, L_vec, c_val, alpha=cvar_alpha)
        )
    else:
        energy_vec = _precompute_qubo_energies(qubo_model) if not is_noisy else None
        use_exact_sv = (not is_noisy) and (energy_vec is not None)

        if use_exact_sv:
            qc_sv = qc_decomposed.copy()
            qc_sv.save_statevector()
            t_qc_sv = transpile(qc_sv, sim_exec, optimization_level=1, seed_transpiler=seed)

        def eval_theta(theta: np.ndarray, step_seed: int) -> float:
            if use_exact_sv:
                bound = t_qc_sv.assign_parameters(theta)
                res = sim_exec.run(bound).result()
                sv = np.asarray(res.get_statevector(bound))
                probs = np.real(sv.conj() * sv)
                return _cvar_from_probs(energy_vec, probs, alpha=cvar_alpha)
            opt_shots = min(shots, 512) if is_noisy else shots
            bound = t_qc_meas.assign_parameters(theta)
            c = sim_exec.run(bound, shots=opt_shots, seed_simulator=step_seed).result().get_counts()
            return _fast_counts_cvar(c, qubo_model, Q_mat, L_vec, c_val, alpha=cvar_alpha)

        # Multi-start screening over seeded parameter trials
        rng = np.random.default_rng(seed)
        n_params = qc_base.num_parameters
        best_x0 = None
        best_v0 = float("inf")
        n_trials = 6 if (is_noisy and optimize_under_noise) else 20
        for trial in range(n_trials):
            x_try = rng.uniform(0.05, 1.8, size=n_params)
            val = eval_theta(x_try, seed + 1000 + trial)
            if val < best_v0:
                best_v0 = val
                best_x0 = x_try

        def objective_fn(theta: np.ndarray) -> float:
            nonlocal eval_count
            eval_count += 1
            val = eval_theta(theta, seed + eval_count)
            cost_history.append(float(val))
            return float(val)

        opt_res = minimize(
            objective_fn,
            best_x0,
            method=optimizer_method,
            options={"maxiter": maxiter, "rhobeg": 0.25},
        )
        opt_params = [float(v) for v in opt_res.x]

        bound_final = t_qc_meas.assign_parameters(opt_params)
        counts = sim_exec.run(bound_final, shots=shots, seed_simulator=seed).result().get_counts()

    elapsed = time.perf_counter() - t0

    gammas_out = [0.0] * p_reps
    betas_out = [0.0] * p_reps
    for param, val in zip(qc_base.parameters, opt_params):
        idx = _extract_param_index(param.name)
        if "β" in param.name or "beta" in param.name.lower():
            betas_out[idx] = float(val)
        else:
            gammas_out[idx] = float(val) / scale

    eval_cache: dict[str, BitstringEvaluation] = {}
    feasible_samples = 0
    optimal_samples = 0
    step_preserved_samples = 0
    best_measured_bs = ""
    best_measured_energy = float("inf")
    best_measured_feasible = False
    best_feasible_eval: BitstringEvaluation | None = None
    feasible_distances: list[tuple[float, int]] = []

    sorted_by_count = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    for bs, cnt in sorted_by_count:
        ev = qubo_model.evaluate_bitstring(bs)
        eval_cache[bs] = ev

        # Verify step-block one-hot preservation
        if all(sum(int(bs[nq - 1 - q]) for q in blk) == 1 for blk in step_blocks):
            step_preserved_samples += cnt

        if ev.qubo_energy < best_measured_energy:
            best_measured_energy = ev.qubo_energy
            best_measured_bs = bs
            best_measured_feasible = ev.feasible

        if ev.feasible:
            feasible_samples += cnt
            feasible_distances.append((ev.total_distance_km, cnt))
            if (
                best_feasible_eval is None
                or ev.total_distance_km < best_feasible_eval.total_distance_km - 1e-9
            ):
                best_feasible_eval = ev
            if (
                reference_optimal_distance is not None
                and abs(ev.total_distance_km - reference_optimal_distance) <= 1e-4
            ):
                optimal_samples += cnt

    if reference_optimal_distance is None and best_feasible_eval is not None:
        optimal_samples = sum(
            cnt
            for d_km, cnt in feasible_distances
            if abs(d_km - best_feasible_eval.total_distance_km) <= 1e-4
        )

    top_bitstrings: list[dict[str, Any]] = []
    for bs, cnt in sorted_by_count[:15]:
        ev = eval_cache[bs]
        top_bitstrings.append(
            {
                "bitstring": bs,
                "count": cnt,
                "probability": round(cnt / shots, 4),
                "qubo_energy": round(ev.qubo_energy, 3),
                "feasible": ev.feasible,
                "route": " -> ".join(map(str, ev.route)) if ev.route else "Invalid",
                "charging": ev.charging_nodes,
                "distance_km": ev.total_distance_km if ev.route else None,
            }
        )

    feasible_prob = feasible_samples / max(1, shots)
    optimal_prob = optimal_samples / max(1, shots)
    step_preserved_frac = step_preserved_samples / max(1, shots)

    if best_feasible_eval is not None and reference_optimal_distance is not None:
        approx_ratio = min(
            1.0,
            reference_optimal_distance / max(1e-9, best_feasible_eval.total_distance_km),
        )
    elif best_feasible_eval is not None:
        approx_ratio = 1.0
    else:
        approx_ratio = 0.0

    mean_feas_dist = (
        sum(d * c for d, c in feasible_distances) / feasible_samples
        if feasible_samples > 0
        else None
    )

    gate_counts = {str(k): int(v) for k, v in t_qc_meas.count_ops().items()}

    return QAOAResult(
        mode=mode_label,
        mixer_type=mixer_type,
        p_reps=p_reps,
        num_qubits=nq,
        circuit_depth=int(qc_meas.depth()),
        transpiled_depth=int(t_qc_meas.depth()),
        gate_counts=gate_counts,
        gammas=gammas_out,
        betas=betas_out,
        optimal_params=opt_params,
        operator_scale=scale,
        cvar_alpha=cvar_alpha,
        num_evaluations=eval_count,
        cost_history=cost_history,
        shots=shots,
        seed=seed,
        counts=counts,
        top_bitstrings=top_bitstrings,
        best_measured_bitstring=best_measured_bs,
        best_measured_energy=best_measured_energy,
        best_measured_feasible=best_measured_feasible,
        best_feasible_bitstring=best_feasible_eval.bitstring if best_feasible_eval else None,
        best_feasible_route=best_feasible_eval.route if best_feasible_eval else [],
        best_feasible_charging=best_feasible_eval.charging_nodes if best_feasible_eval else [],
        best_feasible_distance_km=best_feasible_eval.total_distance_km if best_feasible_eval else None,
        best_feasible_energy_kwh=best_feasible_eval.total_energy_kwh if best_feasible_eval else None,
        best_feasible_charged_kwh=best_feasible_eval.total_energy_charged_kwh if best_feasible_eval else None,
        best_feasible_qubo_energy=best_feasible_eval.qubo_energy if best_feasible_eval else None,
        best_feasible_soc_trace=best_feasible_eval.soc_trace if best_feasible_eval else [],
        feasible=best_feasible_eval is not None,
        feasible_sample_count=feasible_samples,
        feasible_probability=feasible_prob,
        optimal_sample_count=optimal_samples,
        optimal_probability=optimal_prob,
        approximation_ratio=approx_ratio,
        mean_feasible_distance_km=mean_feas_dist,
        execution_time_s=elapsed,
        objective_value=(
            best_feasible_eval.total_distance_km
            if best_feasible_eval is not None
            else best_measured_energy
        ),
        constraint_preserved_fraction=step_preserved_frac,
        noise_config=noise_config,
        circuit=qc_meas,
    )
