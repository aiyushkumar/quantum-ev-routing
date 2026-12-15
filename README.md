# Quantum EV Route Optimizer

**Research Project:** *Performance Analysis of QAOA-Based Shortest Path Optimization for Electric Vehicles Using Quantum Simulation*

An interactive, reproducible scientific simulation platform built with **Qiskit**, **Qiskit Aer**, **Qiskit Optimization**, **NetworkX**, **SciPy (HiGHS MILP)**, and **Streamlit** to compare classical shortest-path routing, exact classical constrained optimization, and Quantum Approximate Optimization Algorithm (QAOA) simulation under ideal and noisy conditions.

---

## Research Objectives

1. Formulate a mathematically exact QUBO and Ising Hamiltonian for battery-constrained Electric Vehicle (EV) shortest-path routing with explicit partial charging decisions, battery-state discretization, capacity bounds, and reserve constraints.
2. Verify strict mathematical equivalence between the classical MILP formulation, exhaustive simple-path enumeration, and the QUBO ground state.
3. Evaluate QAOA performance across circuit depths ($p = 1, 2, 3$), mixer designs (Standard X-Mixer vs. Constrained W-state XY-Mixer), and multi-seed stochastic optimization using Qiskit Aer.
4. Quantify the impact of simulated NISQ hardware noise (1Q/2Q depolarizing gate errors and measurement readout errors) on feasible-route sampling probability and approximation ratio.
5. Provide reproducible CSV, JSON, PNG, and consolidated PDF research exports suitable for conference-paper analysis.

---

## Key Features

- **8-Section Interactive Streamlit Dashboard:**
  1. Dashboard Overview
  2. Road Network Configuration (predefined 5-, 6-, and 8-node networks + custom graph editor)
  3. EV Battery Configuration (capacity, initial SoC, minimum reserve, energy/km, charging power, efficiency, session duration, discretization bits)
  4. Classical Optimization (Dijkstra + exact Discrete/Continuous HiGHS MILP + Exhaustive Verification)
  5. Quantum QAOA Optimization (depths $p=1,2,3$, Constrained XY-Mixer & Standard X-Mixer, CVaR-QAOA, circuit diagrams, measurement distributions)
  6. Ideal vs. Noisy Simulation (Low, Moderate NISQ, High, and Custom noise profiles via `qiskit_aer.noise`)
  7. Experimental Comparison (4-way comparison matrix + 9 interactive visualizations + 6-experiment benchmark runner)
  8. Research Results and Export (CSV, JSON, Markdown, PNG figure bundle, and ReportLab PDF report)

---

## Project Architecture

```text
quantum_ev_routing/
├── app.py                        # Streamlit dashboard ("Quantum EV Route Optimizer")
├── requirements.txt              # Tested compatible Python package versions
├── README.md                     # Project overview, setup, and methodology
├── mathematical_model.md         # Full QUBO, Ising, and QAOA mathematical formulation
├── algorithms/
│   ├── dijkstra.py               # NetworkX Dijkstra + battery feasibility diagnostics
│   ├── classical_milp.py         # SciPy HiGHS MILP (discrete & continuous) + exhaustive verifier
│   ├── qubo_model.py             # Exact step-indexed QUBO & Qiskit Ising conversion
│   ├── qaoa_solver.py            # Qiskit QAOA (Standard X & Constrained XY mixers, Aer sim)
│   └── noise_simulator.py        # Qiskit Aer NoiseModel (1Q/2Q depolarizing + readout)
├── models/
│   ├── road_network.py           # NetworkX graph loader & custom network builder
│   └── ev_battery.py             # EV battery parameters, discretization, physics evaluator
├── experiments/
│   ├── experiment_config.py      # Reproducible configuration & package version capture
│   ├── run_experiments.py        # Reproducible 6-experiment benchmark suite
│   └── evaluation.py             # Comparison tables & consolidated ReportLab PDF builder
├── visualization/
│   ├── network_visualization.py  # Plotly & Matplotlib road-network/route plots
│   ├── comparison_charts.py      # Interactive Plotly & publication PNG charts
│   └── quantum_circuit.py        # Qiskit circuit diagram & gate-count summary
├── data/sample_networks/         # 5-node, 6-node, and 8-node benchmark JSON graphs
├── results/                      # Generated CSVs, JSON configs, PNGs, and PDF reports
└── tests/                        # Pytest verification suite
```

---

## Installation

Python 3.11 or 3.12 is recommended. Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## Execution Instructions

### Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
*(Or `python -m streamlit run app.py` if the user Scripts folder is not on `PATH`.)*

### Run the Reproducible 6-Experiment Benchmark Suite (CLI)
```bash
python -m experiments.run_experiments
```
Outputs are written to `results/experiment_results.csv`, `results/comparison_summary.csv`, `results/experiment_config.json`, `results/figures/*.png`, and `results/research_report.pdf`.

### Run Automated Validation Tests
```bash
pytest -v
```

---

## Mathematical Formulation Summary

The optimization minimizes total route distance $\sum_{t,a} d_a x_{a,t}$ over simple $s \to d$ routes of at most $T$ steps subject to:
- Source departure and absorbing destination arrival,
- Step-to-step flow conservation and subtour prevention,
- Discrete battery-level bounds $0 \le \tilde{b}_t \le 2^m - 1$ mapping $[B_{\min}, C_{\text{bat}}]$,
- Explicit partial charging $\tilde{\Delta} = \lfloor \eta P_{\text{chg}} \Delta t_{\text{chg}} / \delta B \rfloor$ permitted only when visiting an eligible station and guarded against overcharging past $C_{\text{bat}}$.

See [mathematical_model.md](mathematical_model.md) for full equations, penalty weights, Ising conversion, and the Constrained XY-Mixer proof of subspace preservation.

---

## Experimental Methodology

1. **Experiment 1–3 (Network Scaling):** Evaluates 5-node (14 qubits), 6-node (13 qubits), and 8-node (18 qubits) networks across Dijkstra, exact MILP, Ideal QAOA, and Noisy QAOA over multiple random seeds.
2. **Experiment 4 (Circuit Depth):** Sweeps QAOA depth $p \in \{1, 2, 3\}$ on the 5-node instance across multiple seeds.
3. **Experiment 5 (Noise Sensitivity):** Compares Ideal Aer simulation against Low, Moderate NISQ, and High noise profiles.
4. **Experiment 6 (Battery Sensitivity):** Sweeps battery capacity $C_{\text{bat}} \in \{30, 40, 50, 60\}$ kWh to observe feasibility transitions between Dijkstra, MILP, and QAOA.

All quantum outputs are generated exclusively from classical Qiskit Aer simulations with recorded random seeds and shot counts—no quantum hardware execution is claimed and no results are fabricated.

---

## Limitations & Future Improvements

- **Small Graph Size & Qubit Scaling:** Full exact statevector simulation is limited to ~20 qubits on standard workstations; larger networks require corridor subgraph reduction or decomposition.
- **Simulation vs. Hardware Runtime:** Classical MILP solves these graphs in milliseconds, whereas Aer simulation takes seconds; no quantum speedup is claimed.
- **Penalty Sensitivity & Noise Simplifications:** QUBO penalty weights affect the Ising spectral width, and the Aer NoiseModel assumes uniform Markovian depolarizing and symmetric readout errors without hardware-topology routing overhead.
- **Future Work:** Warm-started QAOA from LP relaxations, hardware-efficient ansatz compression, error mitigation (ZNE / readout calibration), and multi-vehicle fleet routing.
