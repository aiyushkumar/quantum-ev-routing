"""
Quantum EV Route Optimizer â€” Streamlit Research Dashboard
Performance Analysis of QAOA-Based Shortest Path Optimization for Electric Vehicles Using Quantum Simulation.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import networkx as nx
import pandas as pd
import streamlit as st

from algorithms.classical_milp import solve_classical_milp
from algorithms.dijkstra import solve_dijkstra
from algorithms.noise_simulator import NOISE_PRESETS, NoiseConfig, noise_assumptions_text
from algorithms.qaoa_solver import run_qaoa
from algorithms.qubo_model import build_ev_qubo
from experiments.evaluation import build_comparison_table, generate_pdf_report
from experiments.experiment_config import ExperimentConfig, get_package_versions
from experiments.run_experiments import RESULTS_DIR, run_all_experiments
from models.ev_battery import EVConfig
from models.road_network import (
    SAMPLE_NETWORK_FILES,
    build_custom_network,
    load_sample_network,
    validate_network,
)
from visualization.comparison_charts import (
    plot_bitstring_distribution_plotly,
    plot_convergence_plotly,
    plot_depth_comparison_plotly,
    plot_ideal_vs_noisy_plotly,
    plot_metric_comparison_plotly,
    plot_soc_trajectory_plotly,
    save_distance_energy_time_png,
    save_qaoa_experiment_pngs,
    save_soc_trajectory_png,
)
from visualization.network_visualization import (
    plot_road_network_matplotlib,
    plot_road_network_plotly,
)
from visualization.quantum_circuit import render_circuit_diagram, summarize_circuit


st.set_page_config(
    page_title="Quantum EV Route Optimizer",
    page_icon="âš¡",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent


def _init_session_state() -> None:
    if "network_spec" not in st.session_state:
        spec = load_sample_network(5)
        st.session_state.network_spec = spec
        st.session_state.source_node = spec.default_source
        st.session_state.dest_node = spec.default_destination
        st.session_state.charging_stations = list(spec.default_charging_stations)
    if "ev_config" not in st.session_state:
        st.session_state.ev_config = EVConfig(
            charging_stations=list(st.session_state.charging_stations)
        )
    if "dijkstra_res" not in st.session_state:
        st.session_state.dijkstra_res = None
    if "milp_res" not in st.session_state:
        st.session_state.milp_res = None
    if "milp_cont_res" not in st.session_state:
        st.session_state.milp_cont_res = None
    if "qubo_model" not in st.session_state:
        st.session_state.qubo_model = None
    if "qaoa_ideal_res" not in st.session_state:
        st.session_state.qaoa_ideal_res = None
    if "qaoa_noisy_res" not in st.session_state:
        st.session_state.qaoa_noisy_res = None
    if "exp_df" not in st.session_state:
        csv_path = RESULTS_DIR / "experiment_results.csv"
        if csv_path.exists():
            st.session_state.exp_df = pd.read_csv(csv_path)
        else:
            st.session_state.exp_df = None


_init_session_state()

# ---------------- Sidebar Navigation ----------------
st.sidebar.title("âš¡ Quantum EV Route Optimizer")
st.sidebar.caption("Qiskit Aer Quantum Simulation Research Platform")

SECTIONS = [
    "1. Dashboard Overview",
    "2. Road Network Configuration",
    "3. EV Battery Configuration",
    "4. Classical Optimization",
    "5. Quantum QAOA Optimization",
    "6. Ideal vs Noisy Simulation",
    "7. Experimental Comparison",
    "8. Research Results and Export",
]
selected_section = st.sidebar.radio("Navigation", SECTIONS)

spec = st.session_state.network_spec
ev_cfg: EVConfig = st.session_state.ev_config
src = st.session_state.source_node
dst = st.session_state.dest_node

st.sidebar.markdown("---")
st.sidebar.subheader("Active Problem Snapshot")
st.sidebar.write(f"**Network:** {spec.name}")
st.sidebar.write(f"**Nodes / Edges:** {spec.graph.number_of_nodes()} / {spec.graph.number_of_edges()}")
st.sidebar.write(f"**Route:** `{src}` â†’ `{dst}`")
st.sidebar.write(f"**Battery:** {ev_cfg.battery_capacity_kwh:.0f} kWh (Init {ev_cfg.initial_soc_pct:.0f}%, Res {ev_cfg.min_reserve_pct:.0f}%)")
st.sidebar.write(f"**Chargers:** {ev_cfg.charging_stations}")
st.sidebar.write(f"**Charge/Stop:** +{ev_cfg.charge_gain_kwh:.1f} kWh")


# ==============================================================================
# 1. DASHBOARD OVERVIEW
# ==============================================================================
if selected_section == "1. Dashboard Overview":
    st.title("âš¡ Quantum EV Route Optimizer")
    st.markdown(
        "**Research Title:** *Performance Analysis of QAOA-Based Shortest Path Optimization "
        "for Electric Vehicles Using Quantum Simulation*"
    )
    st.info(
        "All quantum results in this application are produced via **classical simulation of quantum circuits** "
        "using **Qiskit Aer** (`AerSimulator`), compared rigorously against **NetworkX Dijkstra** and "
        "**exact SciPy HiGHS MILP**."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Active Network", f"{spec.graph.number_of_nodes()} Nodes")
    col2.metric("Road Segments", f"{spec.graph.number_of_edges()} Edges")
    col3.metric("Usable Battery Window", f"{ev_cfg.usable_span_kwh:.1f} kWh")
    col4.metric("QUBO Battery Levels", f"{ev_cfg.num_battery_levels} ({ev_cfg.battery_bits}-bit)")

    st.subheader("Research Workflow Architecture")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            **Classical Benchmarks**
            - **Dijkstra's Algorithm:** Minimum-distance path ignoring battery limits and charging; detects range infeasibility.
            - **Exact MILP (HiGHS):** Solves the exact battery-constrained EV shortest-path problem with flow conservation, subtour elimination, reserve bounds, and explicit partial charging.
            - **Exhaustive Verifier:** Cross-validates MILP and QUBO optima over all simple paths on small graphs.
            """
        )
    with c2:
        st.markdown(
            """
            **Quantum QAOA Pipeline (Qiskit + Aer)**
            - **Exact Step-Indexed QUBO:** Binary variables for edge-step selection, absorbing destination wait, discrete battery levels, and charging decisions.
            - **Ising Hamiltonian:** Generated via `QuadraticProgram.to_ising()`.
            - **Constrained XY-Mixer / Standard X-Mixer:** Supports depths $p \\in \\{1, 2, 3\\}$ in both Ideal and Noisy (1Q/2Q depolarizing + readout error) Aer simulation.
            """
        )

    st.plotly_chart(
        plot_road_network_plotly(
            spec.graph,
            src,
            dst,
            ev_cfg.charging_stations,
            routes={
                k: v
                for k, v in {
                    "Dijkstra (Shortest)": st.session_state.dijkstra_res.route
                    if st.session_state.dijkstra_res
                    else [],
                    "Classical MILP": st.session_state.milp_res.route
                    if st.session_state.milp_res and st.session_state.milp_res.feasible
                    else [],
                    "Ideal QAOA": st.session_state.qaoa_ideal_res.best_feasible_route
                    if st.session_state.qaoa_ideal_res and st.session_state.qaoa_ideal_res.feasible
                    else [],
                }.items()
                if v
            },
            title=f"{spec.name} â€” Topology & Active Routes",
        ),
        width="stretch",
    )


# ==============================================================================
# 2. ROAD NETWORK CONFIGURATION
# ==============================================================================
elif selected_section == "2. Road Network Configuration":
    st.title("ðŸ—ºï¸ Road Network Configuration")
    input_mode = st.radio(
        "Network Input Mode",
        ["Predefined Sample Networks", "Custom Graph Configuration"],
        horizontal=True,
    )

    if input_mode == "Predefined Sample Networks":
        sample_choice = st.selectbox(
            "Select Sample Road Network",
            list(SAMPLE_NETWORK_FILES.keys()),
            index=list(SAMPLE_NETWORK_FILES.keys()).index(spec.name)
            if spec.name in SAMPLE_NETWORK_FILES
            else 0,
        )
        if st.button("Load Selected Sample Network", type="primary"):
            new_spec = load_sample_network(sample_choice)
            st.session_state.network_spec = new_spec
            st.session_state.source_node = new_spec.default_source
            st.session_state.dest_node = new_spec.default_destination
            st.session_state.charging_stations = list(new_spec.default_charging_stations)
            st.session_state.ev_config.charging_stations = list(new_spec.default_charging_stations)
            # Clear stale results
            st.session_state.dijkstra_res = None
            st.session_state.milp_res = None
            st.session_state.milp_cont_res = None
            st.session_state.qubo_model = None
            st.session_state.qaoa_ideal_res = None
            st.session_state.qaoa_noisy_res = None
            st.rerun()

    else:
        st.markdown("Configure custom nodes and road edges below, then click **Apply Custom Network**.")
        directed_custom = st.checkbox("Directed Graph", value=spec.directed)
        nodes_init = pd.DataFrame(
            [
                {
                    "id": int(n),
                    "name": d.get("name", f"N{n}"),
                    "x": float(d.get("pos", (n, 0))[0]),
                    "y": float(d.get("pos", (n, 0))[1]),
                }
                for n, d in sorted(spec.graph.nodes(data=True))
            ]
        )
        edges_init = pd.DataFrame(
            [
                {
                    "u": int(u),
                    "v": int(v),
                    "distance": float(d.get("distance", 5.0)),
                    "energy": float(d.get("energy", 10.0)),
                    "travel_time": float(d.get("travel_time", 0.12)),
                    "road_cost": float(d.get("road_cost", 1.5)),
                }
                for u, v, d in spec.graph.edges(data=True)
            ]
        )
        c_left, c_right = st.columns(2)
        with c_left:
            st.caption("Nodes Table")
            edited_nodes = st.data_editor(nodes_init, num_rows="dynamic", key="nodes_editor")
        with c_right:
            st.caption("Edges Table (distance in km, energy in kWh)")
            edited_edges = st.data_editor(edges_init, num_rows="dynamic", key="edges_editor")

        if st.button("Apply Custom Network", type="primary"):
            try:
                nodes_list = edited_nodes.dropna().to_dict(orient="records")
                edges_list = edited_edges.dropna().to_dict(orient="records")
                new_spec = build_custom_network(
                    nodes=nodes_list,
                    edges=edges_list,
                    directed=directed_custom,
                    charging_stations=st.session_state.charging_stations,
                    name="Custom Road Network",
                )
                st.session_state.network_spec = new_spec
                st.session_state.source_node = new_spec.default_source
                st.session_state.dest_node = new_spec.default_destination
                st.session_state.dijkstra_res = None
                st.session_state.milp_res = None
                st.session_state.qubo_model = None
                st.session_state.qaoa_ideal_res = None
                st.session_state.qaoa_noisy_res = None
                st.success("Custom network applied.")
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid custom network: {exc}")

    # Source / Destination Selection
    spec = st.session_state.network_spec
    all_nodes = sorted(spec.graph.nodes())
    c1, c2 = st.columns(2)
    with c1:
        new_src = st.selectbox(
            "Source Node",
            all_nodes,
            index=all_nodes.index(st.session_state.source_node)
            if st.session_state.source_node in all_nodes
            else 0,
            format_func=lambda n: f"{n}: {spec.graph.nodes[n].get('name', f'N{n}')}",
        )
    with c2:
        new_dst = st.selectbox(
            "Destination Node",
            all_nodes,
            index=all_nodes.index(st.session_state.dest_node)
            if st.session_state.dest_node in all_nodes
            else len(all_nodes) - 1,
            format_func=lambda n: f"{n}: {spec.graph.nodes[n].get('name', f'N{n}')}",
        )
    if new_src != st.session_state.source_node or new_dst != st.session_state.dest_node:
        st.session_state.source_node = new_src
        st.session_state.dest_node = new_dst
        st.session_state.dijkstra_res = None
        st.session_state.milp_res = None
        st.session_state.qubo_model = None
        st.session_state.qaoa_ideal_res = None
        st.session_state.qaoa_noisy_res = None

    ok, msg = validate_network(spec.graph, st.session_state.source_node, st.session_state.dest_node)
    if not ok:
        st.error(msg)

    st.plotly_chart(
        plot_road_network_plotly(
            spec.graph,
            st.session_state.source_node,
            st.session_state.dest_node,
            st.session_state.ev_config.charging_stations,
            title=f"{spec.name} ({'Directed' if spec.directed else 'Undirected'})",
        ),
        width="stretch",
    )

    edge_rows = [
        {
            "From": u,
            "To": v,
            "Distance (km)": d.get("distance"),
            "Energy (kWh)": d.get("energy"),
            "Travel Time (hr)": d.get("travel_time"),
            "Road Cost": d.get("road_cost"),
        }
        for u, v, d in spec.graph.edges(data=True)
    ]
    st.dataframe(pd.DataFrame(edge_rows), width="stretch")


# ==============================================================================
# 3. EV BATTERY CONFIGURATION
# ==============================================================================
elif selected_section == "3. EV Battery Configuration":
    st.title("ðŸ”‹ EV Battery & Charging Configuration")
    st.markdown(
        "Charging decisions are modeled explicitly: visiting a charging station does **not** automatically "
        "restore the battery to 100%. Instead, choosing to charge at an eligible node adds "
        "$\\Delta B_{\\text{chg}} = \\eta \\cdot P_{\\text{chg}} \\cdot \\Delta t_{\\text{chg}}$, strictly capped at battery capacity."
    )

    all_nodes = sorted(spec.graph.nodes())
    c1, c2, c3 = st.columns(3)
    with c1:
        cap_kwh = st.number_input("Battery Capacity (kWh)", min_value=15.0, max_value=120.0, value=float(ev_cfg.battery_capacity_kwh), step=5.0)
        init_soc = st.slider("Initial Battery SoC (%)", min_value=20.0, max_value=100.0, value=float(ev_cfg.initial_soc_pct), step=5.0)
        min_res = st.slider("Minimum Reserve Battery (%)", min_value=5.0, max_value=min(50.0, init_soc - 5.0), value=min(float(ev_cfg.min_reserve_pct), init_soc - 5.0), step=5.0)
    with c2:
        e_per_km = st.number_input("Default Energy Consumption (kWh/km)", min_value=0.1, max_value=5.0, value=float(ev_cfg.energy_per_km), step=0.1)
        chg_power = st.number_input("Charging Power (kW)", min_value=5.0, max_value=250.0, value=float(ev_cfg.charging_power_kw), step=5.0)
        chg_eff = st.slider("Charging Efficiency (Î·)", min_value=0.50, max_value=1.00, value=float(ev_cfg.charging_efficiency), step=0.05)
    with c3:
        chg_dur = st.number_input("Charging Session Duration (hours)", min_value=0.1, max_value=2.0, value=float(ev_cfg.charging_duration_hr), step=0.1)
        bat_bits = st.selectbox("QUBO Battery Discretization Bits (m)", [2, 3], index=0 if ev_cfg.battery_bits == 2 else 1)
        valid_station_candidates = [n for n in all_nodes if n != dst]
        default_chg = [n for n in ev_cfg.charging_stations if n in valid_station_candidates]
        chg_nodes = st.multiselect(
            "Eligible Charging Stations",
            options=valid_station_candidates,
            default=default_chg,
            format_func=lambda n: f"{n}: {spec.graph.nodes[n].get('name', f'N{n}')}",
        )

    apply_e_per_km = st.checkbox("Recompute all graph edge energies from Energy/km Ã— Distance", value=False)

    if st.button("Save EV Battery Configuration", type="primary"):
        new_ev = EVConfig(
            battery_capacity_kwh=cap_kwh,
            initial_soc_pct=init_soc,
            min_reserve_pct=min_res,
            energy_per_km=e_per_km,
            charging_stations=chg_nodes,
            charging_power_kw=chg_power,
            charging_efficiency=chg_eff,
            charging_duration_hr=chg_dur,
            battery_bits=bat_bits,
        )
        if apply_e_per_km:
            for u, v in spec.graph.edges():
                spec.graph[u][v]["energy"] = round(float(spec.graph[u][v]["distance"]) * e_per_km, 3)
        st.session_state.ev_config = new_ev
        st.session_state.charging_stations = list(chg_nodes)
        st.session_state.dijkstra_res = None
        st.session_state.milp_res = None
        st.session_state.qubo_model = None
        st.session_state.qaoa_ideal_res = None
        st.session_state.qaoa_noisy_res = None
        st.success("EV Battery Configuration saved.")
        ev_cfg = new_ev

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Initial Energy", f"{ev_cfg.initial_energy_kwh:.1f} kWh")
    m2.metric("Minimum Reserve", f"{ev_cfg.min_reserve_kwh:.1f} kWh")
    m3.metric("Charge Gain / Stop", f"+{ev_cfg.charge_gain_kwh:.1f} kWh")
    m4.metric("QUBO Step Size Î´B", f"{ev_cfg.discretization_step_kwh:.2f} kWh")


# ==============================================================================
# 4. CLASSICAL OPTIMIZATION
# ==============================================================================
elif selected_section == "4. Classical Optimization":
    st.title("ðŸ§® Classical Optimization Engines")
    ok, msg = validate_network(spec.graph, src, dst)
    if not ok:
        st.error(msg)
        st.stop()

    c_opt1, c_opt2 = st.columns([1, 2])
    with c_opt1:
        milp_mode = st.selectbox("MILP Reference Mode", ["discrete", "continuous"], index=0)
        verify_ex = st.checkbox("Verify MILP via Exhaustive Enumeration", value=True)
        run_classical_btn = st.button("Run Dijkstra & Exact MILP", type="primary")

    if run_classical_btn:
        dijk_res = solve_dijkstra(spec.graph, src, dst, ev_cfg)
        milp_disc = solve_classical_milp(spec.graph, src, dst, ev_cfg, mode=milp_mode, verify_exhaustive=verify_ex)
        milp_cont = solve_classical_milp(spec.graph, src, dst, ev_cfg, mode="continuous", verify_exhaustive=False)
        st.session_state.dijkstra_res = dijk_res
        st.session_state.milp_res = milp_disc
        st.session_state.milp_cont_res = milp_cont

    dijk_res = st.session_state.dijkstra_res
    milp_res = st.session_state.milp_res

    if dijk_res and milp_res:
        colA, colB = st.columns(2)
        with colA:
            st.subheader("A. Dijkstra Shortest-Distance Algorithm")
            if dijk_res.feasible:
                st.success("Battery-Feasible Route Found")
            else:
                st.error(f"NOT Battery-Feasible: {dijk_res.violation_reason}")
            st.write(f"**Selected Route:** `{' â†’ '.join(map(str, dijk_res.route))}`")
            st.write(f"**Total Distance:** {dijk_res.total_distance_km:.2f} km")
            st.write(f"**Estimated Energy:** {dijk_res.total_energy_kwh:.2f} kWh")
            st.write(f"**Min / Final SoC:** {dijk_res.min_soc_pct:.1f}% / {dijk_res.final_soc_pct:.1f}%")
            st.write(f"**Execution Time:** {dijk_res.execution_time_s * 1000:.3f} ms")
            st.dataframe(pd.DataFrame(dijk_res.soc_trace), width="stretch")

        with colB:
            st.subheader(f"B. Exact Classical MILP ({milp_res.mode.title()} Mode)")
            if milp_res.feasible:
                st.success(
                    f"Exact Optimal Route Found (Exhaustive Match: {milp_res.exhaustive_match})"
                )
            else:
                st.error(f"Infeasible: {milp_res.status_message}")
            st.write(f"**Selected Route:** `{' â†’ '.join(map(str, milp_res.route))}`")
            st.write(f"**Charging Stops:** {milp_res.charging_nodes or 'None'}")
            st.write(f"**Total Distance:** {milp_res.total_distance_km:.2f} km")
            st.write(f"**Energy Consumed / Charged:** {milp_res.total_energy_kwh:.2f} / +{milp_res.total_energy_charged_kwh:.2f} kWh")
            st.write(f"**Min / Final SoC:** {milp_res.min_soc_pct:.1f}% / {milp_res.final_soc_pct:.1f}%")
            st.write(f"**Execution Time:** {milp_res.execution_time_s * 1000:.3f} ms")
            st.dataframe(pd.DataFrame(milp_res.soc_trace), width="stretch")

        st.plotly_chart(
            plot_soc_trajectory_plotly(
                {"Dijkstra": dijk_res.soc_trace, "Classical MILP": milp_res.soc_trace},
                ev_cfg.min_reserve_pct,
            ),
            width="stretch",
        )
    else:
        st.info("Click **Run Dijkstra & Exact MILP** to compute classical baselines.")


# ==============================================================================
# 5. QUANTUM QAOA OPTIMIZATION
# ==============================================================================
elif selected_section == "5. Quantum QAOA Optimization":
    st.title("âš›ï¸ Quantum QAOA Optimization (Qiskit Aer Ideal Simulation)")
    ok, msg = validate_network(spec.graph, src, dst)
    if not ok:
        st.error(msg)
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        p_reps = st.selectbox("QAOA Depth (p)", [1, 2, 3], index=1)
        mixer_type = st.selectbox("Mixer Architecture", ["xy_constrained", "standard"], index=0)
    with c2:
        shots = st.select_slider("Aer Shots", options=[512, 1024, 2048, 4096], value=4096)
        maxiter = st.slider("COBYLA Max Iterations", min_value=30, max_value=200, value=120, step=10)
    with c3:
        seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)
        cvar_alpha = st.slider("CVaR Î± (1.0 = Standard Mean)", min_value=0.02, max_value=1.0, value=0.05, step=0.01)
    with c4:
        penalty_mult = st.slider("Penalty Weight Multiplier", min_value=1.0, max_value=3.0, value=1.05, step=0.05)
        max_qubits = st.slider("Max Simulation Qubits", min_value=12, max_value=22, value=20, step=1)

    if mixer_type == "xy_constrained":
        st.caption(
            "**Constrained XY-Mixer:** Prepares $|W_k\\rangle$ states on each step-action block and evolves under "
            "$\\sum (X_i X_j + Y_i Y_j)$, preserving the one-action-per-step constraint exactly in ideal simulation."
        )

    if st.button("Build QUBO & Run Ideal QAOA (AerSimulator)", type="primary"):
        with st.spinner("Constructing QUBO/Ising Hamiltonian and running Qiskit Aer QAOA..."):
            if st.session_state.milp_res is None:
                st.session_state.milp_res = solve_classical_milp(spec.graph, src, dst, ev_cfg, mode="discrete")
            if st.session_state.dijkstra_res is None:
                st.session_state.dijkstra_res = solve_dijkstra(spec.graph, src, dst, ev_cfg)

            qm = build_ev_qubo(
                spec.graph,
                src,
                dst,
                ev_cfg,
                penalty_multiplier=penalty_mult,
                max_qubits=max_qubits,
            )
            st.session_state.qubo_model = qm
            ref_dist = (
                st.session_state.milp_res.total_distance_km
                if st.session_state.milp_res and st.session_state.milp_res.feasible
                else None
            )
            q_res = run_qaoa(
                qm,
                p_reps=p_reps,
                shots=shots,
                maxiter=maxiter,
                seed=int(seed),
                mixer_type=mixer_type,
                cvar_alpha=cvar_alpha,
                reference_optimal_distance=ref_dist,
            )
            st.session_state.qaoa_ideal_res = q_res

    qm = st.session_state.qubo_model
    q_res = st.session_state.qaoa_ideal_res
    if qm is not None and q_res is not None:
        if qm.reduction_applied:
            st.warning(qm.reduction_note)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Qubits", f"{q_res.num_qubits}")
        m2.metric("Circuit Depth (Decomp.)", f"{q_res.circuit_depth}")
        m3.metric("COBYLA Evals", f"{q_res.num_evaluations}")
        m4.metric("Feasible Sample Prob", f"{q_res.feasible_probability * 100:.2f}%")
        m5.metric("Approx. Ratio", f"{q_res.approximation_ratio:.3f}")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("QUBO & Ising Summary")
            st.json(
                {
                    "variable_breakdown": qm.variable_breakdown,
                    "penalty_weight_P": round(qm.penalty_weight, 3),
                    "ising_offset": round(qm.ising_offset, 3),
                    "ising_pauli_terms": len(qm.ising_op),
                    "gammas": [round(g, 5) for g in q_res.gammas],
                    "betas": [round(b, 5) for b in q_res.betas],
                    "step_subspace_preserved": f"{q_res.constraint_preserved_fraction*100:.1f}%",
                }
            )
        with col2:
            st.subheader("Measured Solution Summary")
            st.write(f"**Best Measured Bitstring:** `{q_res.best_measured_bitstring}` (QUBO E = {q_res.best_measured_energy:.2f}, Feasible = {q_res.best_measured_feasible})")
            if q_res.feasible:
                st.success(f"**Best Feasible Route:** `{' â†’ '.join(map(str, q_res.best_feasible_route))}` | Charging: {q_res.best_feasible_charging or 'None'}")
                st.write(f"**Distance:** {q_res.best_feasible_distance_km:.2f} km | **Energy:** {q_res.best_feasible_energy_kwh:.2f} kWh")
                st.write(f"**Feasible Samples:** {q_res.feasible_sample_count}/{q_res.shots} | **Optimal Samples:** {q_res.optimal_sample_count}/{q_res.shots} ({q_res.optimal_probability*100:.2f}%)")
            else:
                st.error("No battery-feasible route was sampled in this run (reported explicitly as infeasible).")

        c_p1, c_p2 = st.columns(2)
        with c_p1:
            st.plotly_chart(plot_convergence_plotly(q_res.cost_history), width="stretch")
        with c_p2:
            st.plotly_chart(plot_bitstring_distribution_plotly(q_res.top_bitstrings), width="stretch")

        st.subheader("Top Measured Bitstrings")
        st.dataframe(pd.DataFrame(q_res.top_bitstrings), width="stretch")

        if q_res.circuit is not None:
            st.subheader("QAOA Quantum Circuit Diagram")
            circ_info = summarize_circuit(q_res.circuit)
            st.caption(f"Decomposed Depth: {circ_info['decomposed_depth']} | Total Gates: {circ_info['total_gates']} | Gate Counts: {circ_info['gate_counts']}")
            show_decomp = st.checkbox("Show Full Decomposed Gate-Level Circuit", value=False)
            fig_circ = render_circuit_diagram(q_res.circuit, decomposed=show_decomp)
            st.pyplot(fig_circ)


# ==============================================================================
# 6. IDEAL VS NOISY SIMULATION
# ==============================================================================
elif selected_section == "6. Ideal vs Noisy Simulation":
    st.title("ðŸ“¡ Ideal vs. Noisy Quantum Simulation (Qiskit Aer NoiseModel)")
    if st.session_state.qaoa_ideal_res is None or st.session_state.qubo_model is None:
        st.warning("Run **5. Quantum QAOA Optimization** first so we have an Ideal QAOA baseline to compare against.")
        st.stop()

    q_ideal = st.session_state.qaoa_ideal_res
    qm = st.session_state.qubo_model

    preset = st.selectbox("Noise Profile Preset", list(NOISE_PRESETS.keys()) + ["Custom"], index=1)
    if preset != "Custom":
        vals = NOISE_PRESETS[preset]
        p1q, p2q, pro = vals["single_qubit_error"], vals["two_qubit_error"], vals["readout_error"]
    else:
        p1q, p2q, pro = 0.001, 0.010, 0.020

    c1, c2, c3 = st.columns(3)
    p1q = c1.slider("1-Qubit Gate Depolarizing Error", 0.0, 0.02, float(p1q), step=0.0005, format="%.4f")
    p2q = c2.slider("2-Qubit Gate Depolarizing Error", 0.0, 0.08, float(p2q), step=0.002, format="%.4f")
    pro = c3.slider("Measurement Readout Error", 0.0, 0.15, float(pro), step=0.005, format="%.4f")

    noisy_shots = st.select_slider("Noisy Simulation Shots", options=[128, 256, 512, 1024], value=512 if qm.num_qubits <= 16 else 256)
    opt_under_noise = st.checkbox(
        "Re-optimize COBYLA inside noisy Aer loop (slower for >14 qubits)",
        value=False,
    )

    nc = NoiseConfig(preset=preset, single_qubit_error=p1q, two_qubit_error=p2q, readout_error=pro)
    st.info(noise_assumptions_text(nc))

    if st.button("Run Noisy QAOA Simulation", type="primary"):
        with st.spinner("Running Qiskit Aer noisy quantum trajectory simulation..."):
            ref_dist = (
                st.session_state.milp_res.total_distance_km
                if st.session_state.milp_res and st.session_state.milp_res.feasible
                else None
            )
            q_noisy = run_qaoa(
                qm,
                p_reps=q_ideal.p_reps,
                shots=noisy_shots,
                maxiter=60,
                seed=q_ideal.seed,
                mixer_type=q_ideal.mixer_type,
                cvar_alpha=q_ideal.cvar_alpha,
                noise_config=nc,
                optimize_under_noise=opt_under_noise,
                ideal_optimal_params=None if opt_under_noise else q_ideal.optimal_params,
                reference_optimal_distance=ref_dist,
            )
            st.session_state.qaoa_noisy_res = q_noisy

    q_noisy = st.session_state.qaoa_noisy_res
    if q_noisy is not None:
        comp_rows = [
            {
                "Simulation Mode": "Ideal QAOA",
                "Feasible Route Found": q_ideal.feasible,
                "Best Feasible Distance (km)": q_ideal.best_feasible_distance_km,
                "Approximation Ratio": round(q_ideal.approximation_ratio, 4),
                "Feasible Samples": f"{q_ideal.feasible_sample_count}/{q_ideal.shots}",
                "Feasible Prob (%)": round(q_ideal.feasible_probability * 100.0, 3),
                "Optimal Prob (%)": round(q_ideal.optimal_probability * 100.0, 3),
                "Step Subspace Preserved (%)": round(q_ideal.constraint_preserved_fraction * 100.0, 2),
                "Runtime (s)": round(q_ideal.execution_time_s, 3),
            },
            {
                "Simulation Mode": f"Noisy QAOA ({nc.preset})",
                "Feasible Route Found": q_noisy.feasible,
                "Best Feasible Distance (km)": q_noisy.best_feasible_distance_km,
                "Approximation Ratio": round(q_noisy.approximation_ratio, 4),
                "Feasible Samples": f"{q_noisy.feasible_sample_count}/{q_noisy.shots}",
                "Feasible Prob (%)": round(q_noisy.feasible_probability * 100.0, 3),
                "Optimal Prob (%)": round(q_noisy.optimal_probability * 100.0, 3),
                "Step Subspace Preserved (%)": round(q_noisy.constraint_preserved_fraction * 100.0, 2),
                "Runtime (s)": round(q_noisy.execution_time_s, 3),
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch")
        st.plotly_chart(plot_bitstring_distribution_plotly(q_noisy.top_bitstrings, title="Noisy QAOA Top Measured Bitstrings"), width="stretch")


# ==============================================================================
# 7. EXPERIMENTAL COMPARISON
# ==============================================================================
elif selected_section == "7. Experimental Comparison":
    st.title("ðŸ“Š Experimental Comparison & Benchmark Suite")

    dijk_res = st.session_state.dijkstra_res
    milp_res = st.session_state.milp_res
    q_ideal = st.session_state.qaoa_ideal_res
    q_noisy = st.session_state.qaoa_noisy_res

    if any(x is not None for x in (dijk_res, milp_res, q_ideal, q_noisy)):
        st.subheader("Current Instance Comparison (Dijkstra vs. MILP vs. Ideal QAOA vs. Noisy QAOA)")
        matrix_df, tidy_df = build_comparison_table(dijk_res, milp_res, q_ideal, q_noisy)
        st.dataframe(matrix_df, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_metric_comparison_plotly(tidy_df, "Distance (km)", "Route Distance Comparison", "Distance (km)"),
                width="stretch",
            )
            st.plotly_chart(
                plot_metric_comparison_plotly(tidy_df, "Execution Time (s)", "Execution Time Comparison (Log Scale)", "Seconds (log)", log_y=True),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                plot_metric_comparison_plotly(tidy_df, "Energy Consumed (kWh)", "Energy Consumption Comparison", "Energy (kWh)"),
                width="stretch",
            )
            st.plotly_chart(
                plot_soc_trajectory_plotly(
                    {
                        "Dijkstra": dijk_res.soc_trace if dijk_res else [],
                        "Classical MILP": milp_res.soc_trace if milp_res else [],
                        "Ideal QAOA": q_ideal.best_feasible_soc_trace if q_ideal else [],
                        "Noisy QAOA": q_noisy.best_feasible_soc_trace if q_noisy else [],
                    },
                    ev_cfg.min_reserve_pct,
                ),
                width="stretch",
            )
    else:
        st.info("Run Classical and QAOA solvers in Sections 4â€“6 to populate live single-instance comparisons.")

    st.markdown("---")
    st.subheader("Reproducible 6-Experiment Benchmark Suite (Experiments 1â€“6)")
    st.caption(
        "Runs Exp 1 (5-node), Exp 2 (6-node), Exp 3 (8-node), Exp 4 (p=1,2,3), "
        "Exp 5 (Ideal vs Noisy), and Exp 6 (Battery Capacity Sensitivity) across multiple seeds."
    )
    if st.button("Run Full 6-Experiment Benchmark Suite", type="primary"):
        prog = st.progress(0.0)
        status_txt = st.empty()

        def _cb(msg: str, frac: float) -> None:
            status_txt.write(msg)
            prog.progress(frac)

        out = run_all_experiments(progress_cb=_cb)
        st.session_state.exp_df = out["experiment_df"]
        st.success("All 6 experiments completed and saved to `results/`.")

    exp_df = st.session_state.exp_df
    if exp_df is not None and not exp_df.empty:
        st.dataframe(exp_df, width="stretch")
        d_sub = exp_df[exp_df["experiment"] == "Exp4_Depth_Comparison"]
        n_sub = exp_df[exp_df["experiment"] == "Exp5_Ideal_vs_Noisy"]
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            if not d_sub.empty:
                st.plotly_chart(plot_depth_comparison_plotly(d_sub), width="stretch")
        with c_e2:
            if not n_sub.empty:
                st.plotly_chart(plot_ideal_vs_noisy_plotly(n_sub), width="stretch")


# ==============================================================================
# 8. RESEARCH RESULTS AND EXPORT
# ==============================================================================
elif selected_section == "8. Research Results and Export":
    st.title("ðŸ“„ Research Data & Publication Export")

    cfg = ExperimentConfig()
    exp_df = st.session_state.exp_df

    matrix_df, tidy_df = build_comparison_table(
        st.session_state.dijkstra_res,
        st.session_state.milp_res,
        st.session_state.qaoa_ideal_res,
        st.session_state.qaoa_noisy_res,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        if exp_df is not None and not exp_df.empty:
            st.download_button(
                "â¬‡ï¸ Download Experiment Results (CSV)",
                data=exp_df.to_csv(index=False).encode("utf-8"),
                file_name="experiment_results.csv",
                mime="text/csv",
            )
        st.download_button(
            "â¬‡ï¸ Download Comparison Table (CSV)",
            data=matrix_df.to_csv(index=False).encode("utf-8"),
            file_name="comparison_summary.csv",
            mime="text/csv",
        )

    with col2:
        st.download_button(
            "â¬‡ï¸ Download Experiment Config (JSON)",
            data=json.dumps(cfg.to_dict(), indent=2).encode("utf-8"),
            file_name="experiment_config.json",
            mime="application/json",
        )
        math_md_path = ROOT_DIR / "mathematical_model.md"
        if math_md_path.exists():
            st.download_button(
                "â¬‡ï¸ Download Mathematical Model (MD)",
                data=math_md_path.read_text(encoding="utf-8").encode("utf-8"),
                file_name="mathematical_model.md",
                mime="text/markdown",
            )

    with col3:
        if st.button("Generate PNG Bundle & Consolidated PDF Report", type="primary"):
            fig_dir = RESULTS_DIR / "figures"
            fig_dir.mkdir(parents=True, exist_ok=True)
            figs = []
            net_png = fig_dir / "road_network_routes.png"
            plot_road_network_matplotlib(
                spec.graph,
                src,
                dst,
                ev_cfg.charging_stations,
                routes={
                    k: v
                    for k, v in {
                        "Dijkstra (Shortest)": st.session_state.dijkstra_res.route
                        if st.session_state.dijkstra_res
                        else [],
                        "Classical MILP": st.session_state.milp_res.route
                        if st.session_state.milp_res and st.session_state.milp_res.feasible
                        else [],
                        "Ideal QAOA": st.session_state.qaoa_ideal_res.best_feasible_route
                        if st.session_state.qaoa_ideal_res and st.session_state.qaoa_ideal_res.feasible
                        else [],
                        "Noisy QAOA": st.session_state.qaoa_noisy_res.best_feasible_route
                        if st.session_state.qaoa_noisy_res and st.session_state.qaoa_noisy_res.feasible
                        else [],
                    }.items()
                    if v
                },
                save_path=net_png,
            )
            figs.append(net_png)
            if not tidy_df.empty:
                det_p = save_distance_energy_time_png(tidy_df, fig_dir)
                figs.extend(det_p.values())
            if st.session_state.dijkstra_res or st.session_state.milp_res:
                soc_p = save_soc_trajectory_png(
                    {
                        "Dijkstra": st.session_state.dijkstra_res.soc_trace if st.session_state.dijkstra_res else [],
                        "Classical MILP": st.session_state.milp_res.soc_trace if st.session_state.milp_res else [],
                        "Ideal QAOA": st.session_state.qaoa_ideal_res.best_feasible_soc_trace if st.session_state.qaoa_ideal_res else [],
                        "Noisy QAOA": st.session_state.qaoa_noisy_res.best_feasible_soc_trace if st.session_state.qaoa_noisy_res else [],
                    },
                    ev_cfg.min_reserve_pct,
                    fig_dir / "soc_trajectory.png",
                )
                figs.append(soc_p)
            if exp_df is not None and not exp_df.empty:
                ep = save_qaoa_experiment_pngs(
                    exp_df,
                    fig_dir,
                    top_bitstrings=st.session_state.qaoa_ideal_res.top_bitstrings
                    if st.session_state.qaoa_ideal_res
                    else None,
                )
                figs.extend(ep.values())

            pdf_bytes = generate_pdf_report(
                config=cfg,
                summary_matrix_df=matrix_df,
                exp_df=exp_df,
                figure_paths=figs,
                run_metadata={
                    "seeds": cfg.seeds,
                    "graph_size": f"{spec.graph.number_of_nodes()} nodes / {spec.graph.number_of_edges()} edges",
                    "num_qubits": st.session_state.qaoa_ideal_res.num_qubits
                    if st.session_state.qaoa_ideal_res
                    else "N/A",
                    "p_reps": st.session_state.qaoa_ideal_res.p_reps
                    if st.session_state.qaoa_ideal_res
                    else cfg.qaoa_depths,
                },
                output_path=RESULTS_DIR / "research_report.pdf",
            )
            st.session_state.generated_pdf = pdf_bytes
            st.session_state.generated_figs = figs
            st.success("Generated PNG figures and consolidated PDF report!")

    pdf_file = RESULTS_DIR / "research_report.pdf"
    pdf_bytes_ready = st.session_state.get("generated_pdf") or (
        pdf_file.read_bytes() if pdf_file.exists() else None
    )
    if pdf_bytes_ready:
        st.download_button(
            "â¬‡ï¸ Download Consolidated Research Report (PDF)",
            data=pdf_bytes_ready,
            file_name="quantum_ev_routing_report.pdf",
            mime="application/pdf",
        )

    fig_dir = RESULTS_DIR / "figures"
    if fig_dir.exists() and any(fig_dir.glob("*.png")):
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for png in sorted(fig_dir.glob("*.png")):
                zf.write(png, arcname=png.name)
        st.download_button(
            "â¬‡ï¸ Download All Figures as PNG (ZIP)",
            data=zip_buf.getvalue(),
            file_name="quantum_ev_routing_figures_png.zip",
            mime="application/zip",
        )

    st.subheader("Software Environment & Package Versions")
    st.json(get_package_versions())
