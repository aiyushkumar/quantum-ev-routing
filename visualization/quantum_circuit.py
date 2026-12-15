"""
Quantum circuit rendering and gate-count inspection utilities for QAOA circuits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from qiskit import QuantumCircuit


def render_circuit_diagram(
    circuit: QuantumCircuit,
    decomposed: bool = False,
    fold: int = 40,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Render a Qiskit QuantumCircuit as a Matplotlib figure.
    Falls back cleanly to text-style Matplotlib rendering if MPL drawer hits layout limits.
    """
    target_qc = circuit.decompose() if decomposed else circuit
    try:
        fig = target_qc.draw(output="mpl", fold=fold, style="iqp")
        if save_path is not None:
            fig.savefig(save_path, dpi=180, bbox_inches="tight")
        return fig
    except Exception:
        txt = str(target_qc.draw(output="text", fold=100))
        fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * target_qc.num_qubits)), dpi=150)
        ax.text(0.01, 0.99, txt, family="monospace", fontsize=7.5, va="top", ha="left")
        ax.axis("off")
        if save_path is not None:
            fig.savefig(save_path, dpi=180, bbox_inches="tight")
        return fig


def summarize_circuit(circuit: QuantumCircuit) -> dict[str, Any]:
    """Extract structural circuit metrics (qubits, depth, gate counts)."""
    decomposed = circuit.decompose()
    ops = {str(k): int(v) for k, v in decomposed.count_ops().items()}
    return {
        "num_qubits": circuit.num_qubits,
        "abstract_depth": int(circuit.depth()),
        "decomposed_depth": int(decomposed.depth()),
        "total_gates": int(sum(ops.values())),
        "gate_counts": ops,
    }
