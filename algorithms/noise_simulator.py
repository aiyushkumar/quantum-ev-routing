"""
Quantum noise modelling utilities using Qiskit Aer NoiseModel.
Models Markovian single-qubit depolarizing gate errors, two-qubit depolarizing
entangling gate errors, and symmetric measurement readout bit-flip errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error


NOISE_PRESETS: dict[str, dict[str, float]] = {
    "Low Noise": {
        "single_qubit_error": 0.0005,
        "two_qubit_error": 0.003,
        "readout_error": 0.005,
    },
    "Moderate NISQ": {
        "single_qubit_error": 0.001,
        "two_qubit_error": 0.010,
        "readout_error": 0.020,
    },
    "High Noise": {
        "single_qubit_error": 0.003,
        "two_qubit_error": 0.030,
        "readout_error": 0.050,
    },
}


@dataclass
class NoiseConfig:
    preset: str = "Moderate NISQ"
    single_qubit_error: float = 0.001
    two_qubit_error: float = 0.010
    readout_error: float = 0.020

    @classmethod
    def from_preset(cls, preset_name: str) -> "NoiseConfig":
        if preset_name not in NOISE_PRESETS:
            raise ValueError(f"Unknown preset '{preset_name}'. Choose from {list(NOISE_PRESETS.keys())}.")
        vals = NOISE_PRESETS[preset_name]
        return cls(
            preset=preset_name,
            single_qubit_error=vals["single_qubit_error"],
            two_qubit_error=vals["two_qubit_error"],
            readout_error=vals["readout_error"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "single_qubit_error": self.single_qubit_error,
            "two_qubit_error": self.two_qubit_error,
            "readout_error": self.readout_error,
        }


def build_noise_model(config: NoiseConfig) -> NoiseModel:
    """
    Construct a Qiskit Aer NoiseModel with 1Q depolarizing, 2Q depolarizing,
    and symmetric readout errors across all qubits.
    """
    nm = NoiseModel()

    if config.single_qubit_error > 0:
        err_1q = depolarizing_error(config.single_qubit_error, 1)
        nm.add_all_qubit_quantum_error(
            err_1q, ["rx", "ry", "rz", "sx", "x", "h", "u", "u1", "u2", "u3"]
        )

    if config.two_qubit_error > 0:
        err_2q = depolarizing_error(config.two_qubit_error, 2)
        nm.add_all_qubit_quantum_error(err_2q, ["cx", "cz", "rzz", "ecr"])

    if config.readout_error > 0:
        p_ro = min(0.499, max(0.0, config.readout_error))
        ro = ReadoutError([[1.0 - p_ro, p_ro], [p_ro, 1.0 - p_ro]])
        nm.add_all_qubit_readout_error(ro)

    return nm


def noise_assumptions_text(config: NoiseConfig) -> str:
    """Return a concise scientific summary of the simulated noise assumptions."""
    return (
        f"Simulated Markovian NISQ noise model ({config.preset}): "
        f"(1) uniform single-qubit depolarizing error p_1Q = {config.single_qubit_error:.4f} "
        f"on native 1-qubit gates; "
        f"(2) uniform two-qubit depolarizing error p_2Q = {config.two_qubit_error:.4f} "
        f"on entangling gates (CX/RZZ); "
        f"(3) symmetric measurement readout bit-flip probability p_RO = {config.readout_error:.4f}. "
        f"Correlated crosstalk, leakage, and non-Markovian drift are omitted in this simulation model."
    )
