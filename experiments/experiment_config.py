"""
Reproducible experimental configuration and environment metadata tracking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
import platform
from typing import Any


def get_package_versions() -> dict[str, str]:
    """Collect exact installed versions of key scientific and quantum packages."""
    packages = [
        "qiskit",
        "qiskit-aer",
        "qiskit-optimization",
        "qiskit-algorithms",
        "networkx",
        "numpy",
        "pandas",
        "scipy",
        "pulp",
        "matplotlib",
        "plotly",
        "streamlit",
        "reportlab",
    ]
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


@dataclass
class ExperimentConfig:
    experiment_date: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    seeds: list[int] = field(default_factory=lambda: [11, 23, 42])
    qaoa_depths: list[int] = field(default_factory=lambda: [1, 2, 3])
    default_p_reps: int = 2
    optimizer_method: str = "COBYLA"
    maxiter: int = 100
    mixer_type: str = "xy_constrained"
    cvar_alpha: float = 0.05
    penalty_multiplier: float = 1.05
    ideal_shots: int = 4096
    noisy_shots: int = 512
    noisy_shots_large: int = 256
    noise_presets: list[str] = field(
        default_factory=lambda: ["Low Noise", "Moderate NISQ", "High Noise"]
    )
    battery_capacities_kwh: list[float] = field(default_factory=lambda: [30.0, 40.0, 50.0, 60.0])
    package_versions: dict[str, str] = field(default_factory=get_package_versions)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return out
