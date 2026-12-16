"""Hardware capability detection for llm-benchkit.

Reports the operating system, CPU, memory and GPU devices available for
hardware monitoring. Detection is read-only: no runtime is started and no
model is loaded.
"""

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any

try:  # pragma: no cover - optional dependency
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


@dataclass
class ProviderCapability:
    """Capability state of a single monitoring provider."""

    name: str
    state: str = "unavailable"
    backend: str = "none"
    reason: str = ""
    metrics: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON."""
        return {
            "name": self.name,
            "state": self.state,
            "backend": self.backend,
            "reason": self.reason,
            "metrics": dict(self.metrics),
        }


@dataclass
class HardwareCapabilities:
    """Complete hardware capability report."""

    os: dict[str, Any] = field(default_factory=dict)
    cpu: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    swap: dict[str, Any] = field(default_factory=dict)
    gpus: list[dict[str, Any]] = field(default_factory=list)
    providers: dict[str, ProviderCapability] = field(default_factory=dict)
    selected_backend: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON."""
        return {
            "os": dict(self.os),
            "cpu": dict(self.cpu),
            "memory": dict(self.memory),
            "swap": dict(self.swap),
            "gpus": list(self.gpus),
            "providers": {name: provider.to_dict() for name, provider in self.providers.items()},
            "selected_backend": self.selected_backend,
        }


def _detect_system_provider() -> ProviderCapability:
    """Detect the system-level monitoring provider."""
    if psutil is None:
        return ProviderCapability(
            name="system",
            state="unavailable",
            backend="none",
            reason="psutil is not installed",
        )
    return ProviderCapability(
        name="system",
        state="available",
        backend="psutil",
        reason="",
        metrics={
            "cpu_percent": "available",
            "memory": "available",
            "process": "available",
        },
    )


def _detect_nvidia_provider() -> ProviderCapability:
    """Detect the NVIDIA monitoring provider."""
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return ProviderCapability(
            name="nvidia",
            state="unavailable",
            backend="none",
            reason="nvidia-smi not found in PATH",
        )
    return ProviderCapability(
        name="nvidia",
        state="available",
        backend="nvidia-smi",
        reason="",
        metrics={
            "utilization": "available",
            "memory": "available",
            "temperature": "available",
        },
    )


def _detect_apple_provider() -> ProviderCapability:
    """Detect the Apple Silicon monitoring provider."""
    if platform.system() != "Darwin":
        return ProviderCapability(
            name="apple",
            state="unavailable",
            backend="none",
            reason="not running on macOS",
        )
    binary = shutil.which("powermetrics")
    if binary is None:
        return ProviderCapability(
            name="apple",
            state="unavailable",
            backend="none",
            reason="powermetrics not found in PATH",
        )
    return ProviderCapability(
        name="apple",
        state="available",
        backend="powermetrics",
        reason="",
        metrics={
            "cpu_power": "available",
            "gpu_power": "available",
        },
    )


def _detect_gpus() -> list[dict[str, Any]]:
    """Detect GPU devices."""
    gpus: list[dict[str, Any]] = []
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return gpus
    try:
        result = subprocess.run(
            [
                binary,
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return gpus

    for line in result.stdout.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        gpus.append(
            {
                "device_id": parts[0],
                "name": parts[1],
                "memory_total_mib": parts[2] if len(parts) > 2 else None,
            }
        )
    return gpus


def detect_capabilities() -> HardwareCapabilities:
    """Detect available hardware monitoring capabilities."""
    capabilities = HardwareCapabilities()

    capabilities.os = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
    }

    capabilities.cpu = {
        "architecture": platform.machine(),
        "logical_count": os.cpu_count(),
        "physical_count": psutil.cpu_count(logical=False) if psutil else None,
    }

    if psutil is not None:
        memory = psutil.virtual_memory()
        capabilities.memory = {
            "total_bytes": memory.total,
            "available_bytes": memory.available,
            "used_bytes": memory.used,
            "percent": memory.percent,
        }
        swap = psutil.swap_memory()
        capabilities.swap = {
            "total_bytes": swap.total,
            "used_bytes": swap.used,
            "free_bytes": swap.free,
            "percent": swap.percent,
        }

    capabilities.gpus = _detect_gpus()

    system_provider = _detect_system_provider()
    nvidia_provider = _detect_nvidia_provider()
    apple_provider = _detect_apple_provider()
    capabilities.providers = {
        "system": system_provider,
        "nvidia": nvidia_provider,
        "apple": apple_provider,
    }

    if system_provider.state == "available":
        capabilities.selected_backend = "system"
    elif nvidia_provider.state == "available":
        capabilities.selected_backend = "nvidia"
    elif apple_provider.state == "available":
        capabilities.selected_backend = "apple"

    return capabilities


__all__ = ["HardwareCapabilities", "ProviderCapability", "detect_capabilities"]
