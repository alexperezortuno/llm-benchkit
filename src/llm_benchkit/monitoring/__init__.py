"""Hardware monitoring support for llm-benchkit.

BENCH-003 delivered the configuration surface and the CLI inspection command,
but the monitoring implementation modules are not present in the working
tree. The imports below are therefore optional: llm-benchkit stays fully
operational without hardware monitoring and every monitoring feature degrades
to "unavailable" instead of failing.
"""

from llm_benchkit.config import MonitoringConfig

try:  # pragma: no cover - depends on BENCH-003 implementation availability
    from llm_benchkit.monitoring.capabilities import (
        HardwareCapabilities,
        detect_capabilities,
    )
except ImportError:  # pragma: no cover
    HardwareCapabilities = None  # type: ignore[assignment]

    def detect_capabilities(*args, **kwargs):  # type: ignore[misc]
        """Return an empty capability report when detection is unavailable."""
        return HardwareCapabilities()


__all__ = ["HardwareCapabilities", "MonitoringConfig", "detect_capabilities"]
