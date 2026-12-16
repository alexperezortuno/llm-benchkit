"""Deterministic comparison and comparability classification.

Two normalized benchmark or matrix-configuration records are compared on:

- identity (model, backend, hardware),
- controlled parameters (effective configuration),
- metric magnitudes.

The result classifies the pair as one of
``COMPARABLE``, ``COMPARABLE_WITH_WARNINGS``, ``NOT_COMPARABLE`` or
``INSUFFICIENT_EVIDENCE`` and reports per-metric deltas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from llm_benchkit.results.models import (
    METRIC_DIRECTIONS,
    METRIC_LABELS,
    METRIC_UNITS,
    ComparisonStatus,
)

# Metrics used for comparison and report tables, in stable display order.
COMPARISON_METRICS: tuple[str, ...] = (
    "generation_throughput",
    "prompt_throughput",
    "effective_decode_tps",
    "ttft_ms",
    "end_to_end_ms",
    "duration_seconds",
    "generated_tokens",
    "mean_generated_tokens",
)

# Parameter keys whose differences indicate a distinct controlled variable.
CONTROLLED_PARAMETER_KEYS: tuple[str, ...] = (
    "context",
    "batch",
    "ubatch",
    "threads",
    "gpu_layers",
    "parallel",
    "cpu_moe",
    "flash_attn",
    "cache_type_k",
    "cache_type_v",
    "moe_cache_mib",
    "moe_cache_cpu_share",
)

_METRIC_LABELS = {
    "generated_tokens": "Generated tokens (mean)",
    "mean_generated_tokens": "Mean generated tokens",
    **METRIC_LABELS,
}
_METRIC_UNITS = {
    "generated_tokens": "tokens",
    "mean_generated_tokens": "tokens",
    **METRIC_UNITS,
}
_METRIC_DIRECTIONS = {
    "generated_tokens": "neutral",
    "mean_generated_tokens": "neutral",
    **METRIC_DIRECTIONS,
}


class ComparisonError(ValueError):
    """Raised when a comparison cannot be built from the inputs."""


@dataclass
class MetricComparison:
    """Delta between two values of a single metric."""

    name: str
    label: str
    unit: str
    direction: str
    left: float | None
    right: float | None
    delta: float | None
    pct_change: float | None
    winner: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "unit": self.unit,
            "direction": self.direction,
            "left": self.left,
            "right": self.right,
            "delta": self.delta,
            "pct_change": self.pct_change,
            "winner": self.winner,
        }


@dataclass
class ComparisonResult:
    """Outcome of comparing two normalized records."""

    status: str
    kind: str
    left_identity: str
    right_identity: str
    controlled_differences: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    metrics: list[MetricComparison] = field(default_factory=list)

    @property
    def comparable(self) -> bool:
        return self.status in {
            ComparisonStatus.COMPARABLE.value,
            ComparisonStatus.COMPARABLE_WITH_WARNINGS.value,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "comparable": self.comparable,
            "kind": self.kind,
            "left_identity": self.left_identity,
            "right_identity": self.right_identity,
            "controlled_differences": self.controlled_differences,
            "warnings": self.warnings,
            "reasons": self.reasons,
            "metrics": [m.to_dict() for m in self.metrics],
        }


def _parameters(record: dict[str, Any]) -> dict[str, Any]:
    config = record.get("effective_config")
    if not isinstance(config, dict):
        return {}
    parameters = config.get("parameters")
    return parameters if isinstance(parameters, dict) else {}


def _hardware(record: dict[str, Any]) -> dict[str, Any]:
    hardware = record.get("hardware")
    return hardware if isinstance(hardware, dict) else {}


def _fingerprint(record: dict[str, Any]) -> Any:
    value = record.get("model_fingerprint")
    if value in {None, "not_collected", "error", ""}:
        return None
    return value


def _metric_value(record: dict[str, Any], name: str) -> float | None:
    value = record.get(name)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _controlled_differences(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    left_params = _parameters(left)
    right_params = _parameters(right)
    keys = sorted(set(left_params) | set(right_params))
    differences: list[str] = []
    for key in keys:
        if key not in CONTROLLED_PARAMETER_KEYS:
            continue
        if left_params.get(key) != right_params.get(key):
            differences.append(key)
    return differences


def _winner(name: str, left: float | None, right: float | None) -> str | None:
    if left is None or right is None or left == right:
        return "tie" if left == right else None
    direction = _METRIC_DIRECTIONS.get(name, "neutral")
    if direction == "neutral":
        return "tie"
    better_right = right > left if direction == "higher_is_better" else right < left
    return "right" if better_right else "left"


def compare_records(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    kind: str,
) -> ComparisonResult:
    """Compare two decoded records and classify their comparability."""
    if kind not in {"benchmark", "matrix_config"}:
        raise ComparisonError(f"Unsupported comparison kind: {kind}")

    left_identity = str(left.get("benchmark_run_id") or left.get("configuration_id") or "?")
    right_identity = str(right.get("benchmark_run_id") or right.get("configuration_id") or "?")

    reasons: list[str] = []
    warnings: list[str] = []

    # Identity: model.
    left_model = left.get("model_name")
    right_model = right.get("model_name")
    if left_model and right_model and left_model != right_model:
        reasons.append(f"model_name differs: {left_model} vs {right_model}")

    left_fp = _fingerprint(left)
    right_fp = _fingerprint(right)
    if kind == "benchmark":
        if left_fp is not None and right_fp is not None and left_fp != right_fp:
            reasons.append("model_fingerprint differs")
        elif left_fp is None or right_fp is None:
            warnings.append("model_fingerprint missing on one side")

    # Identity: backend.
    left_backend = left.get("backend")
    right_backend = right.get("backend")
    if left_backend and right_backend and left_backend != right_backend:
        reasons.append(f"backend differs: {left_backend} vs {right_backend}")

    # Identity: suite and mode (benchmark only).
    if kind == "benchmark":
        for field_name in ("suite", "mode"):
            left_value = left.get(field_name)
            right_value = right.get(field_name)
            if left_value and right_value and left_value != right_value:
                reasons.append(f"{field_name} differs: {left_value} vs {right_value}")

    # Identity: hardware (OS and architecture).
    left_hw = _hardware(left)
    right_hw = _hardware(right)
    if left_hw or right_hw:
        for key in ("os", "architecture"):
            left_os = left_hw.get(key)
            right_os = right_hw.get(key)
            if left_os and right_os and left_os != right_os:
                reasons.append(f"hardware {key} differs: {left_os} vs {right_os}")

    # Controlled variables: effective parameters.
    differences = _controlled_differences(left, right)
    if len(differences) > 1:
        reasons.append(f"multiple controlled parameters differ: {', '.join(differences)}")

    # Timezone uncertainty.
    if left.get("timezone_uncertainty") or right.get("timezone_uncertainty"):
        warnings.append("timestamp timezone uncertainty on at least one record")

    # Metric availability.
    left_available = sum(1 for name in COMPARISON_METRICS if _metric_value(left, name) is not None)
    right_available = sum(
        1 for name in COMPARISON_METRICS if _metric_value(right, name) is not None
    )
    metrics = [
        MetricComparison(
            name=name,
            label=_METRIC_LABELS.get(name, name),
            unit=_METRIC_UNITS.get(name, ""),
            direction=_METRIC_DIRECTIONS.get(name, "neutral"),
            left=(lv := _metric_value(left, name)),
            right=(rv := _metric_value(right, name)),
            delta=(None if lv is None or rv is None else rv - lv),
            pct_change=(
                None if lv is None or rv is None or lv == 0 else (rv - lv) / abs(lv) * 100.0
            ),
            winner=_winner(name, lv if lv is not None else None, rv if rv is not None else None),
        )
        for name in COMPARISON_METRICS
    ]

    comparable_metrics = [m for m in metrics if m.left is not None and m.right is not None]
    if not comparable_metrics:
        warnings.append("no common metrics available on both sides")
    elif left_available != right_available:
        warnings.append("metric availability differs between sides")

    if reasons:
        status = ComparisonStatus.NOT_COMPARABLE.value
    elif not comparable_metrics:
        status = ComparisonStatus.INSUFFICIENT_EVIDENCE.value
    elif warnings:
        status = ComparisonStatus.COMPARABLE_WITH_WARNINGS.value
    else:
        status = ComparisonStatus.COMPARABLE.value

    return ComparisonResult(
        status=status,
        kind=kind,
        left_identity=left_identity,
        right_identity=right_identity,
        controlled_differences=differences,
        warnings=warnings,
        reasons=reasons,
        metrics=metrics,
    )


__all__ = [
    "COMPARISON_METRICS",
    "ComparisonError",
    "ComparisonResult",
    "MetricComparison",
    "compare_records",
]
