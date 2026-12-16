"""Matrix configuration and result models."""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator, model_validator


class ExecutionState(StrEnum):
    """Execution state of a single matrix configuration."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"
    SKIPPED = "SKIPPED"


class MatrixState(StrEnum):
    """Overall matrix execution state."""

    CREATED = "CREATED"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"


class MatrixStrategy(StrEnum):
    """Matrix generation strategy."""

    CARTESIAN = "cartesian"
    EXPLICIT = "explicit"


class MatrixConfigError(Exception):
    """Base exception for matrix configuration errors."""


class MatrixGeneratorError(Exception):
    """Base exception for matrix generation errors."""


class MatrixRunnerError(Exception):
    """Base exception for matrix runner errors."""


class MatrixCheckpointError(Exception):
    """Base exception for matrix checkpoint errors."""


# Parameter names that may be varied by a matrix.
PARAMETER_NAMES: tuple[str, ...] = (
    "context",
    "batch",
    "ubatch",
    "threads",
    "gpu_layers",
    "parallel",
    "flash_attn",
    "cache_type_k",
    "cache_type_v",
    "moe_cache_mib",
    "moe_cache_cpu_share",
    "cpu_moe",
    "extra_args",
)

# Parameters that must be varied together (shared KV cache types).
GROUPED_PARAMETERS: tuple[tuple[str, str], ...] = (("cache_type_k", "cache_type_v"),)


class MatrixConfigParameters(BaseModel):
    """Matrix parameter dimensions.

    Each field holds the list of values to test for one parameter dimension.
    Unset dimensions are inherited unchanged from the baseline configuration.
    """

    model_config = {"extra": "forbid"}

    context: list[int] | None = Field(default=None, description="Context sizes to test")
    batch: list[int] | None = Field(default=None, description="Batch sizes to test")
    ubatch: list[int] | None = Field(default=None, description="Micro-batch sizes to test")
    threads: list[int] | None = Field(default=None, description="Thread counts to test")
    gpu_layers: list[int] | None = Field(default=None, description="GPU layer counts to test")
    parallel: list[int] | None = Field(default=None, description="Parallel sequence counts to test")
    flash_attn: list[str] | None = Field(default=None, description="Flash attention modes to test")
    cache_type_k: list[str] | None = Field(default=None, description="K cache types to test")
    cache_type_v: list[str] | None = Field(default=None, description="V cache types to test")
    moe_cache_mib: list[int] | None = Field(
        default=None, description="MoE cache sizes (MiB) to test"
    )
    moe_cache_cpu_share: list[float] | None = Field(
        default=None, description="MoE cache CPU shares to test"
    )
    cpu_moe: list[bool] | None = Field(default=None, description="CPU MoE offload toggles to test")
    extra_args: list[list[str]] | None = Field(
        default=None, description="Extra argument lists to test"
    )

    @field_validator("*")
    @classmethod
    def validate_non_empty_list(cls, v: Any, info) -> Any:
        """Reject empty parameter lists."""
        if isinstance(v, list) and not v:
            raise ValueError(f"Parameter list '{info.field_name}' cannot be empty")
        return v

    @field_validator("context", "batch", "ubatch", "threads", "parallel")
    @classmethod
    def validate_positive_ints(cls, v: list[int] | None) -> list[int] | None:
        """Reject non-positive integer parameter values."""
        if v is not None:
            for value in v:
                if value <= 0:
                    raise ValueError("parameter values must be positive")
        return v

    @field_validator("gpu_layers", "moe_cache_mib")
    @classmethod
    def validate_non_negative_ints(cls, v: list[int] | None) -> list[int] | None:
        """Reject negative integer parameter values."""
        if v is not None:
            for value in v:
                if value < 0:
                    raise ValueError("parameter values must be non-negative")
        return v

    @field_validator("moe_cache_cpu_share")
    @classmethod
    def validate_share_range(cls, v: list[float] | None) -> list[float] | None:
        """Reject shares outside the 0..1 range."""
        if v is not None:
            for value in v:
                if not 0.0 <= value <= 1.0:
                    raise ValueError("moe_cache_cpu_share must be between 0.0 and 1.0")
        return v

    @field_validator("flash_attn")
    @classmethod
    def validate_flash_attn_values(cls, v: list[str] | None) -> list[str] | None:
        """Reject unsupported flash attention modes."""
        valid = {"on", "off", "auto"}
        if v is not None:
            for value in v:
                if value not in valid:
                    raise ValueError(f"flash_attn must be one of: {sorted(valid)}")
        return v

    @field_validator("cache_type_k", "cache_type_v")
    @classmethod
    def validate_cache_types(cls, v: list[str] | None) -> list[str] | None:
        """Reject empty cache types."""
        if v is not None:
            for value in v:
                if not value:
                    raise ValueError("cache type cannot be empty")
        return v

    def defined_dimensions(self) -> dict[str, list[Any]]:
        """Return defined dimensions in canonical order."""
        result: dict[str, list[Any]] = {}
        for name in PARAMETER_NAMES:
            values = getattr(self, name, None)
            if values is not None:
                result[name] = values
        return result

    def grouped_dimensions(self) -> dict[str, list[dict[str, Any]]]:
        """Return grouped override dimensions.

        Grouped dimensions vary several parameters together and therefore
        contribute exactly one value to the Cartesian product.
        """
        grouped: dict[str, list[dict[str, Any]]] = {}
        for name in PARAMETER_NAMES:
            values = getattr(self, name, None)
            if values is None:
                continue
            for member, partner in GROUPED_PARAMETERS:
                if member == name:
                    grouped[f"{member}+{partner}"] = [{name: value} for value in values]
                    break
        return grouped


class MatrixExecutionConfig(BaseModel):
    """Matrix execution behaviour."""

    model_config = {"extra": "forbid"}

    max_combinations: int = Field(
        default=128, ge=1, description="Maximum number of generated configurations"
    )
    continue_on_failure: bool = Field(
        default=True, description="Continue execution after a configuration fails"
    )
    cooldown_seconds: float = Field(
        default=5.0, ge=0, description="Cooldown between configurations in seconds"
    )
    resume: bool = Field(default=True, description="Allow resuming from checkpoints")

    @field_validator("cooldown_seconds")
    @classmethod
    def validate_cooldown_finite(cls, v: float) -> float:
        """Reject non-finite cooldown values."""
        if v in {float("inf"), float("-inf")} or v != v:  # ruff: ignore[comparison-with-itself]
            raise ValueError("cooldown_seconds must be a finite number")
        return v


class MatrixConfig(BaseModel):
    """Matrix section of a benchkit YAML configuration."""

    model_config = {"extra": "forbid"}

    name: str = Field(min_length=1, description="Matrix name")
    strategy: MatrixStrategy = Field(
        default=MatrixStrategy.CARTESIAN, description="Generation strategy"
    )
    parameters: MatrixConfigParameters = Field(description="Parameter dimensions")
    execution: MatrixExecutionConfig = Field(
        default_factory=MatrixExecutionConfig, description="Execution behaviour"
    )
    exclude: list[dict[str, Any]] = Field(default_factory=list, description="Exclusion rules")
    include: list[dict[str, Any]] = Field(
        default_factory=list, description="Explicit configuration list"
    )

    @field_validator("strategy", mode="before")
    @classmethod
    def validate_strategy(cls, v: Any) -> Any:
        """Reject unsupported strategies."""
        if isinstance(v, str) and v not in {s.value for s in MatrixStrategy}:
            raise ValueError(
                f"Unsupported matrix strategy '{v}'. Supported: "
                f"{sorted(s.value for s in MatrixStrategy)}"
            )
        return v

    @field_validator("exclude", "include")
    @classmethod
    def validate_rule_shape(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Reject malformed filter rules and unknown parameter names."""
        for rule in v:
            if not isinstance(rule, dict):
                raise TypeError("Filter rules must be mappings")
            if not rule:
                raise ValueError("Filter rules must not be empty")
            for key in rule:
                if key not in PARAMETER_NAMES:
                    raise ValueError(
                        f"Unknown matrix parameter '{key}'. "
                        f"Known parameters: {sorted(PARAMETER_NAMES)}"
                    )
        return v

    @model_validator(mode="after")
    def validate_definition(self) -> "MatrixConfig":
        """Reject ambiguous or empty matrix definitions."""
        dimensions = self.parameters.defined_dimensions()

        if self.strategy == MatrixStrategy.CARTESIAN:
            if not dimensions:
                raise ValueError("Cartesian matrix requires at least one parameter dimension")
            if self.include:
                raise ValueError("'include' is only supported with the 'explicit' strategy")
        else:
            if dimensions:
                raise ValueError("'parameters' is only supported with the 'cartesian' strategy")
            if not self.include:
                raise ValueError("Explicit matrix requires at least one 'include' entry")

        # Grouped parameter pairs must not be mixed with individual dimensions.
        for first, second in GROUPED_PARAMETERS:
            if first in dimensions and second in dimensions:
                raise ValueError(
                    f"Parameters '{first}' and '{second}' must be varied together "
                    "using grouped overrides, not as separate dimensions"
                )

        return self


@dataclass
class EffectiveParameterOverride:
    """Parameter overrides applied on top of the baseline configuration."""

    context: int | None = None
    batch: int | None = None
    ubatch: int | None = None
    threads: int | None = None
    gpu_layers: int | None = None
    parallel: int | None = None
    flash_attn: str | None = None
    cache_type_k: str | None = None
    cache_type_v: str | None = None
    moe_cache_mib: int | None = None
    moe_cache_cpu_share: float | None = None
    cpu_moe: bool | None = None
    extra_args: list[str] | None = None

    def active_items(self) -> list[tuple[str, Any]]:
        """Return active overrides in canonical parameter order."""
        items: list[tuple[str, Any]] = []
        for name in PARAMETER_NAMES:
            value = getattr(self, name, None)
            if value is not None:
                items.append((name, value))
        return items

    def to_dict(self) -> dict[str, Any]:
        """Return overrides as a plain dictionary."""
        return dict(self.active_items())

    def matches(self, rule: dict[str, Any]) -> bool:
        """Check whether this override matches an exclusion rule.

        A rule matches when every field it specifies equals the override value.
        Fields absent from the override never match.
        """
        for key, expected in rule.items():
            actual = getattr(self, key, None)
            if actual is None:
                return False
            if actual != expected:
                return False
        return True


@dataclass
class ConfigurationID:
    """Stable configuration identifier."""

    hash: str

    def to_dict(self) -> dict[str, str]:
        """Serialize for JSON."""
        return {"hash": self.hash}

    def short(self, length: int = 12) -> str:
        """Return a shortened identifier for display."""
        return self.hash[:length]


@dataclass
class Configuration:
    """Single configuration within a matrix execution plan."""

    id: ConfigurationID
    override: EffectiveParameterOverride
    index: int = 0
    state: ExecutionState = ExecutionState.PENDING
    attempt: int = 0
    benchmark_run_id: str | None = None
    runtime_run_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    duration_seconds: float | None = None
    generation_throughput: float | None = None
    prompt_throughput: float | None = None
    ttft_ms: float | None = None
    end_to_end_ms: float | None = None
    generated_tokens: int | None = None
    error: str | None = None
    error_classification: str | None = None
    cleanup_verified: bool | None = None
    monitoring_evidence_paths: dict[str, str] = field(default_factory=dict)
    evidence_paths: dict[str, str] = field(default_factory=dict)
    metrics_reason: str | None = None

    #: Result fields persisted in the checkpoint and restored on resume.
    #: Identity fields (id, overrides, index) are excluded: they are recomputed
    #: deterministically when the plan is regenerated.
    RESULT_FIELDS: ClassVar[tuple[str, ...]] = (
        "started_at",
        "completed_at",
        "duration_seconds",
        "generation_throughput",
        "prompt_throughput",
        "ttft_ms",
        "end_to_end_ms",
        "generated_tokens",
        "error_classification",
        "metrics_reason",
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON."""
        return {
            "id": self.id.to_dict(),
            "index": self.index,
            "state": self.state.value,
            "attempt": self.attempt,
            "overrides": self.override.to_dict(),
            "benchmark_run_id": self.benchmark_run_id,
            "runtime_run_id": self.runtime_run_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_seconds": self.duration_seconds,
            "generation_throughput": self.generation_throughput,
            "prompt_throughput": self.prompt_throughput,
            "ttft_ms": self.ttft_ms,
            "end_to_end_ms": self.end_to_end_ms,
            "generated_tokens": self.generated_tokens,
            "error": self.error,
            "error_classification": self.error_classification,
            "cleanup_verified": self.cleanup_verified,
            "monitoring_evidence_paths": self.monitoring_evidence_paths,
            "evidence_paths": self.evidence_paths,
            "metrics_reason": self.metrics_reason,
        }

    def result_record(self) -> dict[str, Any]:
        """Return the persisted execution-result fields for checkpointing."""
        data = self.to_dict()
        return {key: data[key] for key in self.RESULT_FIELDS}

    def restore_result_record(self, record: dict[str, Any]) -> None:
        """Restore persisted execution-result fields onto this configuration."""
        for key in self.RESULT_FIELDS:
            if key in record:
                setattr(self, key, record[key])


@dataclass
class MatrixPlan:
    """Effective execution plan for a matrix run."""

    schema_version: str = "1.0"
    matrix_run_id: str = ""
    matrix_name: str = ""
    strategy: str = MatrixStrategy.CARTESIAN.value
    baseline_fingerprint: str = ""
    definition_fingerprint: str = ""
    total_generated: int = 0
    total: int = 0
    excluded: int = 0
    duplicate: int = 0
    invalid: int = 0
    executable: int = 0
    configurations: list[Configuration] = field(default_factory=list)
    execution_order: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    completed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON."""
        return {
            "schema_version": self.schema_version,
            "matrix_run_id": self.matrix_run_id,
            "matrix_name": self.matrix_name,
            "strategy": self.strategy,
            "baseline_fingerprint": self.baseline_fingerprint,
            "definition_fingerprint": self.definition_fingerprint,
            "counts": {
                "total_generated": self.total_generated,
                "total": self.total,
                "excluded": self.excluded,
                "duplicate": self.duplicate,
                "invalid": self.invalid,
                "executable": self.executable,
            },
            "configurations": [c.to_dict() for c in self.configurations],
            "execution_order": self.execution_order,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


def canonical_json(payload: Any) -> str:
    """Serialize a payload deterministically for hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_fingerprint(payload: Any) -> str:
    """Compute a stable SHA-256 fingerprint for a payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 form."""
    return datetime.now(UTC).isoformat()
