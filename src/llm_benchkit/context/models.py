"""Context benchmark configuration, mode defaults and result models."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from llm_benchkit.benchmark.models import BenchmarkMode, BenchmarkSample

# ---------------------------------------------------------------------------
# Deterministic fingerprinting (stable across process restarts).
# ---------------------------------------------------------------------------


def canonical_json(payload: Any) -> str:
    """Serialize a payload deterministically for hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def stable_fingerprint(payload: Any) -> str:
    """Compute a stable SHA-256 fingerprint for a structured payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RetrievalMode(StrEnum):
    """Retrieval task mode."""

    SINGLE = "single"
    MULTI = "multi"


class ContextRunStatus(StrEnum):
    """Overall context benchmark run status."""

    SUCCESS = "SUCCESS"
    RUNTIME_FAILED = "RUNTIME_FAILED"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    EVIDENCE_FAILED = "EVIDENCE_FAILED"
    INTERRUPTED = "INTERRUPTED"
    NO_CASES = "NO_CASES"


class CaseState(StrEnum):
    """Execution state of a single context case."""

    PLANNED = "planned"
    ATTEMPTED = "attempted"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    TIMEOUT = "timeout"
    ERROR = "error"
    INTERRUPTED = "interrupted"


class TruncationStatus(StrEnum):
    """Truncation classification vocabulary."""

    NONE = "none"
    GENERATION_LIMIT = "generation_limit"
    PROMPT_TRUNCATED = "prompt_truncated"
    PROMPT_EXCEEDS_CONTEXT = "prompt_exceeds_context"
    CONTEXT_SHIFT = "context_shift"
    UNKNOWN = "unknown"


class PositionVerification(StrEnum):
    """Availability state for needle position verification."""

    EXACT = "exact"
    DERIVED = "derived"
    UNAVAILABLE = "unavailable"


DATASET_GENERATOR_VERSION = "1.0"
EVALUATION_VERSION = "1.0"
NORMALIZATION_POLICY = "strip_surrounding_whitespace"

# ---------------------------------------------------------------------------
# Configuration model
# ---------------------------------------------------------------------------


class ContextConfig(BaseModel):
    """Context benchmark configuration section.

    The sampling and request parameters (``max_tokens``, ``temperature``,
    ``seed``, ``cache_prompt``, ``ignore_eos``, ``request_timeout``) live in
    the parent ``benchmark`` section and are shared with the performance
    benchmark. This model carries only the context-specific workload shape.
    """

    model_config = {"extra": "forbid"}

    target_prompt_tokens: list[int] = Field(
        default_factory=lambda: [2048, 4096], description="Requested prompt token targets"
    )
    needle_positions: list[float] = Field(
        default_factory=lambda: [0.10, 0.90],
        description="Normalized needle positions within the prompt",
    )
    retrieval_modes: list[RetrievalMode] = Field(
        default_factory=lambda: [RetrievalMode.SINGLE], description="Retrieval modes"
    )
    multi_needle_count: int = Field(
        default=3, ge=2, description="Number of needles for multi-needle retrieval"
    )
    repetitions: int = Field(default=1, ge=1, description="Repetitions per logical case")
    dataset_seed: int = Field(default=42, ge=0, description="Deterministic dataset seed")
    token_tolerance: int = Field(
        default=32, ge=0, description="Token fitting tolerance around the target"
    )
    context_safety_margin: int = Field(
        default=64, ge=0, description="Reserved context safety margin in tokens"
    )
    max_cases: int = Field(default=100, ge=1, description="Bounded total case count")

    @field_validator("target_prompt_tokens")
    @classmethod
    def validate_targets(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("target_prompt_tokens cannot be empty")
        for value in v:
            if value <= 0:
                raise ValueError("target_prompt_tokens must be positive")
        return v

    @field_validator("needle_positions")
    @classmethod
    def validate_positions(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("needle_positions cannot be empty")
        for value in v:
            if not math.isfinite(value):
                raise ValueError("needle_positions must be finite")
            if not 0.0 < value < 1.0:
                raise ValueError("needle_positions must be within the open range (0, 1)")
        return v

    @field_validator("retrieval_modes")
    @classmethod
    def validate_modes(cls, v: list[RetrievalMode]) -> list[RetrievalMode]:
        if not v:
            raise ValueError("retrieval_modes cannot be empty")
        return v

    @field_validator("dataset_seed", "token_tolerance", "context_safety_margin")
    @classmethod
    def validate_non_negative_int(cls, v: int, info: Any) -> int:
        if v < 0:
            raise ValueError(f"{info.field_name} must be non-negative")
        return v

    @model_validator(mode="after")
    def deduplicate_targets(self) -> "ContextConfig":
        seen: list[int] = []
        for value in self.target_prompt_tokens:
            if value not in seen:
                seen.append(value)
        self.target_prompt_tokens = seen
        return self

    @model_validator(mode="after")
    def validate_multi_needle_count(self) -> "ContextConfig":
        if RetrievalMode.MULTI in self.retrieval_modes and self.multi_needle_count < 2:
            raise ValueError(
                "multi_needle_count must be at least 2 when multi-needle retrieval is enabled"
            )
        return self


# ---------------------------------------------------------------------------
# Mode defaults
# ---------------------------------------------------------------------------

_CONTEXT_COMMON_DEFAULTS: dict[str, Any] = {
    "multi_needle_count": 3,
    "repetitions": 1,
    "dataset_seed": 42,
    "token_tolerance": 32,
    "context_safety_margin": 64,
    "max_cases": 100,
}

CONTEXT_MODE_DEFAULTS: dict[BenchmarkMode, dict[str, Any]] = {
    BenchmarkMode.QUICK: {
        "target_prompt_tokens": [2048, 4096],
        "needle_positions": [0.10, 0.90],
        "retrieval_modes": [RetrievalMode.SINGLE],
        "multi_needle_count": 3,
        "repetitions": 1,
        "max_cases": 100,
    },
    BenchmarkMode.STANDARD: {
        "target_prompt_tokens": [2048, 4096, 8192],
        "needle_positions": [0.10, 0.50, 0.90],
        "retrieval_modes": [RetrievalMode.SINGLE, RetrievalMode.MULTI],
        "multi_needle_count": 3,
        "repetitions": 2,
        "max_cases": 100,
    },
    BenchmarkMode.FULL: {
        "target_prompt_tokens": [2048, 4096, 8192, 16384, 32768],
        "needle_positions": [0.05, 0.25, 0.50, 0.75, 0.95],
        "retrieval_modes": [RetrievalMode.SINGLE, RetrievalMode.MULTI],
        "multi_needle_count": 3,
        "repetitions": 3,
        "max_cases": 1000,
    },
}

_CONTEXT_FIELDS: tuple[str, ...] = (
    "target_prompt_tokens",
    "needle_positions",
    "retrieval_modes",
    "multi_needle_count",
    "repetitions",
    "dataset_seed",
    "token_tolerance",
    "context_safety_margin",
    "max_cases",
)


def resolve_context_config(
    raw: dict[str, Any] | None,
    mode: BenchmarkMode,
    cli_overrides: dict[str, Any] | None = None,
) -> ContextConfig:
    """Resolve a validated context configuration with deterministic precedence.

    Precedence (highest to lowest):
    1. CLI overrides (explicit)
    2. Explicit YAML ``context`` values
    3. Selected mode defaults
    4. Built-in common defaults
    """
    raw = raw or {}
    cli_overrides = cli_overrides or {}

    result: dict[str, Any] = dict(_CONTEXT_COMMON_DEFAULTS)
    if mode in CONTEXT_MODE_DEFAULTS:
        result.update(CONTEXT_MODE_DEFAULTS[mode])

    for key in _CONTEXT_FIELDS:
        if key in raw and raw[key] is not None:
            result[key] = raw[key]

    for key, value in cli_overrides.items():
        if value is not None:
            result[key] = value

    return ContextConfig(**result)


def case_count_for(config: ContextConfig) -> int:
    """Return the number of logical cases produced by a resolved config."""
    return (
        len(config.target_prompt_tokens)
        * len(config.needle_positions)
        * len(config.retrieval_modes)
        * config.repetitions
    )


# ---------------------------------------------------------------------------
# Dataset and case models
# ---------------------------------------------------------------------------


@dataclass
class Needle:
    """A single target record inserted into the filler context."""

    project: str
    identifier: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContextCase:
    """A single logical retrieval case."""

    case_id: str
    target_prompt_tokens: int
    needle_position: float
    retrieval_mode: RetrievalMode
    repetition: int
    needles: list[Needle]
    question: str
    expected: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "target_prompt_tokens": self.target_prompt_tokens,
            "needle_position": self.needle_position,
            "retrieval_mode": self.retrieval_mode.value,
            "repetition": self.repetition,
            "needles": [n.to_dict() for n in self.needles],
            "question": self.question,
            "expected": self.expected,
        }


@dataclass
class TruncationResult:
    """Truncation classification for a single inference."""

    status: TruncationStatus = TruncationStatus.UNKNOWN
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status.value, "evidence": self.evidence}


@dataclass
class ContextCaseResult:
    """Execution result of a single context case."""

    case: ContextCase
    state: CaseState = CaseState.PLANNED
    execution_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    # Token budget.
    requested_prompt_tokens: int = 0
    estimated_prompt_tokens: int | None = None
    actual_prompt_tokens: int | None = None
    prompt_token_delta: int | None = None
    tokenizer_available: bool | None = None
    exact_tokenization: bool = False
    token_fitting_iterations: int = 0

    # Context capacity.
    configured_context: int | None = None
    effective_context_capacity: int | None = None
    reserved_response_tokens: int | None = None
    context_safety_margin: int | None = None
    context_budget_ok: bool | None = None
    skip_reason: str | None = None

    # Needle placement.
    requested_position: float = 0.0
    actual_start_token: int | None = None
    actual_end_token: int | None = None
    actual_normalized_position: float | None = None
    placement_deviation: float | None = None
    position_verification: PositionVerification = PositionVerification.UNAVAILABLE

    # Response and evaluation.
    raw_response: str | None = None
    normalized_response: str | None = None
    evaluation: dict[str, Any] | None = None
    evaluation_version: str = EVALUATION_VERSION
    normalization_policy: str = NORMALIZATION_POLICY

    # Performance metrics (reuses BENCH-002 sample model).
    sample: BenchmarkSample | None = None

    # Truncation and errors.
    truncation: TruncationResult | None = None
    error: str | None = None
    error_classification: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "execution_id": self.execution_id,
            "case_id": self.case.case_id,
            "target_prompt_tokens": self.case.target_prompt_tokens,
            "retrieval_mode": self.case.retrieval_mode.value,
            "repetition": self.case.repetition,
            "state": self.state.value,
            "requested_prompt_tokens": self.requested_prompt_tokens,
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "actual_prompt_tokens": self.actual_prompt_tokens,
            "prompt_token_delta": self.prompt_token_delta,
            "tokenizer_available": self.tokenizer_available,
            "exact_tokenization": self.exact_tokenization,
            "token_fitting_iterations": self.token_fitting_iterations,
            "configured_context": self.configured_context,
            "effective_context_capacity": self.effective_context_capacity,
            "reserved_response_tokens": self.reserved_response_tokens,
            "context_safety_margin": self.context_safety_margin,
            "context_budget_ok": self.context_budget_ok,
            "skip_reason": self.skip_reason,
            "requested_position": self.case.needle_position,
            "actual_start_token": self.actual_start_token,
            "actual_end_token": self.actual_end_token,
            "actual_normalized_position": self.actual_normalized_position,
            "placement_deviation": self.placement_deviation,
            "position_verification": self.position_verification.value,
            "raw_response": self.raw_response,
            "normalized_response": self.normalized_response,
            "evaluation": self.evaluation,
            "evaluation_version": self.evaluation_version,
            "normalization_policy": self.normalization_policy,
            "truncation": self.truncation.to_dict() if self.truncation else None,
            "error": self.error,
            "error_classification": self.error_classification,
        }
        if self.sample is not None:
            data["sample"] = self.sample.to_dict()
        return data


@dataclass
class ContextStatistics:
    """Aggregate statistics for a context benchmark run."""

    planned_cases: int = 0
    skipped_cases: int = 0
    attempted_cases: int = 0
    failed_cases: int = 0
    evaluated_cases: int = 0
    success_cases: int = 0
    context_overflow_count: int = 0

    # Accuracy numerators and denominators (explicit, never misleading).
    exact_match_numerator: int = 0
    exact_match_denominator: int = 0
    needle_correct: int = 0
    needle_expected: int = 0
    complete_correct: int = 0
    complete_denominator: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "planned_cases": self.planned_cases,
            "skipped_cases": self.skipped_cases,
            "attempted_cases": self.attempted_cases,
            "failed_cases": self.failed_cases,
            "evaluated_cases": self.evaluated_cases,
            "success_cases": self.success_cases,
            "context_overflow_count": self.context_overflow_count,
            "exact_match_accuracy": self.exact_match_accuracy,
            "needle_retrieval_accuracy": self.needle_retrieval_accuracy,
            "complete_retrieval_accuracy": self.complete_retrieval_accuracy,
            "execution_success_rate": self.execution_success_rate,
            "exact_match_numerator": self.exact_match_numerator,
            "exact_match_denominator": self.exact_match_denominator,
            "needle_correct": self.needle_correct,
            "needle_expected": self.needle_expected,
            "complete_correct": self.complete_correct,
            "complete_denominator": self.complete_denominator,
        }

    @property
    def exact_match_accuracy(self) -> float | None:
        if self.exact_match_denominator == 0:
            return None
        return self.exact_match_numerator / self.exact_match_denominator

    @property
    def needle_retrieval_accuracy(self) -> float | None:
        if self.needle_expected == 0:
            return None
        return self.needle_correct / self.needle_expected

    @property
    def complete_retrieval_accuracy(self) -> float | None:
        if self.complete_denominator == 0:
            return None
        return self.complete_correct / self.complete_denominator

    @property
    def execution_success_rate(self) -> float | None:
        if self.attempted_cases == 0:
            return None
        return self.success_cases / self.attempted_cases


@dataclass
class ContextResult:
    """Complete context benchmark execution result."""

    schema_version: str = "1.0"
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    suite: str = "context"
    mode: str = "standard"

    status: ContextRunStatus = ContextRunStatus.SUCCESS
    runtime_status: str | None = None
    runtime_run_id: str | None = None

    model: str = ""
    runtime_version: str | None = None

    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: str | None = None
    duration_seconds: float | None = None

    startup_seconds: float | None = None
    shutdown_seconds: float | None = None

    dataset: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)

    cases: list[ContextCaseResult] = field(default_factory=list)
    statistics: ContextStatistics | None = None

    cleanup_verification: dict[str, Any] | None = None
    evidence_paths: dict[str, str] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "suite": self.suite,
            "mode": self.mode,
            "status": self.status.value,
            "runtime_status": self.runtime_status,
            "runtime_run_id": self.runtime_run_id,
            "model": self.model,
            "runtime_version": self.runtime_version,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "duration_seconds": self.duration_seconds,
            "startup_seconds": self.startup_seconds,
            "shutdown_seconds": self.shutdown_seconds,
            "dataset": self.dataset,
            "config": self.config,
            "cleanup_verification": self.cleanup_verification,
            "evidence_paths": self.evidence_paths,
            "error": self.error,
        }
        if self.statistics is not None:
            data["statistics"] = self.statistics.to_dict()
        data["cases"] = [c.to_dict() for c in self.cases]
        return data


__all__ = [
    "CaseState",
    "ContextCase",
    "ContextCaseResult",
    "ContextConfig",
    "ContextResult",
    "ContextRunStatus",
    "ContextStatistics",
    "CONTEXT_MODE_DEFAULTS",
    "DATASET_GENERATOR_VERSION",
    "EVALUATION_VERSION",
    "NORMALIZATION_POLICY",
    "Needle",
    "PositionVerification",
    "RetrievalMode",
    "TruncationResult",
    "TruncationStatus",
    "canonical_json",
    "case_count_for",
    "resolve_context_config",
    "stable_fingerprint",
]
