"""Normalized result models, units, identity and timestamp helpers.

The results subsystem stores normalized records as plain dictionaries with
stable field names. This module defines the canonical field order per table,
the normalized metric units, timestamp handling and content fingerprinting.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

# ---------------------------------------------------------------------------
# Schema and units
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 2
"""Current SQLite schema version.

A database whose recorded version is greater than this value is rejected
without modification.
"""

DEFAULT_DB_PATH = "results/benchkit.sqlite3"

# Normalized metric units. All numeric metrics in the database and every
# exporter use these units explicitly.
UNIT_TOKENS_PER_SECOND = "tokens/s"
UNIT_MILLISECONDS = "ms"
UNIT_SECONDS = "s"
UNIT_BYTES = "bytes"
UNIT_WATTS = "watts"
UNIT_JOULES = "joules"

# Metric comparison direction: higher-is-better or lower-is-better.
HIGHER_IS_BETTER = "higher_is_better"
LOWER_IS_BETTER = "lower_is_better"

METRIC_DIRECTIONS: dict[str, str] = {
    "generation_throughput": HIGHER_IS_BETTER,
    "prompt_throughput": HIGHER_IS_BETTER,
    "effective_decode_tps": HIGHER_IS_BETTER,
    "ttft_ms": LOWER_IS_BETTER,
    "end_to_end_ms": LOWER_IS_BETTER,
    "duration_seconds": LOWER_IS_BETTER,
    "exact_match_accuracy": HIGHER_IS_BETTER,
    "needle_retrieval_accuracy": HIGHER_IS_BETTER,
    "complete_retrieval_accuracy": HIGHER_IS_BETTER,
}

METRIC_UNITS: dict[str, str] = {
    "generation_throughput": UNIT_TOKENS_PER_SECOND,
    "prompt_throughput": UNIT_TOKENS_PER_SECOND,
    "effective_decode_tps": UNIT_TOKENS_PER_SECOND,
    "ttft_ms": UNIT_MILLISECONDS,
    "end_to_end_ms": UNIT_MILLISECONDS,
    "duration_seconds": UNIT_SECONDS,
    "exact_match_accuracy": "",
    "needle_retrieval_accuracy": "",
    "complete_retrieval_accuracy": "",
}

# Display labels for metrics in reports and charts.
METRIC_LABELS: dict[str, str] = {
    "generation_throughput": "Generation throughput",
    "prompt_throughput": "Prompt throughput",
    "effective_decode_tps": "Effective decode throughput",
    "ttft_ms": "Time to first token",
    "end_to_end_ms": "End-to-end latency",
    "duration_seconds": "Benchmark duration",
    "exact_match_accuracy": "Exact-match accuracy",
    "needle_retrieval_accuracy": "Needle-retrieval accuracy",
    "complete_retrieval_accuracy": "Complete-retrieval accuracy",
}


class ImportStatus(StrEnum):
    """Final status of a single import execution."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class ComparisonStatus(StrEnum):
    """Comparability classification for benchmark comparisons."""

    COMPARABLE = "COMPARABLE"
    COMPARABLE_WITH_WARNINGS = "COMPARABLE_WITH_WARNINGS"
    NOT_COMPARABLE = "NOT_COMPARABLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class EntityStatus(StrEnum):
    """Per-record import outcome."""

    INSERTED = "inserted"
    UPDATED = "updated"
    UNCHANGED = "unchanged"
    SKIPPED = "skipped"
    CONFLICT = "conflict"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Canonical JSON and fingerprints
# ---------------------------------------------------------------------------


def canonical_json(payload: Any) -> str:
    """Serialize a payload deterministically for hashing and comparison."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def sha256_hex(text: str) -> str:
    """Return the SHA-256 hex digest of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_fingerprint(payload: Any) -> str:
    """Compute a stable SHA-256 fingerprint for a structured payload."""
    return sha256_hex(canonical_json(payload))


# ---------------------------------------------------------------------------
# Numeric validation
# ---------------------------------------------------------------------------


def is_finite_number(value: Any) -> bool:
    """Return True for finite int/float values, False for bool/NaN/inf."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def validate_finite_numbers(payload: Any, *, where: str = "evidence") -> None:
    """Recursively reject NaN/infinity numeric values in a JSON payload.

    Python's json module accepts ``NaN`` and ``Infinity`` literals by default,
    so parsed evidence must be checked explicitly before storage. Booleans and
    other scalar types are preserved as-is.

    Raises:
        ValueError: When a non-finite numeric value is present.
    """
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{where}: field '{key}' is not a finite number")
            validate_finite_numbers(value, where=where)
    elif isinstance(payload, list):
        for value in payload:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{where}: list element is not a finite number")
            validate_finite_numbers(value, where=where)


def _reject_constant(value: str) -> Any:
    raise ValueError(f"Non-finite numeric constant not allowed: {value}")


def parse_json_text(text: str, *, where: str = "evidence") -> Any:
    """Parse JSON text, rejecting NaN/Infinity literals.

    Raises:
        ValueError: When the text is not valid JSON or contains non-finite
            numeric constants.
    """
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except ValueError:
        raise
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: invalid JSON: {exc}") from exc
    validate_finite_numbers(data, where=where)
    return data


# ---------------------------------------------------------------------------
# Timestamp handling
# ---------------------------------------------------------------------------


def normalize_timestamp(value: Any) -> tuple[str | None, bool]:
    """Normalize a timestamp to UTC when the timezone is known.

    Returns:
        Tuple of ``(normalized, tz_known)``.

        - ``normalized`` is the UTC ISO-8601 string when the timezone is
          known, otherwise ``None``.
        - ``tz_known`` is ``False`` when the value lacks timezone information
          or cannot be parsed, so the caller can report timezone uncertainty.

    The original value is always preserved separately in ``source_timestamps``.
    """
    if value is None or not isinstance(value, str):
        return None, False
    text = value.strip()
    if not text:
        return None, False
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None, False
    if parsed.tzinfo is None:
        # No timezone information: never assume UTC.
        return None, False
    return parsed.astimezone(UTC).isoformat(), True


def normalize_timestamps(
    fields: dict[str, Any],
) -> tuple[dict[str, str | None], bool]:
    """Normalize a mapping of timestamp fields.

    Returns ``(normalized, uncertain)`` where ``normalized`` maps each key to
    its UTC value (or ``None``) and ``uncertain`` is True when any field lacks
    timezone information.
    """
    normalized: dict[str, str | None] = {}
    uncertain = False
    for key, value in fields.items():
        norm, tz_known = normalize_timestamp(value)
        if not tz_known:
            uncertain = True
        normalized[key] = norm
    return normalized, uncertain


# ---------------------------------------------------------------------------
# Canonical column order
# ---------------------------------------------------------------------------

# Columns are kept in one place so the repository, exporters and reporters
# agree on field names and ordering. ``id`` is the internal primary key and is
# always first; it is excluded from exported payloads where noted.

RUNTIME_RUN_COLUMNS: tuple[str, ...] = (
    "id",
    "runtime_run_id",
    "source_identity",
    "runtime_status",
    "model_name",
    "model_path",
    "runtime_binary",
    "runtime_version",
    "effective_args",
    "startup_duration",
    "shutdown_duration",
    "cleanup_verification",
    "environment_reference",
    "source_timestamps",
    "normalized_started_at",
    "normalized_completed_at",
    "timezone_uncertainty",
    "source_fingerprint",
)

BENCHMARK_RUN_COLUMNS: tuple[str, ...] = (
    "id",
    "benchmark_run_id",
    "source_identity",
    "runtime_run_id",
    "suite",
    "mode",
    "status",
    "model_name",
    "model_fingerprint",
    "runtime_fingerprint",
    "configuration_fingerprint",
    "hardware",
    "backend",
    "effective_config",
    "benchmark_params",
    "requested_tokens",
    "repetition_count",
    "successful_count",
    "failed_count",
    "generation_throughput",
    "prompt_throughput",
    "effective_decode_tps",
    "ttft_ms",
    "end_to_end_ms",
    "duration_seconds",
    "mean_generated_tokens",
    "total_generated_tokens",
    "cleanup_verification",
    "native_metrics",
    "metric_availability",
    "source_timestamps",
    "normalized_started_at",
    "normalized_completed_at",
    "timezone_uncertainty",
    "source_fingerprint",
)

BENCHMARK_SAMPLE_COLUMNS: tuple[str, ...] = (
    "id",
    "benchmark_id",
    "sample_id",
    "phase",
    "sequence",
    "status",
    "prompt_tokens",
    "generated_tokens",
    "requested_generation_tokens",
    "native_throughput",
    "calculated_throughput",
    "ttft_ms",
    "end_to_end_ms",
    "stop_reason",
    "cache_information",
    "error",
    "evidence_references",
)

MATRIX_RUN_COLUMNS: tuple[str, ...] = (
    "id",
    "matrix_run_id",
    "matrix_name",
    "definition_fingerprint",
    "baseline_fingerprint",
    "execution_state",
    "config_counts",
    "created_at",
    "updated_at",
    "completed_at",
    "normalized_created_at",
    "normalized_updated_at",
    "normalized_completed_at",
    "timezone_uncertainty",
    "source_identity",
    "source_fingerprint",
)

MATRIX_CONFIGURATION_COLUMNS: tuple[str, ...] = (
    "id",
    "matrix_id",
    "configuration_id",
    "execution_index",
    "effective_config",
    "overrides",
    "state",
    "attempt_count",
    "benchmark_run_id",
    "runtime_run_id",
    "cleanup_verified",
    "generation_throughput",
    "prompt_throughput",
    "ttft_ms",
    "end_to_end_ms",
    "duration_seconds",
    "generated_tokens",
    "metrics_provenance",
    "metric_availability",
    "started_at",
    "completed_at",
    "normalized_started_at",
    "normalized_completed_at",
    "timezone_uncertainty",
)

MATRIX_ATTEMPT_COLUMNS: tuple[str, ...] = (
    "id",
    "configuration_id",
    "attempt_number",
    "state",
    "benchmark_run_id",
    "runtime_run_id",
    "started_at",
    "completed_at",
    "normalized_started_at",
    "normalized_completed_at",
    "timezone_uncertainty",
    "error",
    "error_classification",
    "cleanup_verified",
    "evidence_references",
)

EVIDENCE_REFERENCE_COLUMNS: tuple[str, ...] = (
    "id",
    "entity_type",
    "entity_identity",
    "role",
    "source_root_id",
    "relative_path",
    "source_fingerprint",
    "availability",
)

IMPORT_HISTORY_COLUMNS: tuple[str, ...] = (
    "id",
    "import_execution_id",
    "source_directory",
    "start_timestamp",
    "completion_timestamp",
    "discovered_count",
    "inserted_count",
    "updated_count",
    "unchanged_count",
    "skipped_count",
    "conflict_count",
    "failed_count",
    "final_status",
)

CONTEXT_RUN_COLUMNS: tuple[str, ...] = (
    "id",
    "context_run_id",
    "source_identity",
    "runtime_run_id",
    "mode",
    "status",
    "model_name",
    "dataset_fingerprint",
    "generator_version",
    "dataset_seed",
    "planned_cases",
    "attempted_cases",
    "success_cases",
    "skipped_cases",
    "failed_cases",
    "evaluated_cases",
    "context_overflow_count",
    "exact_match_accuracy",
    "needle_retrieval_accuracy",
    "complete_retrieval_accuracy",
    "execution_success_rate",
    "context_config",
    "source_timestamps",
    "normalized_started_at",
    "normalized_completed_at",
    "timezone_uncertainty",
    "source_fingerprint",
)

CONTEXT_CASE_COLUMNS: tuple[str, ...] = (
    "id",
    "context_id",
    "case_id",
    "execution_id",
    "target_prompt_tokens",
    "needle_position",
    "retrieval_mode",
    "repetition",
    "state",
    "requested_prompt_tokens",
    "actual_prompt_tokens",
    "prompt_token_delta",
    "tokenizer_available",
    "exact_tokenization",
    "configured_context",
    "effective_context_capacity",
    "context_budget_ok",
    "skip_reason",
    "actual_normalized_position",
    "placement_deviation",
    "position_verification",
    "needle_correct",
    "needle_expected",
    "complete",
    "exact_match",
    "truncation_status",
    "evaluation",
    "error",
    "error_classification",
    "evidence_references",
)

# Columns whose stored value is a JSON-encoded payload. Used to decode rows
# back into structured values for query output and exporters.
JSON_COLUMNS: frozenset[str] = frozenset(
    {
        "effective_args",
        "cleanup_verification",
        "source_timestamps",
        "model_fingerprint",
        "runtime_fingerprint",
        "hardware",
        "effective_config",
        "benchmark_params",
        "native_metrics",
        "metric_availability",
        "native_throughput",
        "calculated_throughput",
        "cache_information",
        "evidence_references",
        "config_counts",
        "overrides",
        "metrics_provenance",
        "context_config",
        "evaluation",
    }
)


def decode_record(record: dict[str, Any]) -> dict[str, Any]:
    """Decode JSON-encoded columns in a database row into structured values."""
    decoded = dict(record)
    for key, value in list(decoded.items()):
        if key in JSON_COLUMNS and isinstance(value, str):
            try:
                decoded[key] = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                # Preserve the raw value when it is not valid JSON.
                decoded[key] = value
    return decoded


# Human-readable entity kinds used by evidence_references.entity_type.
ENTITY_KIND_RUNTIME = "runtime_run"
ENTITY_KIND_BENCHMARK = "benchmark_run"
ENTITY_KIND_SAMPLE = "benchmark_sample"
ENTITY_KIND_MATRIX = "matrix_run"
ENTITY_KIND_MATRIX_CONFIG = "matrix_configuration"
ENTITY_KIND_MATRIX_ATTEMPT = "matrix_attempt"
ENTITY_KIND_CONTEXT = "context_run"
ENTITY_KIND_CONTEXT_CASE = "context_case"


def public_columns(columns: tuple[str, ...]) -> tuple[str, ...]:
    """Return the exported column names, dropping the internal primary key."""
    return tuple(c for c in columns if c != "id")


__all__ = [
    "BENCHMARK_RUN_COLUMNS",
    "BENCHMARK_SAMPLE_COLUMNS",
    "CONTEXT_CASE_COLUMNS",
    "CONTEXT_RUN_COLUMNS",
    "DEFAULT_DB_PATH",
    "ENTITY_KIND_BENCHMARK",
    "ENTITY_KIND_CONTEXT",
    "ENTITY_KIND_CONTEXT_CASE",
    "ENTITY_KIND_MATRIX",
    "ENTITY_KIND_MATRIX_ATTEMPT",
    "ENTITY_KIND_MATRIX_CONFIG",
    "ENTITY_KIND_RUNTIME",
    "ENTITY_KIND_SAMPLE",
    "EVIDENCE_REFERENCE_COLUMNS",
    "HIGHER_IS_BETTER",
    "IMPORT_HISTORY_COLUMNS",
    "JSON_COLUMNS",
    "LOWER_IS_BETTER",
    "MATRIX_ATTEMPT_COLUMNS",
    "MATRIX_CONFIGURATION_COLUMNS",
    "MATRIX_RUN_COLUMNS",
    "METRIC_DIRECTIONS",
    "METRIC_LABELS",
    "METRIC_UNITS",
    "RUNTIME_RUN_COLUMNS",
    "SCHEMA_VERSION",
    "UNIT_BYTES",
    "UNIT_JOULES",
    "UNIT_MILLISECONDS",
    "UNIT_SECONDS",
    "UNIT_TOKENS_PER_SECOND",
    "UNIT_WATTS",
    "ComparisonStatus",
    "EntityStatus",
    "ImportStatus",
    "canonical_json",
    "content_fingerprint",
    "decode_record",
    "is_finite_number",
    "normalize_timestamp",
    "normalize_timestamps",
    "parse_json_text",
    "public_columns",
    "sha256_hex",
    "validate_finite_numbers",
]
