"""Query filters, sort allowlists and pagination helpers.

Filters are split into two groups:

- SQL filters map a query key onto a real column and are applied with
  parameterized ``WHERE`` clauses.
- Python filters inspect JSON-decoded structures (effective configuration,
  hardware, fingerprints) and are applied after the base row set is fetched.

Sorting and pagination are deterministic and applied in Python over the full
result set. This keeps the result set small (dozens of runs) while avoiding
any dependence on SQLite JSON extensions.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from llm_benchkit.results.models import decode_record

# ---------------------------------------------------------------------------
# Filter allowlists
# ---------------------------------------------------------------------------

# filter key -> (sql column, applicable kinds)
SQL_FILTERS: dict[str, tuple[str, frozenset[str]]] = {
    "model": ("model_name", frozenset({"runtime", "benchmark", "context"})),
    "runtime_version": ("runtime_version", frozenset({"runtime"})),
    "state": (
        "status",
        frozenset(
            {
                "runtime",
                "benchmark",
                "matrix",
                "matrix_config",
                "matrix_attempt",
                "context",
                "context_case",
            }
        ),
    ),
    "suite": ("suite", frozenset({"benchmark"})),
    "mode": ("mode", frozenset({"benchmark", "context"})),
    "backend": ("backend", frozenset({"benchmark"})),
    "runtime_run_id": ("runtime_run_id", frozenset({"benchmark", "matrix_config", "context"})),
    "benchmark_run_id": (
        "benchmark_run_id",
        frozenset({"benchmark", "matrix_config", "sample"}),
    ),
    "matrix_run_id": ("matrix_run_id", frozenset({"matrix"})),
    "matrix_name": ("matrix_name", frozenset({"matrix"})),
    "configuration_id": ("configuration_id", frozenset({"matrix_config"})),
    "context_run_id": ("context_run_id", frozenset({"context", "context_case"})),
    "phase": ("phase", frozenset({"sample"})),
    "sample_status": ("status", frozenset({"sample"})),
    "retrieval_mode": ("retrieval_mode", frozenset({"context_case"})),
}

# Python-side filter key -> applicable kinds
PYTHON_FILTERS: dict[str, frozenset[str]] = {
    "model_fingerprint": frozenset({"benchmark"}),
    "hardware": frozenset({"benchmark"}),
    "started_after": frozenset({"runtime", "benchmark", "matrix", "matrix_config"}),
    "started_before": frozenset({"runtime", "benchmark", "matrix", "matrix_config"}),
    "cleanup_verified": frozenset({"benchmark", "matrix_config"}),
    "context": frozenset({"benchmark", "matrix_config"}),
    "batch": frozenset({"benchmark", "matrix_config"}),
    "ubatch": frozenset({"benchmark", "matrix_config"}),
    "threads": frozenset({"benchmark", "matrix_config"}),
    "gpu_layers": frozenset({"benchmark", "matrix_config"}),
    "parallel": frozenset({"benchmark", "matrix_config"}),
    "cache_type_k": frozenset({"benchmark", "matrix_config"}),
    "cache_type_v": frozenset({"benchmark", "matrix_config"}),
    "moe_cache_mib": frozenset({"benchmark", "matrix_config"}),
    "moe_cache_cpu_share": frozenset({"benchmark", "matrix_config"}),
}


class QueryError(ValueError):
    """Raised for unsupported filter or sort requests."""


# The mapping from the generic ``state`` filter key to the concrete column
# differs by kind; resolve it explicitly.
_STATE_COLUMNS = {
    "runtime": "runtime_status",
    "benchmark": "status",
    "matrix": "execution_state",
    "matrix_config": "state",
    "matrix_attempt": "state",
    "context": "status",
    "context_case": "state",
}


def validate_filters(kind: str, filters: dict[str, Any] | None) -> None:
    """Validate filter keys for a kind, raising QueryError on unknown keys."""
    for key in filters or {}:
        if key in SQL_FILTERS:
            _, kinds = SQL_FILTERS[key]
            if kind in kinds:
                continue
        elif key in PYTHON_FILTERS:
            if kind in PYTHON_FILTERS[key]:
                continue
        raise QueryError(f"Filter '{key}' is not supported for kind '{kind}'")


def sql_where(kind: str, filters: dict[str, Any] | None) -> tuple[str, list[Any]]:
    """Build a parameterized WHERE clause from SQL-applicable filters."""
    validate_filters(kind, filters)
    clauses: list[str] = []
    params: list[Any] = []
    for key, value in (filters or {}).items():
        if value is None:
            continue
        if key in SQL_FILTERS:
            column, kinds = SQL_FILTERS[key]
            if kind not in kinds:
                continue
            if key == "state":
                column = _STATE_COLUMNS[kind]
            clauses.append(f"{column} = ?")
            params.append(value)
    if not clauses:
        return "", params
    return " WHERE " + " AND ".join(clauses), params


def _effective_parameters(record: dict[str, Any]) -> dict[str, Any]:
    """Return the effective parameter mapping for a record."""
    config = record.get("effective_config")
    if not isinstance(config, dict):
        return {}
    return config.get("parameters", {}) if isinstance(config.get("parameters"), dict) else {}


def _cleanup_all_verified(record: dict[str, Any]) -> bool | None:
    """Return the aggregate cleanup verification state, or None when unknown."""
    cleanup = record.get("cleanup_verification")
    if isinstance(cleanup, dict):
        values = [
            cleanup.get("process_exit_verified"),
            cleanup.get("process_group_cleanup_verified"),
            cleanup.get("port_release_verified"),
        ]
        if all(v is True for v in values):
            return True
        return False
    raw = record.get("cleanup_verified")
    if raw is None:
        return None
    return bool(raw)


def _best_timestamp(record: dict[str, Any]) -> datetime | None:
    """Return the best available start timestamp as a datetime, or None."""
    for key in ("normalized_started_at", "started_at", "created_at"):
        value = record.get(key)
        if isinstance(value, str) and value:
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                continue
    return None


def _extract_parameter(record: dict[str, Any], key: str) -> Any:
    return _effective_parameters(record).get(key)


def apply_python_filters(
    kind: str, rows: list[dict[str, Any]], filters: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Apply Python-side filters over decoded rows."""
    validate_filters(kind, filters)
    result = rows
    for key, value in (filters or {}).items():
        if value is None:
            continue
        if key in SQL_FILTERS:
            continue
        if key == "model_fingerprint":
            result = [r for r in result if _json_contains(r.get("model_fingerprint"), value)]
        elif key == "hardware":
            result = [r for r in result if _json_contains(r.get("hardware"), value)]
        elif key == "started_after":
            threshold = _parse_datetime(value)
            result = [
                r for r in result if (ts := _best_timestamp(r)) is not None and ts >= threshold
            ]
        elif key == "started_before":
            threshold = _parse_datetime(value)
            result = [
                r for r in result if (ts := _best_timestamp(r)) is not None and ts <= threshold
            ]
        elif key == "cleanup_verified":
            want = _coerce_bool(value)
            result = [r for r in result if _cleanup_all_verified(r) is want]
        elif key in {
            "context",
            "batch",
            "ubatch",
            "threads",
            "gpu_layers",
            "parallel",
            "moe_cache_mib",
            "moe_cache_cpu_share",
            "cache_type_k",
            "cache_type_v",
        }:
            result = [r for r in result if _extract_parameter(r, key) == value]
    return result


def _json_contains(payload: Any, needle: Any) -> bool:
    if isinstance(payload, dict):
        return needle in json_values(payload)
    if isinstance(payload, str):
        return needle in payload
    return False


def json_values(payload: dict[str, Any]) -> list[Any]:
    """Return a flat list of all values (and stringified nested values)."""
    values: list[Any] = []
    for value in payload.values():
        if isinstance(value, dict):
            values.append(value)
            values.extend(json_values(value))
        elif isinstance(value, list):
            values.append(value)
            for item in value:
                if isinstance(item, dict):
                    values.extend(json_values(item))
                else:
                    values.append(item)
        else:
            values.append(value)
    return values


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value))


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


# ---------------------------------------------------------------------------
# Sorting and pagination
# ---------------------------------------------------------------------------

SORT_KEYS: dict[str, frozenset[str]] = {
    "runtime": frozenset(
        {"id", "runtime_run_id", "model_name", "runtime_version", "runtime_status"}
    ),
    "benchmark": frozenset(
        {
            "id",
            "benchmark_run_id",
            "model_name",
            "suite",
            "mode",
            "status",
            "backend",
            "generation_throughput",
            "prompt_throughput",
            "ttft_ms",
            "end_to_end_ms",
            "duration_seconds",
        }
    ),
    "matrix": frozenset(
        {"id", "matrix_run_id", "matrix_name", "execution_state", "created_at", "updated_at"}
    ),
    "matrix_config": frozenset(
        {
            "id",
            "execution_index",
            "configuration_id",
            "state",
            "generation_throughput",
            "prompt_throughput",
            "ttft_ms",
            "end_to_end_ms",
            "duration_seconds",
        }
    ),
    "matrix_attempt": frozenset({"id", "attempt_number", "state", "started_at"}),
    "sample": frozenset({"id", "phase", "sequence", "status", "ttft_ms", "end_to_end_ms"}),
    "context": frozenset(
        {
            "id",
            "context_run_id",
            "model_name",
            "mode",
            "status",
            "dataset_seed",
            "exact_match_accuracy",
            "needle_retrieval_accuracy",
            "complete_retrieval_accuracy",
        }
    ),
    "context_case": frozenset(
        {
            "id",
            "target_prompt_tokens",
            "needle_position",
            "retrieval_mode",
            "repetition",
            "state",
        }
    ),
}

DEFAULT_SORTS: dict[str, str] = {
    "runtime": "id",
    "benchmark": "id",
    "matrix": "id",
    "matrix_config": "execution_index",
    "matrix_attempt": "attempt_number",
    "sample": "phase",
    "context": "id",
    "context_case": "id",
}


def validate_sort(kind: str, sort: str | None) -> str:
    """Validate and normalize a sort key for a kind."""
    if sort is None:
        return DEFAULT_SORTS[kind]
    if sort.lstrip("-") not in SORT_KEYS[kind]:
        raise QueryError(f"Sort key '{sort}' is not supported for kind '{kind}'")
    return sort


def _sort_key(record: dict[str, Any], column: str) -> Any:
    value = record.get(column)
    # None sorts after non-None values for a stable, documented ordering.
    if value is None:
        return (1, 0)
    return (0, value)


def sort_rows(rows: list[dict[str, Any]], sort: str, *, kind: str) -> list[dict[str, Any]]:
    """Sort rows deterministically, always breaking ties by internal id."""
    column = validate_sort(kind, sort)
    descending = column.startswith("-")
    if descending:
        column = column[1:]
    key_func: Callable[[dict[str, Any]], tuple] = lambda r: (  # ruff: ignore[lambda-assignment]
        _sort_key(r, column),
        r.get("id"),
    )
    return sorted(rows, key=key_func, reverse=descending)


def paginate(
    rows: list[dict[str, Any]], limit: int | None, offset: int | None
) -> list[dict[str, Any]]:
    """Apply limit/offset pagination to an already sorted row list."""
    if offset is None:
        offset = 0
    if limit is None:
        return rows[offset:]
    return rows[offset : offset + limit]


def decode_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decode JSON columns in a list of raw database rows."""
    return [decode_record(dict(row)) for row in rows]


__all__ = [
    "DEFAULT_SORTS",
    "PYTHON_FILTERS",
    "SORT_KEYS",
    "SQL_FILTERS",
    "QueryError",
    "apply_python_filters",
    "decode_rows",
    "paginate",
    "sort_rows",
    "sql_where",
    "validate_filters",
    "validate_sort",
]
