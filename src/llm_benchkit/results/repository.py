"""Repository for normalized results storage and querying."""

from __future__ import annotations

import json
from typing import Any

from llm_benchkit.results.database import Database
from llm_benchkit.results.models import (
    BENCHMARK_RUN_COLUMNS,
    BENCHMARK_SAMPLE_COLUMNS,
    CONTEXT_CASE_COLUMNS,
    CONTEXT_RUN_COLUMNS,
    EVIDENCE_REFERENCE_COLUMNS,
    IMPORT_HISTORY_COLUMNS,
    MATRIX_ATTEMPT_COLUMNS,
    MATRIX_CONFIGURATION_COLUMNS,
    MATRIX_RUN_COLUMNS,
    RUNTIME_RUN_COLUMNS,
    EntityStatus,
    decode_record,
)
from llm_benchkit.results.query import (
    QueryError,
    apply_python_filters,
    decode_rows,
    paginate,
    sort_rows,
    sql_where,
    validate_sort,
)


class RunNotFoundError(QueryError):
    """Raised when no entity matches the requested identity."""


class AmbiguousRunError(QueryError):
    """Raised when more than one entity matches a short identity."""


def _table_and_columns(kind: str) -> tuple[str, tuple[str, ...]]:
    tables = {
        "runtime": ("runtime_runs", RUNTIME_RUN_COLUMNS),
        "benchmark": ("benchmark_runs", BENCHMARK_RUN_COLUMNS),
        "matrix": ("matrix_runs", MATRIX_RUN_COLUMNS),
        "matrix_config": ("matrix_configurations", MATRIX_CONFIGURATION_COLUMNS),
        "matrix_attempt": ("matrix_attempts", MATRIX_ATTEMPT_COLUMNS),
        "sample": ("benchmark_samples", BENCHMARK_SAMPLE_COLUMNS),
        "context": ("context_runs", CONTEXT_RUN_COLUMNS),
        "context_case": ("context_cases", CONTEXT_CASE_COLUMNS),
    }
    return tables[kind]


def _identity_column(kind: str) -> str:
    return {
        "runtime": "runtime_run_id",
        "benchmark": "benchmark_run_id",
        "matrix": "matrix_run_id",
        "context": "context_run_id",
    }[kind]


def _encode(value: Any) -> Any:
    """Encode a value for storage, JSON-encoding dict/list payloads."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    return value


class Repository:
    """Stores and queries normalized results in a SQLite database."""

    def __init__(self, database: Database):
        self.database = database

    @property
    def connection(self):
        return self.database.connection

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------
    def fetch_all(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        return [dict(row) for row in self.connection.execute(sql, params).fetchall()]

    def fetch_one(self, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
        row = self.connection.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def _insert(self, table: str, columns: tuple[str, ...], values: dict[str, Any]) -> int:
        cols = [c for c in columns if c != "id" and c in values]
        placeholders = ", ".join("?" for _ in cols)
        sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})"
        cursor = self.connection.execute(sql, tuple(_encode(values[c]) for c in cols))
        return int(cursor.lastrowid)

    def _update(
        self, table: str, columns: tuple[str, ...], values: dict[str, Any], row_id: int
    ) -> None:
        cols = [c for c in columns if c != "id" and c in values]
        assignments = ", ".join(f"{c} = ?" for c in cols)
        sql = f"UPDATE {table} SET {assignments} WHERE id = ?"
        self.connection.execute(sql, (*tuple(_encode(values[c]) for c in cols), row_id))

    def _find_by_identity(self, table: str, identity: str) -> dict[str, Any] | None:
        return self.fetch_one(f"SELECT * FROM {table} WHERE source_identity = ?", (identity,))

    # ------------------------------------------------------------------
    # Runtime runs
    # ------------------------------------------------------------------
    def upsert_runtime_run(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self._find_by_identity("runtime_runs", record["source_identity"])
        if existing is None:
            row_id = self._insert("runtime_runs", RUNTIME_RUN_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        if existing["source_fingerprint"] == record["source_fingerprint"]:
            return EntityStatus.UNCHANGED.value, existing["id"]
        return EntityStatus.CONFLICT.value, existing["id"]

    # ------------------------------------------------------------------
    # Benchmark runs
    # ------------------------------------------------------------------
    def upsert_benchmark_run(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self._find_by_identity("benchmark_runs", record["source_identity"])
        if existing is None:
            row_id = self._insert("benchmark_runs", BENCHMARK_RUN_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        if existing["source_fingerprint"] == record["source_fingerprint"]:
            return EntityStatus.UNCHANGED.value, existing["id"]
        return EntityStatus.CONFLICT.value, existing["id"]

    def get_benchmark_run_id(self, source_identity: str) -> int | None:
        existing = self._find_by_identity("benchmark_runs", source_identity)
        return None if existing is None else existing["id"]

    def upsert_benchmark_sample(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self.fetch_one(
            "SELECT * FROM benchmark_samples WHERE benchmark_id = ? AND phase = ? AND sequence = ?",
            (record["benchmark_id"], record["phase"], record["sequence"]),
        )
        if existing is None:
            row_id = self._insert("benchmark_samples", BENCHMARK_SAMPLE_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        if self._same_content(existing, record, BENCHMARK_SAMPLE_COLUMNS):
            return EntityStatus.UNCHANGED.value, existing["id"]
        return EntityStatus.CONFLICT.value, existing["id"]

    # ------------------------------------------------------------------
    # Matrix runs, configurations and attempts
    # ------------------------------------------------------------------
    def upsert_matrix_run(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self._find_by_identity("matrix_runs", record["source_identity"])
        if existing is None:
            row_id = self._insert("matrix_runs", MATRIX_RUN_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        if existing["source_fingerprint"] == record["source_fingerprint"]:
            return EntityStatus.UNCHANGED.value, existing["id"]
        self._update("matrix_runs", MATRIX_RUN_COLUMNS, record, existing["id"])
        return EntityStatus.UPDATED.value, existing["id"]

    def upsert_matrix_configuration(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self.fetch_one(
            "SELECT * FROM matrix_configurations WHERE matrix_id = ? AND configuration_id = ?",
            (record["matrix_id"], record["configuration_id"]),
        )
        if existing is None:
            row_id = self._insert("matrix_configurations", MATRIX_CONFIGURATION_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        if self._same_content(existing, record, MATRIX_CONFIGURATION_COLUMNS):
            return EntityStatus.UNCHANGED.value, existing["id"]
        self._update("matrix_configurations", MATRIX_CONFIGURATION_COLUMNS, record, existing["id"])
        return EntityStatus.UPDATED.value, existing["id"]

    def upsert_matrix_attempt(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self.fetch_one(
            "SELECT * FROM matrix_attempts WHERE configuration_id = ? AND attempt_number = ?",
            (record["configuration_id"], record["attempt_number"]),
        )
        if existing is None:
            row_id = self._insert("matrix_attempts", MATRIX_ATTEMPT_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        # Attempts are immutable historical records: never overwrite.
        if self._same_content(existing, record, MATRIX_ATTEMPT_COLUMNS):
            return EntityStatus.UNCHANGED.value, existing["id"]
        return EntityStatus.CONFLICT.value, existing["id"]

    # ------------------------------------------------------------------
    # Context runs and cases (BENCH-006)
    # ------------------------------------------------------------------
    def upsert_context_run(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self._find_by_identity("context_runs", record["source_identity"])
        if existing is None:
            row_id = self._insert("context_runs", CONTEXT_RUN_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        if existing["source_fingerprint"] == record["source_fingerprint"]:
            return EntityStatus.UNCHANGED.value, existing["id"]
        self._update("context_runs", CONTEXT_RUN_COLUMNS, record, existing["id"])
        return EntityStatus.UPDATED.value, existing["id"]

    def upsert_context_case(self, record: dict[str, Any]) -> tuple[str, int]:
        existing = self.fetch_one(
            "SELECT * FROM context_cases WHERE context_id = ? AND execution_id = ?",
            (record["context_id"], record["execution_id"]),
        )
        if existing is None:
            row_id = self._insert("context_cases", CONTEXT_CASE_COLUMNS, record)
            return EntityStatus.INSERTED.value, row_id
        if self._same_content(existing, record, CONTEXT_CASE_COLUMNS):
            return EntityStatus.UNCHANGED.value, existing["id"]
        self._update("context_cases", CONTEXT_CASE_COLUMNS, record, existing["id"])
        return EntityStatus.UPDATED.value, existing["id"]

    def _same_content(
        self, existing: dict[str, Any], record: dict[str, Any], columns: tuple[str, ...]
    ) -> bool:
        for column in columns:
            if column == "id":
                continue
            if _encode(record.get(column)) != existing.get(column):
                return False
        return True

    def record_evidence_reference(
        self,
        entity_type: str,
        entity_identity: str,
        role: str,
        relative_path: str,
        source_root_id: str,
        source_fingerprint: str | None = None,
        availability: str | None = None,
    ) -> None:
        existing = self.fetch_one(
            "SELECT id FROM evidence_references WHERE entity_type = ? AND entity_identity = ? "
            "AND role = ? AND relative_path = ?",
            (entity_type, entity_identity, role, relative_path),
        )
        if existing is not None:
            return
        self._insert(
            "evidence_references",
            EVIDENCE_REFERENCE_COLUMNS,
            {
                "entity_type": entity_type,
                "entity_identity": entity_identity,
                "role": role,
                "source_root_id": source_root_id,
                "relative_path": relative_path,
                "source_fingerprint": source_fingerprint,
                "availability": availability,
            },
        )

    def insert_import_history(self, record: dict[str, Any]) -> int:
        return self._insert("import_history", IMPORT_HISTORY_COLUMNS, record)

    def update_import_history(self, import_execution_id: str, record: dict[str, Any]) -> None:
        existing = self.fetch_one(
            "SELECT id FROM import_history WHERE import_execution_id = ?", (import_execution_id,)
        )
        if existing is None:
            return
        self._update("import_history", IMPORT_HISTORY_COLUMNS, record, existing["id"])

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def list_entities(
        self,
        kind: str,
        filters: dict[str, Any] | None = None,
        sort: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> list[dict[str, Any]]:
        validate_sort(kind, sort)
        table, _columns = _table_and_columns(kind)
        resolved_filters = dict(filters or {})

        extra_where = ""
        extra_params: list[Any] = []
        if kind == "matrix_config" and "matrix_run_id" in resolved_filters:
            matrix = self.get_matrix_run(str(resolved_filters.pop("matrix_run_id")))
            if matrix is None:
                return []
            extra_where = "matrix_id = ?"
            extra_params = [matrix["id"]]
        elif kind == "matrix_attempt" and "matrix_run_id" in resolved_filters:
            matrix = self.get_matrix_run(str(resolved_filters.pop("matrix_run_id")))
            if matrix is None:
                return []
            extra_where = (
                "configuration_id IN (SELECT id FROM matrix_configurations WHERE matrix_id = ?)"
            )
            extra_params = [matrix["id"]]
        elif kind == "sample" and "benchmark_run_id" in resolved_filters:
            run = self.get_benchmark_run(str(resolved_filters.pop("benchmark_run_id")))
            if run is None:
                return []
            extra_where = "benchmark_id = ?"
            extra_params = [run["id"]]
        elif kind == "context_case" and "context_run_id" in resolved_filters:
            run = self.get_context_run(str(resolved_filters.pop("context_run_id")))
            if run is None:
                return []
            extra_where = "context_id = ?"
            extra_params = [run["id"]]

        where, params = sql_where(kind, resolved_filters)
        if extra_where:
            where += f" AND {extra_where}" if where else f" WHERE {extra_where}"
            params = [*params, *extra_params]

        sql = f"SELECT * FROM {table}{where}"
        rows = self.fetch_all(sql, params)
        decoded = decode_rows(rows)
        filtered = apply_python_filters(kind, decoded, resolved_filters)
        sorted_rows = sort_rows(filtered, sort or "id", kind=kind)
        return paginate(sorted_rows, limit, offset)

    def count_entities(self, kind: str, filters: dict[str, Any] | None = None) -> int:
        return len(self.list_entities(kind, filters))

    def get_runtime_run(self, run_id: str) -> dict[str, Any] | None:
        return self._resolve_unique("runtime_runs", "runtime_run_id", run_id)

    def get_benchmark_run(self, run_id: str) -> dict[str, Any] | None:
        return self._resolve_unique("benchmark_runs", "benchmark_run_id", run_id)

    def get_matrix_run(self, matrix_run_id: str) -> dict[str, Any] | None:
        return self._resolve_unique("matrix_runs", "matrix_run_id", matrix_run_id)

    def get_context_run(self, context_run_id: str) -> dict[str, Any] | None:
        return self._resolve_unique("context_runs", "context_run_id", context_run_id)

    def _resolve_unique(self, table: str, column: str, value: str) -> dict[str, Any] | None:
        rows = self.fetch_all(f"SELECT * FROM {table} WHERE {column} = ?", (value,))
        if not rows:
            return None
        if len(rows) > 1:
            raise AmbiguousRunError(
                f"Identity '{value}' is ambiguous in {table}: {len(rows)} matching records"
            )
        return decode_record(rows[0])

    def get_matrix_run_by_id(self, internal_id: int) -> dict[str, Any] | None:
        row = self.fetch_one("SELECT * FROM matrix_runs WHERE id = ?", (internal_id,))
        return decode_record(row) if row else None

    def get_benchmark_run_by_id(self, internal_id: int) -> dict[str, Any] | None:
        row = self.fetch_one("SELECT * FROM benchmark_runs WHERE id = ?", (internal_id,))
        return decode_record(row) if row else None

    def list_samples_for_benchmark(self, benchmark_id: int) -> list[dict[str, Any]]:
        rows = self.fetch_all(
            "SELECT * FROM benchmark_samples WHERE benchmark_id = ? ORDER BY phase, sequence",
            (benchmark_id,),
        )
        return decode_rows(rows)

    def list_configurations_for_matrix(self, matrix_id: int) -> list[dict[str, Any]]:
        rows = self.fetch_all(
            "SELECT * FROM matrix_configurations WHERE matrix_id = ? ORDER BY execution_index",
            (matrix_id,),
        )
        return decode_rows(rows)

    def list_attempts_for_configuration(self, configuration_id: int) -> list[dict[str, Any]]:
        rows = self.fetch_all(
            "SELECT * FROM matrix_attempts WHERE configuration_id = ? ORDER BY attempt_number",
            (configuration_id,),
        )
        return decode_rows(rows)

    def list_context_cases_for_run(self, context_id: int) -> list[dict[str, Any]]:
        rows = self.fetch_all(
            "SELECT * FROM context_cases WHERE context_id = ? ORDER BY id",
            (context_id,),
        )
        return decode_rows(rows)

    def list_evidence_references(
        self, entity_type: str | None = None, entity_identity: str | None = None
    ) -> list[dict[str, Any]]:
        if entity_type is not None and entity_identity is not None:
            rows = self.fetch_all(
                "SELECT * FROM evidence_references WHERE entity_type = ? AND entity_identity = ?",
                (entity_type, entity_identity),
            )
        elif entity_type is not None:
            rows = self.fetch_all(
                "SELECT * FROM evidence_references WHERE entity_type = ?", (entity_type,)
            )
        else:
            rows = self.fetch_all("SELECT * FROM evidence_references")
        return decode_rows(rows)

    def list_import_history(self) -> list[dict[str, Any]]:
        rows = self.fetch_all("SELECT * FROM import_history ORDER BY id")
        return decode_rows(rows)


__all__ = [
    "AmbiguousRunError",
    "Repository",
    "RunNotFoundError",
]
