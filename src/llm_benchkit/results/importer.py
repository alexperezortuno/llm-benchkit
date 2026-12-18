"""Evidence discovery and import into the normalized results database."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_benchkit.results.models import (
    ENTITY_KIND_BENCHMARK,
    ENTITY_KIND_CONTEXT,
    ENTITY_KIND_MATRIX,
    ENTITY_KIND_RUNTIME,
    EntityStatus,
    ImportStatus,
    content_fingerprint,
    normalize_timestamps,
    parse_json_text,
)
from llm_benchkit.results.repository import Repository

# Metric reconciliation mapping from matrix configuration metrics to the
# referenced BENCH-002 benchmark artifacts. Source fields and units follow the
# established physical-reconciliation.json mapping.
_RECONCILIATION_MAP: dict[str, tuple[str, str]] = {
    # matrix metric -> (statistics field, mode)
    "generation_throughput": ("mean_decode_tps", "direct"),
    "prompt_throughput": ("mean_prefill_tps", "direct"),
    "ttft_ms": ("mean_ttft_ms", "direct"),
    "end_to_end_ms": ("mean_end_to_end_s", "seconds_to_ms"),
    "generated_tokens": ("mean_generated_tokens", "int"),
}

_MATRIX_METRIC_FIELDS: tuple[str, ...] = (
    "generation_throughput",
    "prompt_throughput",
    "ttft_ms",
    "end_to_end_ms",
    "duration_seconds",
    "generated_tokens",
)


class ImportError(Exception):
    """Base exception for evidence import failures."""


class ImportReport:
    """Aggregate outcome of an import execution."""

    def __init__(self, source_directory: str, dry_run: bool):
        self.source_directory = source_directory
        self.dry_run = dry_run
        self.import_execution_id = str(uuid.uuid4())
        self.started_at = datetime.now(UTC).isoformat()
        self.discovered = 0
        self.inserted = 0
        self.updated = 0
        self.unchanged = 0
        self.skipped = 0
        self.conflicts = 0
        self.failed = 0
        self.entities: list[dict[str, Any]] = []
        self.inconsistencies: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []

    def record(self, kind: str, identity: str, status: str, error: str | None = None) -> None:
        self.entities.append({"kind": kind, "identity": identity, "status": status, "error": error})
        counters = {
            EntityStatus.INSERTED.value: "inserted",
            EntityStatus.UPDATED.value: "updated",
            EntityStatus.UNCHANGED.value: "unchanged",
            EntityStatus.SKIPPED.value: "skipped",
            EntityStatus.CONFLICT.value: "conflicts",
            EntityStatus.FAILED.value: "failed",
        }
        setattr(self, counters[status], getattr(self, counters[status]) + 1)

    def add_inconsistency(self, matrix_run_id: str, config_id: str, detail: str) -> None:
        self.inconsistencies.append(
            {"matrix_run_id": matrix_run_id, "configuration_id": config_id, "detail": detail}
        )

    @property
    def final_status(self) -> str:
        if self.failed > 0 and self.inserted == 0 and self.updated == 0:
            return ImportStatus.FAILED.value
        if self.failed > 0 or self.conflicts > 0:
            return ImportStatus.PARTIAL.value
        return ImportStatus.SUCCESS.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "import_execution_id": self.import_execution_id,
            "source_directory": self.source_directory,
            "dry_run": self.dry_run,
            "started_at": self.started_at,
            "completed_at": datetime.now(UTC).isoformat(),
            "final_status": self.final_status,
            "counts": {
                "discovered": self.discovered,
                "inserted": self.inserted,
                "updated": self.updated,
                "unchanged": self.unchanged,
                "skipped": self.skipped,
                "conflict": self.conflicts,
                "failed": self.failed,
            },
            "entities": self.entities,
            "inconsistencies": self.inconsistencies,
            "errors": self.errors,
        }


class Importer:
    """Import runtime, benchmark and matrix evidence into the database."""

    def __init__(
        self,
        source: str | Path,
        repository: Repository | None = None,
        *,
        dry_run: bool = False,
    ):
        self.source_root = Path(source).expanduser().resolve()
        self.repository = repository
        self.dry_run = dry_run
        self._source_root_id = content_fingerprint(str(self.source_root))

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    def discover_runtime_dirs(self) -> list[Path]:
        base = self.source_root / "runtime"
        return self._discover(
            base, lambda d: (d / "lifecycle.json").exists() or (d / "arguments.json").exists()
        )

    def discover_benchmark_dirs(self) -> list[Path]:
        base = self.source_root / "benchmarks"
        return self._discover(base, lambda d: (d / "benchmark.json").exists())

    def discover_matrix_dirs(self) -> list[Path]:
        base = self.source_root / "matrices"
        return self._discover(
            base, lambda d: (d / "checkpoint.json").exists() or (d / "matrix-results.json").exists()
        )

    def discover_context_dirs(self) -> list[Path]:
        base = self.source_root / "context"
        return self._discover(base, lambda d: (d / "context.json").exists())

    def _discover(self, base: Path, predicate: Any) -> list[Path]:
        if not base.is_dir():
            return []
        dirs: list[Path] = []
        for entry in sorted(base.iterdir()):
            if not entry.is_dir():
                continue
            resolved = self._safe_dir(entry)
            if resolved is not None and predicate(resolved):
                dirs.append(resolved)
        return dirs

    def _safe_dir(self, path: Path) -> Path | None:
        """Return a resolved directory only when it stays inside the source root."""
        try:
            resolved = path.resolve()
        except OSError:
            return None
        if not resolved.is_dir():
            return None
        if not resolved.is_relative_to(self.source_root):
            return None
        return resolved

    def _relative(self, path: Path) -> str:
        return str(path.relative_to(self.source_root))

    # ------------------------------------------------------------------
    # Import orchestration
    # ------------------------------------------------------------------
    def run(self) -> ImportReport:
        report = ImportReport(str(self.source_root), self.dry_run)
        if not self.source_root.is_dir():
            report.errors.append(
                {"source": str(self.source_root), "error": "source directory does not exist"}
            )
            report.failed = 1
            return report

        runtime_dirs = self.discover_runtime_dirs()
        benchmark_dirs = self.discover_benchmark_dirs()
        matrix_dirs = self.discover_matrix_dirs()
        context_dirs = self.discover_context_dirs()
        report.discovered = (
            len(runtime_dirs) + len(benchmark_dirs) + len(matrix_dirs) + len(context_dirs)
        )

        for runtime_dir in runtime_dirs:
            self._import_runtime_dir(runtime_dir, report)

        for benchmark_dir in benchmark_dirs:
            self._import_benchmark_dir(benchmark_dir, report)

        for matrix_dir in matrix_dirs:
            self._import_matrix_dir(matrix_dir, report, benchmark_dirs)

        for context_dir in context_dirs:
            self._import_context_dir(context_dir, report)

        if not self.dry_run:
            self._record_import_history(report)
        return report

    # ------------------------------------------------------------------
    # Runtime import
    # ------------------------------------------------------------------
    def _import_runtime_dir(self, run_dir: Path, report: ImportReport) -> None:
        try:
            lifecycle = self._read_optional_json(run_dir, "lifecycle.json")
            arguments = self._read_optional_json(run_dir, "arguments.json")
            configuration = self._read_optional_json(run_dir, "configuration.json")
            if lifecycle is None and arguments is None:
                report.record(ENTITY_KIND_RUNTIME, run_dir.name, EntityStatus.SKIPPED.value)
                return

            run_id = str((lifecycle or {}).get("run_id") or run_dir.name.rsplit("-", 1)[-1])
            model_name = (lifecycle or {}).get("model_name") or self._nested(
                configuration, "model", "name"
            )
            runtime_binary = (lifecycle or {}).get("runtime_binary") or self._nested(
                configuration, "runtime", "binary"
            )

            effective_args = arguments
            if effective_args is None:
                effective_args = (lifecycle or {}).get("effective_args")

            source_timestamps = {
                "started_at": (lifecycle or {}).get("start_timestamp"),
                "readiness_at": (lifecycle or {}).get("readiness_timestamp"),
            }
            normalized, uncertain = normalize_timestamps(source_timestamps)

            record = {
                "runtime_run_id": run_id,
                "source_identity": content_fingerprint(
                    {
                        "kind": "runtime",
                        "run_id": run_id,
                        "model": model_name,
                        "binary": runtime_binary,
                        "started_at": source_timestamps["started_at"],
                    }
                ),
                "runtime_status": (lifecycle or {}).get("overall_status"),
                "model_name": model_name,
                "model_path": self._nested(configuration, "model", "path"),
                "runtime_binary": runtime_binary,
                "runtime_version": (lifecycle or {}).get("runtime_version"),
                "effective_args": effective_args,
                "startup_duration": (lifecycle or {}).get("startup_duration"),
                "shutdown_duration": (lifecycle or {}).get("shutdown_duration"),
                "cleanup_verification": self._cleanup_from_lifecycle(lifecycle),
                "environment_reference": (
                    self._relative(run_dir / "configuration.json")
                    if (run_dir / "configuration.json").exists()
                    else None
                ),
                "source_timestamps": source_timestamps,
                "normalized_started_at": normalized.get("started_at"),
                "normalized_completed_at": normalized.get("readiness_at"),
                "timezone_uncertainty": 1 if uncertain else 0,
                "source_fingerprint": "",
            }
            record["source_fingerprint"] = self._fingerprint(record)

            if not self.dry_run:
                status, _ = self.repository.upsert_runtime_run(record)
                self._record_runtime_evidence(run_dir, run_id)
            else:
                status = EntityStatus.INSERTED.value
            report.record(ENTITY_KIND_RUNTIME, run_id, status)
        except Exception as exc:
            report.errors.append({"source": str(run_dir), "error": str(exc)})
            report.record(ENTITY_KIND_RUNTIME, run_dir.name, EntityStatus.FAILED.value, str(exc))

    def _record_runtime_evidence(self, run_dir: Path, run_id: str) -> None:
        for artifact in (
            "lifecycle.json",
            "arguments.json",
            "configuration.json",
            "metadata.json",
            "report.md",
        ):
            path = run_dir / artifact
            if path.is_file():
                self.repository.record_evidence_reference(
                    ENTITY_KIND_RUNTIME,
                    run_id,
                    artifact.removesuffix(".json").removesuffix(".md"),
                    self._relative(path),
                    self._source_root_id,
                    availability="present",
                )

    # ------------------------------------------------------------------
    # Benchmark import
    # ------------------------------------------------------------------
    def _import_benchmark_dir(self, run_dir: Path, report: ImportReport) -> None:
        try:
            benchmark = self._read_optional_json(run_dir, "benchmark.json")
            if benchmark is None:
                report.record(ENTITY_KIND_BENCHMARK, run_dir.name, EntityStatus.SKIPPED.value)
                return
            statistics = self._read_optional_json(run_dir, "statistics.json") or {}
            samples = self._read_optional_json(run_dir, "samples.json") or []
            configuration = self._read_optional_json(run_dir, "configuration.json") or {}
            fingerprints = self._read_optional_json(run_dir, "fingerprints.json") or {}
            plan = self._read_optional_json(run_dir, "plan.json") or {}
            environment = self._read_optional_json(run_dir, "environment.json") or {}

            run_id = str(benchmark.get("run_id") or run_dir.name.rsplit("-", 1)[-1])
            model_name = str(benchmark.get("model") or self._nested(configuration, "model", "name"))
            mode = str(benchmark.get("mode") or "")
            suite = str(benchmark.get("suite") or "")

            benchmark_params = (
                configuration.get("benchmark") or plan.get("effective_benchmark_config") or {}
            )
            effective_config = (
                configuration if configuration else self._config_from_reproducibility(benchmark)
            )

            end_to_end_s = statistics.get("mean_end_to_end_s")
            end_to_end_ms = (end_to_end_s * 1000.0) if end_to_end_s is not None else None

            source_timestamps = {
                "started_at": benchmark.get("started_at"),
                "completed_at": benchmark.get("completed_at"),
            }
            normalized, uncertain = normalize_timestamps(source_timestamps)

            metric_availability = self._metric_availability(
                {
                    "generation_throughput": statistics.get("mean_decode_tps"),
                    "prompt_throughput": statistics.get("mean_prefill_tps"),
                    "effective_decode_tps": statistics.get("effective_decode_tps"),
                    "ttft_ms": statistics.get("mean_ttft_ms"),
                    "end_to_end_ms": end_to_end_ms,
                    "duration_seconds": benchmark.get("duration_seconds"),
                }
            )

            record = {
                "benchmark_run_id": run_id,
                "source_identity": content_fingerprint(
                    {
                        "kind": "benchmark",
                        "run_id": run_id,
                        "model": model_name,
                        "mode": mode,
                        "suite": suite,
                        "started_at": benchmark.get("started_at"),
                    }
                ),
                "runtime_run_id": benchmark.get("runtime_run_id"),
                "suite": suite,
                "mode": mode,
                "status": benchmark.get("status"),
                "model_name": model_name,
                "model_fingerprint": self._fingerprint_value(fingerprints.get("model_shards")),
                "runtime_fingerprint": self._fingerprint_value(fingerprints.get("runtime_binary")),
                "configuration_fingerprint": content_fingerprint(effective_config),
                "hardware": self._hardware_from_environment(environment),
                "backend": benchmark.get("backend"),
                "effective_config": effective_config,
                "benchmark_params": benchmark_params,
                "requested_tokens": plan.get("tokens_per_inference")
                if plan.get("tokens_per_inference") is not None
                else benchmark_params.get("max_tokens"),
                "repetition_count": benchmark_params.get("repetitions")
                or statistics.get("sample_count"),
                "successful_count": statistics.get("successful_count"),
                "failed_count": statistics.get("failed_count"),
                "generation_throughput": statistics.get("mean_decode_tps"),
                "prompt_throughput": statistics.get("mean_prefill_tps"),
                "effective_decode_tps": statistics.get("effective_decode_tps"),
                "ttft_ms": statistics.get("mean_ttft_ms"),
                "end_to_end_ms": end_to_end_ms,
                "duration_seconds": benchmark.get("duration_seconds"),
                "mean_generated_tokens": statistics.get("mean_generated_tokens"),
                "total_generated_tokens": statistics.get("total_generated_tokens"),
                "cleanup_verification": benchmark.get("cleanup_verification"),
                "native_metrics": statistics if statistics else None,
                "metric_availability": metric_availability,
                "source_timestamps": source_timestamps,
                "normalized_started_at": normalized.get("started_at"),
                "normalized_completed_at": normalized.get("completed_at"),
                "timezone_uncertainty": 1 if uncertain else 0,
                "source_fingerprint": "",
            }
            record["source_fingerprint"] = self._fingerprint(record)

            if not self.dry_run:
                status, benchmark_id = self.repository.upsert_benchmark_run(record)
                self._import_benchmark_samples(benchmark_id, run_id, run_dir, samples)
                self._record_benchmark_evidence(run_dir, run_id)
            else:
                status = EntityStatus.INSERTED.value
            report.record(ENTITY_KIND_BENCHMARK, run_id, status)
        except Exception as exc:
            report.errors.append({"source": str(run_dir), "error": str(exc)})
            report.record(ENTITY_KIND_BENCHMARK, run_dir.name, EntityStatus.FAILED.value, str(exc))

    def _import_benchmark_samples(
        self, benchmark_id: int, run_id: str, run_dir: Path, samples: Any
    ) -> None:
        if not isinstance(samples, list):
            return
        for sample in samples:
            if not isinstance(sample, dict):
                continue
            record = {
                "benchmark_id": benchmark_id,
                "sample_id": sample.get("sample_id"),
                "phase": sample.get("phase"),
                "sequence": sample.get("sequence"),
                "status": sample.get("status"),
                "prompt_tokens": sample.get("prompt_tokens"),
                "generated_tokens": sample.get("generated_tokens"),
                "requested_generation_tokens": sample.get("requested_generation_tokens"),
                "native_throughput": {
                    "native_decode_tps": sample.get("native_decode_tps"),
                    "native_timings": sample.get("native_timings"),
                },
                "calculated_throughput": {
                    "decode_tps": sample.get("decode_tps"),
                    "prefill_tps": sample.get("prefill_tps"),
                },
                "ttft_ms": sample.get("ttft_ms"),
                "end_to_end_ms": sample.get("end_to_end_ms"),
                "stop_reason": sample.get("stop_reason"),
                "cache_information": sample.get("cache_information"),
                "error": sample.get("error"),
                "evidence_references": {
                    "request_path": sample.get("request_path"),
                    "response_path": sample.get("response_path"),
                },
            }
            self.repository.upsert_benchmark_sample(record)

    def _record_benchmark_evidence(self, run_dir: Path, run_id: str) -> None:
        for artifact in (
            "benchmark.json",
            "statistics.json",
            "samples.json",
            "configuration.json",
            "fingerprints.json",
            "environment.json",
            "plan.json",
            "runtime-reference.json",
            "report.md",
        ):
            path = run_dir / artifact
            if path.is_file():
                self.repository.record_evidence_reference(
                    ENTITY_KIND_BENCHMARK,
                    run_id,
                    artifact.removesuffix(".json").removesuffix(".md"),
                    self._relative(path),
                    self._source_root_id,
                    availability="present",
                )

    # ------------------------------------------------------------------
    # Matrix import
    # ------------------------------------------------------------------
    def _import_matrix_dir(
        self, matrix_dir: Path, report: ImportReport, benchmark_dirs: list[Path]
    ) -> None:
        try:
            checkpoint = self._read_optional_json(matrix_dir, "checkpoint.json") or {}
            matrix_results = self._read_optional_json(matrix_dir, "matrix-results.json") or {}
            execution_plan = (
                checkpoint.get("execution_plan")
                or self._read_optional_json(matrix_dir, "execution-plan.json")
                or {}
            )
            baseline = self._read_optional_json(matrix_dir, "baseline-configuration.json") or {}

            matrix_run_id = str(
                checkpoint.get("matrix_run_id")
                or matrix_results.get("matrix_run_id")
                or matrix_dir.name
            )
            if not matrix_run_id:
                report.record(ENTITY_KIND_MATRIX, matrix_dir.name, EntityStatus.SKIPPED.value)
                return

            source_timestamps = {
                "created_at": checkpoint.get("created_at"),
                "updated_at": checkpoint.get("updated_at"),
                "completed_at": checkpoint.get("completed_at"),
            }
            normalized, uncertain = normalize_timestamps(source_timestamps)

            record = {
                "matrix_run_id": matrix_run_id,
                "matrix_name": checkpoint.get("matrix_name") or matrix_results.get("matrix_name"),
                "definition_fingerprint": checkpoint.get("matrix_definition_fingerprint")
                or matrix_results.get("definition_fingerprint"),
                "baseline_fingerprint": checkpoint.get("baseline_configuration_fingerprint")
                or matrix_results.get("baseline_fingerprint"),
                "execution_state": checkpoint.get("matrix_state"),
                "config_counts": matrix_results.get("counts") or execution_plan.get("counts"),
                "created_at": source_timestamps["created_at"],
                "updated_at": source_timestamps["updated_at"],
                "completed_at": source_timestamps["completed_at"],
                "normalized_created_at": normalized.get("created_at"),
                "normalized_updated_at": normalized.get("updated_at"),
                "normalized_completed_at": normalized.get("completed_at"),
                "timezone_uncertainty": 1 if uncertain else 0,
                "source_identity": content_fingerprint(
                    {
                        "kind": "matrix",
                        "matrix_run_id": matrix_run_id,
                        "name": checkpoint.get("matrix_name"),
                        "definition_fingerprint": checkpoint.get("matrix_definition_fingerprint"),
                    }
                ),
                "source_fingerprint": "",
            }
            record["source_fingerprint"] = self._fingerprint(record)

            if not self.dry_run:
                status, matrix_id = self.repository.upsert_matrix_run(record)
                self._import_matrix_configurations(
                    matrix_id,
                    matrix_run_id,
                    checkpoint,
                    matrix_results,
                    execution_plan,
                    baseline,
                    report,
                    benchmark_dirs,
                )
                self._record_matrix_evidence(matrix_dir, matrix_run_id)
            else:
                status = EntityStatus.INSERTED.value
            report.record(ENTITY_KIND_MATRIX, matrix_run_id, status)
        except Exception as exc:
            report.errors.append({"source": str(matrix_dir), "error": str(exc)})
            report.record(ENTITY_KIND_MATRIX, matrix_dir.name, EntityStatus.FAILED.value, str(exc))

    def _import_matrix_configurations(
        self,
        matrix_id: int,
        matrix_run_id: str,
        checkpoint: dict[str, Any],
        matrix_results: dict[str, Any],
        execution_plan: dict[str, Any],
        baseline: dict[str, Any],
        report: ImportReport,
        benchmark_dirs: list[Path],
    ) -> None:
        config_ids = (
            checkpoint.get("configuration_ids") or matrix_results.get("execution_order") or []
        )
        states = checkpoint.get("configuration_states") or {}
        results = checkpoint.get("configuration_results") or {}
        attempts = checkpoint.get("attempts") or {}
        cleanup = checkpoint.get("cleanup_verification") or {}
        benchmark_refs = checkpoint.get("benchmark_run_references") or {}

        plan_configs = {
            entry.get("id", {}).get("hash"): entry
            for entry in (execution_plan.get("configurations") or [])
            if isinstance(entry, dict)
        }
        result_configs = {
            entry.get("id", {}).get("hash"): entry
            for entry in (matrix_results.get("configurations") or [])
            if isinstance(entry, dict)
        }

        for index, config_id in enumerate(config_ids):
            plan_entry = plan_configs.get(config_id) or {}
            result_entry = result_configs.get(config_id) or {}
            overrides = plan_entry.get("overrides") or result_entry.get("overrides") or {}
            state = states.get(config_id) or result_entry.get("state")
            stored = results.get(config_id) or {}

            # Reconcile performance metrics from referenced benchmark artifacts.
            metrics, provenance = self._reconcile_metrics(
                config_id, stored, result_entry, benchmark_refs, benchmark_dirs
            )

            self._check_inconsistency(
                report, matrix_run_id, config_id, state, result_entry, stored, metrics
            )

            started_at = stored.get("started_at") or self._attempt_value(
                attempts, config_id, "started_at"
            )
            completed_at = stored.get("completed_at") or self._attempt_value(
                attempts, config_id, "completed_at"
            )
            norm, uncertain = normalize_timestamps(
                {"started_at": started_at, "completed_at": completed_at}
            )

            clean_value = cleanup.get(config_id)
            clean_value = (
                self._benchmark_cleanup_verified(config_id, benchmark_refs, benchmark_dirs)
                if clean_value is None
                else bool(clean_value)
            )

            record = {
                "matrix_id": matrix_id,
                "configuration_id": config_id,
                "execution_index": int(index),
                "effective_config": self._merge_overrides(baseline, overrides),
                "overrides": overrides,
                "state": state,
                "attempt_count": len(attempts.get(config_id) or []),
                "benchmark_run_id": stored.get("benchmark_run_id")
                or result_entry.get("benchmark_run_id")
                or benchmark_refs.get(config_id),
                "runtime_run_id": stored.get("runtime_run_id")
                or result_entry.get("runtime_run_id"),
                "cleanup_verified": 1
                if clean_value is True
                else 0
                if clean_value is False
                else None,
                "generation_throughput": metrics.get("generation_throughput"),
                "prompt_throughput": metrics.get("prompt_throughput"),
                "ttft_ms": metrics.get("ttft_ms"),
                "end_to_end_ms": metrics.get("end_to_end_ms"),
                "duration_seconds": metrics.get("duration_seconds"),
                "generated_tokens": metrics.get("generated_tokens"),
                "metrics_provenance": provenance,
                "metric_availability": self._metric_availability(metrics),
                "started_at": started_at,
                "completed_at": completed_at,
                "normalized_started_at": norm.get("started_at"),
                "normalized_completed_at": norm.get("completed_at"),
                "timezone_uncertainty": 1 if uncertain else 0,
            }
            _status, config_row_id = self.repository.upsert_matrix_configuration(record)
            self._import_matrix_attempts(config_row_id, config_id, checkpoint, cleanup)

    def _import_matrix_attempts(
        self,
        config_row_id: int,
        config_id: str,
        checkpoint: dict[str, Any],
        cleanup: dict[str, Any],
    ) -> None:
        attempts = checkpoint.get("attempts") or {}
        for attempt in attempts.get(config_id) or []:
            if not isinstance(attempt, dict):
                continue
            norm, uncertain = normalize_timestamps(
                {
                    "started_at": attempt.get("started_at"),
                    "completed_at": attempt.get("completed_at"),
                }
            )
            clean = cleanup.get(config_id)
            record = {
                "configuration_id": config_row_id,
                "attempt_number": int(attempt.get("attempt", 0)),
                "state": attempt.get("state"),
                "benchmark_run_id": attempt.get("benchmark_run_id"),
                "runtime_run_id": attempt.get("runtime_run_id"),
                "started_at": attempt.get("started_at"),
                "completed_at": attempt.get("completed_at"),
                "normalized_started_at": norm.get("started_at"),
                "normalized_completed_at": norm.get("completed_at"),
                "timezone_uncertainty": 1 if uncertain else 0,
                "error": attempt.get("error"),
                "error_classification": attempt.get("error_classification"),
                "cleanup_verified": 1 if clean is True else 0 if clean is False else None,
                "evidence_references": attempt.get("evidence_paths"),
            }
            self.repository.upsert_matrix_attempt(record)

    def _reconcile_metrics(
        self,
        config_id: str,
        stored: dict[str, Any],
        result_entry: dict[str, Any],
        benchmark_refs: dict[str, Any],
        benchmark_dirs: list[Path],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        metrics: dict[str, Any] = {}
        provenance: dict[str, str] = {}
        for field in _MATRIX_METRIC_FIELDS:
            value = stored.get(field)
            if value is None:
                value = result_entry.get(field)
            if value is not None:
                metrics[field] = value
                provenance[field] = "matrix"
            else:
                metrics[field] = None

        benchmark_run_id = (
            stored.get("benchmark_run_id")
            or result_entry.get("benchmark_run_id")
            or benchmark_refs.get(config_id)
        )
        if benchmark_run_id is None:
            return metrics, provenance

        benchmark_dir = self._find_benchmark_dir(benchmark_run_id, benchmark_dirs)
        if benchmark_dir is None:
            benchmark_dir = self._resolve_benchmark_dir_from_reference(benchmark_run_id)

        if benchmark_dir is None:
            return metrics, provenance

        statistics = self._read_optional_json(benchmark_dir, "statistics.json") or {}
        benchmark = self._read_optional_json(benchmark_dir, "benchmark.json") or {}
        for field, (source_field, mode) in _RECONCILIATION_MAP.items():
            if metrics.get(field) is not None:
                continue
            raw = statistics.get(source_field)
            if raw is None:
                continue
            if mode == "seconds_to_ms":
                metrics[field] = raw * 1000.0
            elif mode == "int":
                metrics[field] = int(raw)
            else:
                metrics[field] = raw
            provenance[field] = "benchmark"

        if metrics.get("duration_seconds") is None:
            duration = benchmark.get("duration_seconds")
            if duration is not None:
                metrics["duration_seconds"] = duration
                provenance["duration_seconds"] = "benchmark"
        return metrics, provenance

    def _check_inconsistency(
        self,
        report: ImportReport,
        matrix_run_id: str,
        config_id: str,
        state: str | None,
        result_entry: dict[str, Any],
        stored: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        result_state = result_entry.get("state")
        if result_state is not None and state is not None and result_state != state:
            report.add_inconsistency(
                matrix_run_id,
                config_id,
                f"state mismatch: checkpoint={state}, matrix-results={result_state}",
            )
            return
        # Report metric disagreements when both sources record a value.
        for field in _MATRIX_METRIC_FIELDS:
            stored_value = stored.get(field)
            result_value = result_entry.get(field)
            if (
                stored_value is not None
                and result_value is not None
                and stored_value != result_value
            ):
                report.add_inconsistency(
                    matrix_run_id,
                    config_id,
                    f"metric mismatch for {field}: checkpoint={stored_value}, "
                    f"matrix-results={result_value}",
                )
                break

    def _find_benchmark_dir(self, run_id: str, benchmark_dirs: list[Path]) -> Path | None:
        for directory in benchmark_dirs:
            try:
                benchmark = self._read_optional_json(directory, "benchmark.json")
            except Exception:
                continue
            if benchmark and benchmark.get("run_id") == run_id:
                return directory
        return None

    def _resolve_benchmark_dir_from_reference(self, run_id: str) -> Path | None:
        # Search sibling benchmark directories under the source root by run id.
        base = self.source_root / "benchmarks"
        if not base.is_dir():
            return None
        for directory in sorted(base.iterdir()):
            if not directory.is_dir() or not directory.name.endswith(f"-{run_id}"):
                continue
            if (directory / "benchmark.json").exists():
                return directory
        return None

    def _benchmark_cleanup_verified(
        self,
        config_id: str,
        benchmark_refs: dict[str, Any],
        benchmark_dirs: list[Path],
    ) -> bool | None:
        run_id = benchmark_refs.get(config_id)
        if run_id is None:
            return None
        directory = self._find_benchmark_dir(run_id, benchmark_dirs)
        if directory is None:
            directory = self._resolve_benchmark_dir_from_reference(run_id)
        if directory is None:
            return None
        benchmark = self._read_optional_json(directory, "benchmark.json") or {}
        cleanup = benchmark.get("cleanup_verification")
        if not isinstance(cleanup, dict):
            return None
        checks = [
            cleanup.get("process_exit_verified"),
            cleanup.get("process_group_cleanup_verified"),
            cleanup.get("port_release_verified"),
        ]
        if all(v is True for v in checks):
            return True
        return False

    def _merge_overrides(
        self, baseline: dict[str, Any], overrides: dict[str, Any]
    ) -> dict[str, Any]:
        merged = dict(baseline)
        parameters = dict(merged.get("parameters") or {})
        parameters.update(overrides or {})
        merged["parameters"] = parameters
        return merged

    def _record_matrix_evidence(self, matrix_dir: Path, matrix_run_id: str) -> None:
        for artifact in (
            "matrix-definition.json",
            "baseline-configuration.json",
            "execution-plan.json",
            "checkpoint.json",
            "matrix-results.json",
            "environment.json",
            "report.md",
        ):
            path = matrix_dir / artifact
            if path.is_file():
                self.repository.record_evidence_reference(
                    ENTITY_KIND_MATRIX,
                    matrix_run_id,
                    artifact.removesuffix(".json").removesuffix(".md"),
                    self._relative(path),
                    self._source_root_id,
                    availability="present",
                )

    # ------------------------------------------------------------------
    # Context import (BENCH-006)
    # ------------------------------------------------------------------
    def _import_context_dir(self, run_dir: Path, report: ImportReport) -> None:
        try:
            context = self._read_optional_json(run_dir, "context.json")
            if context is None:
                report.record(ENTITY_KIND_CONTEXT, run_dir.name, EntityStatus.SKIPPED.value)
                return

            run_id = str(context.get("run_id") or run_dir.name.rsplit("-", 1)[-1])
            model_name = str(context.get("model") or "")
            mode = str(context.get("mode") or "")
            dataset = context.get("dataset") or {}
            statistics = context.get("statistics") or {}
            config = context.get("config") or {}

            source_timestamps = {
                "started_at": context.get("started_at"),
                "completed_at": context.get("completed_at"),
            }
            normalized, uncertain = normalize_timestamps(source_timestamps)

            record = {
                "context_run_id": run_id,
                "source_identity": content_fingerprint(
                    {
                        "kind": "context",
                        "run_id": run_id,
                        "model": model_name,
                        "mode": mode,
                        "started_at": context.get("started_at"),
                    }
                ),
                "runtime_run_id": context.get("runtime_run_id"),
                "mode": mode,
                "status": context.get("status"),
                "model_name": model_name,
                "dataset_fingerprint": dataset.get("dataset_fingerprint"),
                "generator_version": dataset.get("generator_version"),
                "dataset_seed": dataset.get("dataset_seed"),
                "planned_cases": statistics.get("planned_cases"),
                "attempted_cases": statistics.get("attempted_cases"),
                "success_cases": statistics.get("success_cases"),
                "skipped_cases": statistics.get("skipped_cases"),
                "failed_cases": statistics.get("failed_cases"),
                "evaluated_cases": statistics.get("evaluated_cases"),
                "context_overflow_count": statistics.get("context_overflow_count"),
                "exact_match_accuracy": statistics.get("exact_match_accuracy"),
                "needle_retrieval_accuracy": statistics.get("needle_retrieval_accuracy"),
                "complete_retrieval_accuracy": statistics.get("complete_retrieval_accuracy"),
                "execution_success_rate": statistics.get("execution_success_rate"),
                "context_config": config if config else None,
                "source_timestamps": source_timestamps,
                "normalized_started_at": normalized.get("started_at"),
                "normalized_completed_at": normalized.get("completed_at"),
                "timezone_uncertainty": 1 if uncertain else 0,
                "source_fingerprint": "",
            }
            record["source_fingerprint"] = self._fingerprint(record)

            if not self.dry_run:
                status, context_id = self.repository.upsert_context_run(record)
                self._import_context_cases(context_id, run_dir, context)
                self._record_context_evidence(run_dir, run_id)
            else:
                status = EntityStatus.INSERTED.value
            report.record(ENTITY_KIND_CONTEXT, run_id, status)
        except Exception as exc:
            report.errors.append({"source": str(run_dir), "error": str(exc)})
            report.record(ENTITY_KIND_CONTEXT, run_dir.name, EntityStatus.FAILED.value, str(exc))

    def _import_context_cases(
        self, context_id: int, run_dir: Path, context: dict[str, Any]
    ) -> None:
        cases = context.get("cases") or []
        if not isinstance(cases, list):
            return
        for case in cases:
            if not isinstance(case, dict):
                continue
            evaluation = case.get("evaluation")
            truncation = case.get("truncation") or {}
            record = {
                "context_id": context_id,
                "case_id": case.get("case_id"),
                "execution_id": case.get("execution_id") or case.get("case_id"),
                "target_prompt_tokens": case.get("target_prompt_tokens"),
                "needle_position": case.get("requested_position"),
                "retrieval_mode": case.get("retrieval_mode"),
                "repetition": case.get("repetition"),
                "state": case.get("state"),
                "requested_prompt_tokens": case.get("requested_prompt_tokens"),
                "actual_prompt_tokens": case.get("actual_prompt_tokens"),
                "prompt_token_delta": case.get("prompt_token_delta"),
                "tokenizer_available": 1
                if case.get("tokenizer_available") is True
                else 0
                if case.get("tokenizer_available") is False
                else None,
                "exact_tokenization": 1
                if case.get("exact_tokenization") is True
                else 0
                if case.get("exact_tokenization") is False
                else None,
                "configured_context": case.get("configured_context"),
                "effective_context_capacity": case.get("effective_context_capacity"),
                "context_budget_ok": 1
                if case.get("context_budget_ok") is True
                else 0
                if case.get("context_budget_ok") is False
                else None,
                "skip_reason": case.get("skip_reason"),
                "actual_normalized_position": case.get("actual_normalized_position"),
                "placement_deviation": case.get("placement_deviation"),
                "position_verification": case.get("position_verification"),
                "needle_correct": (
                    evaluation.get("needle_correct") if isinstance(evaluation, dict) else None
                ),
                "needle_expected": (
                    evaluation.get("needle_expected") if isinstance(evaluation, dict) else None
                ),
                "complete": 1
                if isinstance(evaluation, dict) and evaluation.get("complete") is True
                else 0
                if isinstance(evaluation, dict) and evaluation.get("complete") is False
                else None,
                "exact_match": 1
                if isinstance(evaluation, dict) and evaluation.get("exact_match") is True
                else 0
                if isinstance(evaluation, dict) and evaluation.get("exact_match") is False
                else None,
                "truncation_status": (
                    truncation.get("status") if isinstance(truncation, dict) else None
                ),
                "evaluation": evaluation if evaluation else None,
                "error": case.get("error"),
                "error_classification": case.get("error_classification"),
                "evidence_references": case.get("evidence_references"),
            }
            self.repository.upsert_context_case(record)

    def _record_context_evidence(self, run_dir: Path, run_id: str) -> None:
        for artifact in (
            "context.json",
            "plan.json",
            "dataset-manifest.json",
            "cases.json",
            "report.md",
        ):
            path = run_dir / artifact
            if path.is_file():
                self.repository.record_evidence_reference(
                    ENTITY_KIND_CONTEXT,
                    run_id,
                    artifact.removesuffix(".json").removesuffix(".md"),
                    self._relative(path),
                    self._source_root_id,
                    availability="present",
                )

    def _record_import_history(self, report: ImportReport) -> None:
        record = {
            "import_execution_id": report.import_execution_id,
            "source_directory": report.source_directory,
            "start_timestamp": report.started_at,
            "completion_timestamp": datetime.now(UTC).isoformat(),
            "discovered_count": report.discovered,
            "inserted_count": report.inserted,
            "updated_count": report.updated,
            "unchanged_count": report.unchanged,
            "skipped_count": report.skipped,
            "conflict_count": report.conflicts,
            "failed_count": report.failed,
            "final_status": report.final_status,
        }
        self.repository.insert_import_history(record)

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _fingerprint(record: dict[str, Any]) -> str:
        payload = {
            k: v for k, v in record.items() if k not in {"source_identity", "source_fingerprint"}
        }
        return content_fingerprint(payload)

    @staticmethod
    def _fingerprint_value(value: Any) -> Any:
        if value in {None, "not_collected", "error"}:
            return None
        return value

    @staticmethod
    def _cleanup_from_lifecycle(lifecycle: dict[str, Any] | None) -> dict[str, Any] | None:
        if not lifecycle:
            return None
        cleanup = {
            "process_exit_verified": lifecycle.get("process_exit_verified"),
            "process_group_cleanup_verified": lifecycle.get("process_group_cleanup_verified"),
            "port_release_verified": lifecycle.get("port_release_verified"),
        }
        return cleanup if any(v is not None for v in cleanup.values()) else None

    @staticmethod
    def _hardware_from_environment(environment: dict[str, Any]) -> dict[str, Any] | None:
        hardware = {}
        if environment.get("os"):
            hardware["os"] = environment["os"]
        if environment.get("architecture"):
            hardware["architecture"] = environment["architecture"]
        if environment.get("model"):
            hardware["model"] = environment["model"]
        return hardware or None

    @staticmethod
    def _config_from_reproducibility(benchmark: dict[str, Any]) -> dict[str, Any]:
        repro = benchmark.get("reproducibility") or {}
        return {
            "benchmark": repro.get("effective_benchmark_config") or {},
            "runtime": {"binary": repro.get("runtime_binary")},
            "model": repro.get("model") or {},
            "parameters": {},
        }

    @staticmethod
    def _metric_availability(metrics: dict[str, Any]) -> dict[str, str]:
        availability: dict[str, str] = {}
        for name, value in metrics.items():
            if value is None:
                availability[name] = "unavailable_in_evidence"
        return availability

    @staticmethod
    def _attempt_value(attempts: dict[str, Any], config_id: str, key: str) -> Any:
        entries = attempts.get(config_id) or []
        for entry in entries:
            if isinstance(entry, dict) and entry.get(key) is not None:
                return entry[key]
        return None

    @staticmethod
    def _nested(mapping: Any, *keys: str) -> Any:
        current = mapping
        for key in keys:
            if not isinstance(current, dict):
                return None
            current = current.get(key)
        return current

    def _read_optional_json(self, directory: Path, filename: str) -> Any:
        path = directory / filename
        if not path.is_file():
            return None
        return parse_json_text(path.read_text(encoding="utf-8"), where=str(path))


__all__ = ["ImportError", "ImportReport", "Importer"]
