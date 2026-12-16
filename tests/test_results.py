"""Tests for the results storage, import, query, comparison and reporting subsystem.

BENCH-005 — Results and Reporting.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_benchkit.cli import app
from llm_benchkit.results import (
    ComparisonStatus,
    Database,
    Importer,
    Repository,
    UnsupportedSchemaVersionError,
    compare_records,
)
from llm_benchkit.results.charts import (
    ChartError,
    bar_chart_svg,
    comparison_chart_svg,
    grouped_bar_chart_svg,
)
from llm_benchkit.results.database import is_database_file
from llm_benchkit.results.exporters import (
    ExportError,
    export_csv,
    export_json,
    export_markdown_table,
    export_rows,
)
from llm_benchkit.results.models import (
    SCHEMA_VERSION,
    canonical_json,
    content_fingerprint,
    decode_record,
    normalize_timestamp,
    parse_json_text,
    validate_finite_numbers,
)
from llm_benchkit.results.query import QueryError, sql_where, validate_sort
from llm_benchkit.results.reporting import render_html_report, render_markdown_report

runner = CliRunner()


# ---------------------------------------------------------------------------
# Synthetic evidence builders
# ---------------------------------------------------------------------------


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def make_runtime_evidence(
    root: Path, run_id: str, *, model: str = "test-model", status: str = "SUCCESS", tz: bool = False
) -> Path:
    directory = root / "runtime" / f"20261215-120000-{run_id}"
    started = "2026-12-15T12:00:00+00:00" if tz else "2026-12-15T12:00:00"
    ready = "2026-12-15T12:01:00+00:00" if tz else "2026-12-15T12:01:00"
    _write(
        directory / "lifecycle.json",
        {
            "run_id": run_id,
            "model_name": model,
            "runtime_binary": "/usr/bin/llama-server",
            "runtime_version": "version: 1.0",
            "overall_status": status,
            "start_timestamp": started,
            "readiness_timestamp": ready,
            "startup_duration": 1.5,
            "shutdown_duration": 0.5,
            "process_exit_verified": True,
            "process_group_cleanup_verified": True,
            "port_release_verified": True,
        },
    )
    _write(directory / "arguments.json", ["/usr/bin/llama-server", "--port", "18060"])
    _write(
        directory / "configuration.json",
        {
            "model": {"name": model, "path": "/tmp/model.gguf"},
            "runtime": {"binary": "/usr/bin/llama-server"},
        },
    )
    return directory


def make_benchmark_evidence(  # ruff: ignore[too-many-parameters]
    root: Path,
    run_id: str,
    *,
    model: str = "test-model",
    mode: str = "quick",
    suite: str = "performance",
    status: str = "SUCCESS",
    duration: float = 10.0,
    with_statistics: bool = True,
    tz: bool = False,
    runtime_run_id: str = "aaaa1111",
) -> Path:
    directory = root / "benchmarks" / f"20261215-130000-{run_id}"
    started = "2026-12-15T13:00:00+00:00" if tz else "2026-12-15T13:00:00"
    completed = "2026-12-15T13:01:00+00:00" if tz else "2026-12-15T13:01:00"
    _write(
        directory / "benchmark.json",
        {
            "run_id": run_id,
            "suite": suite,
            "mode": mode,
            "status": status,
            "runtime_run_id": runtime_run_id,
            "model": model,
            "started_at": started,
            "completed_at": completed,
            "duration_seconds": duration,
            "backend": "llama.cpp",
            "cleanup_verification": {
                "process_exit_verified": True,
                "process_group_cleanup_verified": True,
                "port_release_verified": True,
            },
        },
    )
    if with_statistics:
        _write(
            directory / "statistics.json",
            {
                "mean_decode_tps": 20.0,
                "mean_prefill_tps": 25.0,
                "effective_decode_tps": 19.5,
                "mean_ttft_ms": 1000.0,
                "mean_end_to_end_s": 11.0,
                "mean_generated_tokens": 256.0,
                "total_generated_tokens": 512,
                "successful_count": 2,
                "failed_count": 0,
                "sample_count": 2,
            },
        )
    _write(
        directory / "configuration.json",
        {
            "model": {"name": model},
            "runtime": {"binary": "/usr/bin/llama-server"},
            "benchmark": {"max_tokens": 256, "repetitions": 2},
        },
    )
    _write(
        directory / "fingerprints.json",
        {"model_shards": "model-fp", "runtime_binary": "runtime-fp"},
    )
    _write(
        directory / "environment.json",
        {"os": "Linux", "architecture": "x86_64", "model": "test-cpu"},
    )
    _write(
        directory / "samples.json",
        [
            {
                "sample_id": "s1",
                "phase": "measured",
                "sequence": 0,
                "status": "success",
                "prompt_tokens": 10,
                "generated_tokens": 256,
                "ttft_ms": 1000.0,
                "end_to_end_ms": 11000.0,
                "stop_reason": "limit",
            },
            {
                "sample_id": "s2",
                "phase": "measured",
                "sequence": 1,
                "status": "success",
                "prompt_tokens": 10,
                "generated_tokens": 256,
                "ttft_ms": 1000.0,
                "end_to_end_ms": 11000.0,
                "stop_reason": "limit",
            },
        ],
    )
    return directory


def make_matrix_evidence(  # ruff: ignore[too-many-parameters]
    root: Path,
    matrix_run_id: str,
    *,
    configs: list[tuple[str, dict]],
    results: dict | None = None,
    refs: dict | None = None,
    state: str = "SUCCESS",
    include_matrix_results: bool = False,
) -> Path:
    """Create a matrix evidence directory.

    ``configs`` is a list of ``(configuration_id, overrides)`` tuples.
    ``results`` maps configuration_id to a stored metric dict.
    ``refs`` maps configuration_id to the referenced benchmark run id.
    """
    directory = root / "matrices" / matrix_run_id
    results = results or {}
    refs = refs or {}
    config_ids = [cid for cid, _ in configs]
    checkpoint = {
        "matrix_run_id": matrix_run_id,
        "matrix_name": matrix_run_id.split("-", maxsplit=1)[0],
        "matrix_definition_fingerprint": "def-fp",
        "baseline_configuration_fingerprint": "base-fp",
        "matrix_state": state,
        "created_at": "2026-12-15T14:00:00+00:00",
        "updated_at": "2026-12-15T14:05:00+00:00",
        "completed_at": "2026-12-15T14:05:00+00:00",
        "configuration_ids": config_ids,
        "configuration_states": dict.fromkeys(config_ids, state),
        "configuration_results": results,
        "attempts": {
            cid: [
                {
                    "attempt": 0,
                    "state": state,
                    "benchmark_run_id": refs.get(cid),
                    "started_at": "2026-12-15T14:00:00+00:00",
                    "completed_at": "2026-12-15T14:05:00+00:00",
                }
            ]
            for cid in config_ids
        },
        "cleanup_verification": dict.fromkeys(config_ids, True),
        "benchmark_run_references": refs,
        "execution_plan": {
            "configurations": [
                {"id": {"hash": cid}, "overrides": overrides} for cid, overrides in configs
            ],
        },
    }
    _write(directory / "checkpoint.json", checkpoint)
    _write(directory / "baseline-configuration.json", {"parameters": {"threads": 4}})
    if include_matrix_results:
        _write(
            directory / "matrix-results.json",
            {
                "matrix_run_id": matrix_run_id,
                "matrix_name": matrix_run_id.split("-", maxsplit=1)[0],
                "counts": {"total": len(config_ids), "successful": len(config_ids)},
                "execution_order": config_ids,
                "configurations": [
                    {"id": {"hash": cid}, "state": state, "overrides": overrides}
                    for cid, overrides in configs
                ],
            },
        )
    return directory


def import_source(source: Path, db: Path) -> Importer:
    database = Database(db)
    database.initialize()
    importer = Importer(source, Repository(database), dry_run=False)
    importer.run()
    database.close()
    return importer


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def test_canonical_json_is_deterministic():
    """AC: deterministic serialization for fingerprinting."""
    assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


def test_content_fingerprint_stable_and_sensitive():
    """AC: stable fingerprint; different content changes it."""
    assert content_fingerprint({"a": 1}) == content_fingerprint({"a": 1})
    assert content_fingerprint({"a": 1}) != content_fingerprint({"a": 2})


def test_normalize_timestamp_handles_naive_and_aware():
    """AC: naive timestamps are flagged uncertain, aware timestamps normalize to UTC."""
    assert normalize_timestamp("2026-12-15T12:00:00") == (None, False)
    assert normalize_timestamp("2026-12-15T12:00:00+00:00") == ("2026-12-15T12:00:00+00:00", True)
    assert normalize_timestamp(None) == (None, False)


def test_validate_finite_numbers_rejects_nan():
    """AC: non-finite numeric values are rejected before storage."""
    with pytest.raises(ValueError):
        validate_finite_numbers({"x": float("nan")})
    with pytest.raises(ValueError):
        validate_finite_numbers([float("inf")])
    # Booleans and finite numbers are allowed.
    validate_finite_numbers({"ok": 1.0, "flag": True})


def test_parse_json_text_rejects_nan_literal():
    """AC: NaN/Infinity JSON literals are rejected."""
    with pytest.raises(ValueError):
        parse_json_text('{"x": NaN}')
    assert parse_json_text('{"x": 1}') == {"x": 1}


def test_decode_record_roundtrips_json_columns():
    """AC: JSON-encoded columns decode back into structured values."""
    record = {"id": 1, "effective_config": '{"parameters": {"threads": 4}}', "plain": 5}
    decoded = decode_record(record)
    assert decoded["effective_config"] == {"parameters": {"threads": 4}}
    assert decoded["plain"] == 5


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------


def test_database_initialize_is_idempotent(tmp_path: Path):
    """AC: init creates schema version 1 and is idempotent."""
    db_path = tmp_path / "benchkit.sqlite3"
    database = Database(db_path)
    database.initialize()
    assert database.schema_version() == SCHEMA_VERSION
    database.close()

    database = Database(db_path)
    database.initialize()
    assert database.schema_version() == SCHEMA_VERSION
    database.close()


def test_database_rejects_newer_schema(tmp_path: Path):
    """AC: a newer schema version is rejected without modification."""
    db_path = tmp_path / "benchkit.sqlite3"
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA user_version = 999")
    connection.close()

    database = Database(db_path)
    with pytest.raises(UnsupportedSchemaVersionError):
        database.initialize()
    database.close()


def test_is_database_file(tmp_path: Path):
    """AC: SQLite header detection works."""
    db_path = tmp_path / "benchkit.sqlite3"
    Database(db_path).initialize()
    assert is_database_file(db_path) is True
    plain = tmp_path / "plain.txt"
    plain.write_text("not a database")
    assert is_database_file(plain) is False
    assert is_database_file(tmp_path / "missing") is False


# ---------------------------------------------------------------------------
# Query filters and sorting
# ---------------------------------------------------------------------------


def test_sql_where_builds_parameterized_clause():
    """AC: SQL filters are parameterized and validated."""
    where, params = sql_where("benchmark", {"model": "m", "mode": "quick"})
    assert where == " WHERE model_name = ? AND mode = ?"
    assert params == ["m", "quick"]


def test_sql_where_rejects_unknown_filter():
    """AC: unknown filter keys are rejected."""
    with pytest.raises(QueryError):
        sql_where("benchmark", {"nope": 1})


def test_validate_sort_rejects_unknown_key():
    """AC: sort keys are allowlisted."""
    assert validate_sort("benchmark", "generation_throughput") == "generation_throughput"
    assert validate_sort("benchmark", "-duration_seconds") == "-duration_seconds"
    with pytest.raises(QueryError):
        validate_sort("benchmark", "unknown_column")


# ---------------------------------------------------------------------------
# Import and repository
# ---------------------------------------------------------------------------


def test_import_runtime_benchmark_and_matrix(tmp_path: Path):
    """AC: import covers runtime, benchmark and matrix evidence."""
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "run1")
    make_benchmark_evidence(source, "bench1", runtime_run_id="run1")
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={"cfg0001": {"generation_throughput": 20.0}},
        refs={"cfg0001": "bench1"},
    )

    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    database = Database(db_path)
    database.connect(create=False)
    repository = Repository(database)
    assert repository.count_entities("runtime") == 1
    assert repository.count_entities("benchmark") == 1
    assert repository.count_entities("matrix") == 1
    assert repository.count_entities("matrix_config") == 1
    database.close()


def test_import_is_idempotent(tmp_path: Path):
    """AC: re-importing unchanged evidence reports no changes."""
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "run1")
    make_benchmark_evidence(source, "bench1")
    db_path = tmp_path / "benchkit.sqlite3"

    database = Database(db_path)
    database.initialize()
    repository = Repository(database)
    report = Importer(source, repository).run()
    assert report.inserted == 2
    assert report.unchanged == 0
    database.close()

    database = Database(db_path)
    database.connect(create=False)
    repository = Repository(database)
    report = Importer(source, repository).run()
    assert report.inserted == 0
    assert report.unchanged == 2
    assert repository.count_entities("runtime") == 1
    database.close()


def test_import_preserves_nulls(tmp_path: Path):
    """AC: missing metrics stay NULL, never default to zero."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench-nostats", with_statistics=False)
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    database = Database(db_path)
    database.connect(create=False)
    repository = Repository(database)
    record = repository.get_benchmark_run("bench-nostats")
    assert record is not None
    assert record["generation_throughput"] is None
    assert record["end_to_end_ms"] is None
    database.close()


def test_source_identity_is_path_independent(tmp_path: Path):
    """AC: the source identity fingerprint excludes the filesystem path."""
    source_a = tmp_path / "a"
    source_b = tmp_path / "b"
    make_benchmark_evidence(source_a, "bench1")
    make_benchmark_evidence(source_b, "bench1")

    db_a = tmp_path / "a.sqlite3"
    db_b = tmp_path / "b.sqlite3"
    import_source(source_a, db_a)
    import_source(source_b, db_b)

    database = Database(db_a)
    database.connect(create=False)
    record_a = Repository(database).get_benchmark_run("bench1")
    database.close()
    database = Database(db_b)
    database.connect(create=False)
    record_b = Repository(database).get_benchmark_run("bench1")
    database.close()

    assert record_a["source_identity"] == record_b["source_identity"]


def test_metric_reconciliation_from_benchmark_statistics(tmp_path: Path):
    """AC: historical matrices without stored metrics reconcile from statistics.json."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={},  # historical: no stored metrics
        refs={"cfg0001": "bench1"},
    )
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    database = Database(db_path)
    database.connect(create=False)
    repository = Repository(database)
    rows = repository.list_entities("matrix_config")
    record = rows[0]
    assert record["generation_throughput"] == 20.0
    assert record["prompt_throughput"] == 25.0
    assert record["ttft_ms"] == 1000.0
    assert record["end_to_end_ms"] == 11000.0
    assert record["generated_tokens"] == 256
    assert record["metrics_provenance"]["generation_throughput"] == "benchmark"
    database.close()


def test_matrix_metrics_use_checkpoint_first(tmp_path: Path):
    """AC: corrected matrices preserve stored metrics with matrix provenance."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    stored = {
        "generation_throughput": 24.5,
        "prompt_throughput": 26.0,
        "ttft_ms": 1057.0,
        "end_to_end_ms": 11544.0,
        "duration_seconds": 114.0,
        "generated_tokens": 256,
    }
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={"cfg0001": stored},
        refs={"cfg0001": "bench1"},
    )
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    database = Database(db_path)
    database.connect(create=False)
    repository = Repository(database)
    record = repository.list_entities("matrix_config")[0]
    assert record["generation_throughput"] == 24.5
    assert record["metrics_provenance"]["generation_throughput"] == "matrix"
    database.close()


def test_import_detects_metric_inconsistency(tmp_path: Path):
    """AC: conflicting checkpoint and matrix-results metrics are reported."""
    source = tmp_path / "evidence"
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={"cfg0001": {"generation_throughput": 20.0}},
        include_matrix_results=True,
    )
    # Overwrite matrix-results with a conflicting value.
    matrix_results_path = source / "matrices" / "demo-1" / "matrix-results.json"
    payload = json.loads(matrix_results_path.read_text())
    payload["configurations"][0]["generation_throughput"] = 99.0
    matrix_results_path.write_text(json.dumps(payload))

    db_path = tmp_path / "benchkit.sqlite3"
    database = Database(db_path)
    database.initialize()
    report = Importer(source, Repository(database)).run()
    database.close()
    assert report.inconsistencies


def test_import_dry_run_does_not_write(tmp_path: Path):
    """AC: a dry run never creates the database file."""
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "run1")
    db_path = tmp_path / "benchkit.sqlite3"

    report = Importer(source, None, dry_run=True).run()
    assert report.dry_run is True
    assert report.discovered == 1
    assert not db_path.exists()


def test_import_source_missing_is_failed(tmp_path: Path):
    """AC: a missing source directory yields a failed report."""
    report = Importer(tmp_path / "does-not-exist", None, dry_run=True).run()
    assert report.final_status == "failed"
    assert report.errors


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _benchmark_record(**overrides):
    base = {
        "benchmark_run_id": "bench1",
        "model_name": "test-model",
        "model_fingerprint": "model-fp",
        "backend": "llama.cpp",
        "suite": "performance",
        "mode": "quick",
        "hardware": {"os": "Linux", "architecture": "x86_64"},
        "effective_config": {"parameters": {"threads": 4}},
        "generation_throughput": 20.0,
        "prompt_throughput": 25.0,
        "ttft_ms": 1000.0,
        "end_to_end_ms": 11000.0,
        "duration_seconds": 10.0,
        "timezone_uncertainty": 0,
    }
    base.update(overrides)
    return base


def test_compare_comparable_single_controlled_difference():
    """AC: identical model with a single controlled difference is comparable."""
    left = _benchmark_record(benchmark_run_id="a", effective_config={"parameters": {"threads": 4}})
    right = _benchmark_record(benchmark_run_id="b", effective_config={"parameters": {"threads": 8}})
    result = compare_records(left, right, kind="benchmark")
    assert result.status == ComparisonStatus.COMPARABLE.value
    assert result.controlled_differences == ["threads"]


def test_compare_not_comparable_different_model():
    """AC: different models are not comparable."""
    left = _benchmark_record(model_name="model-a")
    right = _benchmark_record(model_name="model-b")
    result = compare_records(left, right, kind="benchmark")
    assert result.status == ComparisonStatus.NOT_COMPARABLE.value
    assert any("model_name" in reason for reason in result.reasons)


def test_compare_warns_on_timezone_uncertainty():
    """AC: timezone uncertainty produces a warning, not a hard failure."""
    left = _benchmark_record()
    right = _benchmark_record(benchmark_run_id="b", timezone_uncertainty=1)
    result = compare_records(left, right, kind="benchmark")
    assert result.status == ComparisonStatus.COMPARABLE_WITH_WARNINGS.value
    assert any("timezone" in warning for warning in result.warnings)


def test_compare_insufficient_evidence():
    """AC: no common metrics yields insufficient evidence."""
    left = _benchmark_record(
        generation_throughput=None,
        prompt_throughput=None,
        ttft_ms=None,
        end_to_end_ms=None,
        duration_seconds=None,
    )
    right = _benchmark_record(
        benchmark_run_id="b",
        generation_throughput=None,
        prompt_throughput=None,
        ttft_ms=None,
        end_to_end_ms=None,
        duration_seconds=None,
    )
    result = compare_records(left, right, kind="benchmark")
    assert result.status == ComparisonStatus.INSUFFICIENT_EVIDENCE.value


def test_compare_computes_deltas():
    """AC: per-metric deltas and percent change are computed."""
    left = _benchmark_record(generation_throughput=20.0)
    right = _benchmark_record(benchmark_run_id="b", generation_throughput=25.0)
    result = compare_records(left, right, kind="benchmark")
    generation = next(m for m in result.metrics if m.name == "generation_throughput")
    assert generation.delta == pytest.approx(5.0)
    assert generation.pct_change == pytest.approx(25.0)


def test_compare_rejects_unknown_kind():
    """AC: comparison only supports benchmark and matrix_config kinds."""
    with pytest.raises(Exception):
        compare_records(_benchmark_record(), _benchmark_record(), kind="runtime")


# ---------------------------------------------------------------------------
# Exporters
# ---------------------------------------------------------------------------


def test_export_json_is_deterministic():
    """AC: JSON export is deterministic."""
    rows = [{"b": 1, "a": 2}]
    assert export_json(rows) == export_json(rows)


def test_export_csv_has_header_and_rows():
    """AC: CSV export includes a header and one row per record."""
    rows = [{"benchmark_run_id": "b1", "generation_throughput": 20.0}]
    text = export_csv(rows)
    lines = text.splitlines()
    assert lines[0] == "benchmark_run_id,generation_throughput"
    assert lines[1] == "b1,20.0"


def test_export_markdown_table():
    """AC: Markdown export produces a pipe table."""
    rows = [{"benchmark_run_id": "b1", "mode": "quick"}]
    text = export_markdown_table(rows)
    assert "| benchmark_run_id | mode |" in text
    assert "| b1 | quick |" in text


def test_export_rows_rejects_unknown_format():
    """AC: unknown export formats are rejected."""
    with pytest.raises(ExportError):
        export_rows([{"a": 1}], "xml")


def test_export_null_and_float_formatting():
    """AC: nulls render as a dash and floats use compact notation."""
    text = export_markdown_table([{"x": None, "y": 20.0, "z": True}])
    assert "-" in text
    assert "20" in text
    assert "true" in text


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def test_bar_chart_svg_is_standalone():
    """AC: bar chart is a self-contained SVG document."""
    svg = bar_chart_svg(["a", "b"], [1.0, 2.0], title="t")
    assert svg.strip().startswith("<svg")
    assert svg.strip().endswith("</svg>")
    assert "http://" not in svg.replace("http://www.w3.org/2000/svg", "")
    assert "<script" not in svg


def test_grouped_bar_chart_requires_equal_lengths():
    """AC: grouped chart validates input lengths."""
    with pytest.raises(ChartError):
        grouped_bar_chart_svg(["a"], [1.0], [2.0, 3.0])


def test_bar_chart_rejects_empty_input():
    """AC: an empty chart is rejected cleanly."""
    with pytest.raises(ChartError):
        bar_chart_svg([], [])


def test_comparison_chart_from_result():
    """AC: a comparison result renders into a chart."""
    left = _benchmark_record()
    right = _benchmark_record(benchmark_run_id="b", generation_throughput=25.0)
    result = compare_records(left, right, kind="benchmark")
    svg = comparison_chart_svg(result, title="c")
    assert "<svg" in svg


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def test_markdown_report_contains_summary():
    """AC: Markdown report includes title and summary."""
    data = {
        "title": "Test report",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "database": "/tmp/x.sqlite3",
        "summary": {"benchmark_runs": 3},
        "benchmarks": [],
        "comparisons": [],
    }
    text = render_markdown_report(data)
    assert "# Test report" in text
    assert "Benchmark Runs:** 3" in text


def test_html_report_is_standalone():
    """AC: HTML report has no external resource references."""
    data = {
        "title": "Test",
        "generated_at": "",
        "database": "",
        "summary": {"benchmark_runs": 1},
        "benchmarks": [{"benchmark_run_id": "b1", "mode": "quick"}],
        "comparisons": [],
        "charts": [{"title": "c", "svg": "<svg></svg>"}],
    }
    html = render_html_report(data)
    assert "<!DOCTYPE html>" in html
    assert "<style>" in html
    assert "<svg></svg>" in html
    # No external scripts, stylesheets or images.
    assert "<script" not in html
    assert 'src="http' not in html
    assert 'href="http' not in html


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_cli(*args: str):
    return runner.invoke(app, ["results", *args])


def test_cli_init_and_import_roundtrip(tmp_path: Path):
    """AC: init then import then list flow works end to end."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db_path = tmp_path / "benchkit.sqlite3"

    init = _run_cli("init", "--db", str(db_path), "--json")
    assert init.exit_code == 0
    payload = json.loads(init.stdout)
    assert payload["created"] is True
    assert payload["schema_version"] == SCHEMA_VERSION

    import_result = _run_cli("import", "--source", str(source), "--db", str(db_path), "--json")
    assert import_result.exit_code == 0
    report = json.loads(import_result.stdout)
    assert report["counts"]["inserted"] == 1

    list_result = _run_cli("list", "benchmark", "--db", str(db_path), "--json")
    assert list_result.exit_code == 0
    rows = json.loads(list_result.stdout)
    assert len(rows) == 1
    assert rows[0]["benchmark_run_id"] == "bench1"


def test_cli_import_dry_run_json(tmp_path: Path):
    """AC: dry-run produces machine-readable JSON without writing."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db_path = tmp_path / "benchkit.sqlite3"

    result = _run_cli(
        "import", "--source", str(source), "--db", str(db_path), "--dry-run", "--json"
    )
    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["dry_run"] is True
    assert report["counts"]["discovered"] == 1
    assert not db_path.exists()


def test_cli_list_missing_database_exits_1(tmp_path: Path):
    """AC: querying a missing database exits 1."""
    result = _run_cli("list", "benchmark", "--db", str(tmp_path / "missing.sqlite3"), "--json")
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["valid"] is False


def test_cli_show_benchmark(tmp_path: Path):
    """AC: show returns a single record by identity."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    result = _run_cli("show", "benchmark", "bench1", "--db", str(db_path), "--json")
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["benchmark_run_id"] == "bench1"


def test_cli_compare_matrix_config_disambiguation(tmp_path: Path):
    """AC: ambiguous matrix_config requires --matrix to disambiguate."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    for name in ("demo-1", "demo-2"):
        make_matrix_evidence(
            source,
            name,
            configs=[("cfg0001", {"threads": 4})],
            results={"cfg0001": {"generation_throughput": 20.0}},
            refs={"cfg0001": "bench1"},
        )
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    ambiguous = _run_cli(
        "compare",
        "--left",
        "cfg0001",
        "--right",
        "cfg0001",
        "--kind",
        "matrix_config",
        "--db",
        str(db_path),
        "--json",
    )
    assert ambiguous.exit_code == 1

    scoped = _run_cli(
        "compare",
        "--left",
        "cfg0001",
        "--right",
        "cfg0001",
        "--kind",
        "matrix_config",
        "--matrix",
        "demo-1",
        "--db",
        str(db_path),
        "--json",
    )
    assert scoped.exit_code == 0
    payload = json.loads(scoped.stdout)
    assert payload["status"] == "COMPARABLE"


def test_cli_export_json_csv_markdown(tmp_path: Path):
    """AC: export supports JSON, CSV and Markdown."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    for fmt in ("json", "csv", "markdown"):
        result = _run_cli("export", "benchmark", "--format", fmt, "--db", str(db_path))
        assert result.exit_code == 0
        assert result.stdout.strip()


def test_cli_export_refuses_to_overwrite_database(tmp_path: Path):
    """AC: export refuses to write over the results database."""
    db_path = tmp_path / "benchkit.sqlite3"
    Database(db_path).initialize()
    result = _run_cli(
        "export",
        "benchmark",
        "--format",
        "json",
        "--db",
        str(db_path),
        "--output",
        str(db_path),
    )
    assert result.exit_code == 1


def test_cli_report_html_and_markdown(tmp_path: Path):
    """AC: report generates standalone HTML and Markdown."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    html_path = tmp_path / "report.html"
    result = _run_cli(
        "report", "--output", str(html_path), "--format", "html", "--db", str(db_path)
    )
    assert result.exit_code == 0
    assert html_path.read_text().startswith("<!DOCTYPE html>")

    md_path = tmp_path / "report.md"
    result = _run_cli(
        "report", "--output", str(md_path), "--format", "markdown", "--db", str(db_path)
    )
    assert result.exit_code == 0
    assert "# llm-benchkit results report" in md_path.read_text()


def test_cli_chart_writes_svg(tmp_path: Path):
    """AC: chart writes an offline SVG file."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)

    svg_path = tmp_path / "chart.svg"
    result = _run_cli(
        "chart",
        "--output",
        str(svg_path),
        "--metric",
        "generation_throughput",
        "--db",
        str(db_path),
    )
    assert result.exit_code == 0
    assert svg_path.read_text().strip().startswith("<svg")


def test_cli_existing_commands_preserved():
    """AC: existing CLI commands remain available."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("doctor", "plan", "run", "runtime", "benchmark", "matrix", "results"):
        assert command in result.output


def test_cli_import_partial_failure_exits_2(tmp_path: Path):
    """AC: a partial import exits 2."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "good1")
    # A corrupt benchmark directory fails; a valid one succeeds.
    bad = source / "benchmarks" / "20261215-999999-bad1"
    bad.mkdir(parents=True)
    (bad / "benchmark.json").write_text("{ not valid json")

    db_path = tmp_path / "benchkit.sqlite3"
    result = _run_cli("import", "--source", str(source), "--db", str(db_path), "--json")
    assert result.exit_code == 2
    report = json.loads(result.stdout)
    assert report["counts"]["failed"] == 1
    assert report["counts"]["inserted"] == 1
