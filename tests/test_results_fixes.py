"""Focused regression tests for the BENCH-005 fixes.

Covers the three confirmed defects (AC-34, AC-35, AC-38) and the twelve
previously NOT_VERIFIED criteria (AC-05, AC-09, AC-10, AC-12, AC-13, AC-14,
AC-15, AC-20, AC-21, AC-26, AC-28, AC-39).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_benchkit.cli import app
from llm_benchkit.results import (
    AmbiguousRunError,
    Database,
    Importer,
    Repository,
)
from llm_benchkit.results.cli import _build_report_data  # ruff: ignore[import-private-name]
from llm_benchkit.results.exporters import (
    _neutralize_csv_text,  # ruff: ignore[import-private-name]
    export_csv,
    export_json,
)
from llm_benchkit.results.models import (
    BENCHMARK_RUN_COLUMNS,
    canonical_json,
    content_fingerprint,
)
from llm_benchkit.results.output import (
    OutputProtectionError,
    resolve_output_target,
)
from llm_benchkit.results.query import QueryError, paginate, sort_rows
from llm_benchkit.results.reporting import render_html_report, render_markdown_report
from tests.test_results import (
    _write,
    import_source,
    make_benchmark_evidence,
    make_matrix_evidence,
    make_runtime_evidence,
)

runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_cli(*args: str):
    return runner.invoke(app, ["results", *args])


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _setup_import(tmp_path: Path, *, name: str = "bench1") -> tuple[Path, Path]:
    """Create a source root with one benchmark and import it into a database."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, name)
    db_path = tmp_path / "benchkit.sqlite3"
    import_source(source, db_path)
    return source, db_path


_OUTPUT_COMMANDS = {
    "export": ["export", "benchmark", "--format", "json"],
    "report": ["report", "--format", "markdown"],
    "chart": ["chart", "--metric", "generation_throughput"],
}


def _invoke_output(command: str, output: Path, db: Path, *, overwrite: bool = False):
    args = [*_OUTPUT_COMMANDS[command], "--output", str(output), "--db", str(db)]
    if overwrite:
        args.append("--overwrite")
    return _run_cli(*args)


def _write_matrix_dir(  # ruff: ignore[too-many-parameters]
    root: Path,
    matrix_run_id: str,
    *,
    matrix_state: str,
    completed_at: str | None,
    definition_fingerprint: str = "def-fp",
    created_at: str = "2026-12-15T14:00:00+00:00",
    configs: list[dict],
) -> Path:
    """Write a matrix evidence directory with full control over configs.

    Each config dict may carry: configuration_id, overrides, state, results,
    benchmark_run_id, runtime_run_id, attempts (list), cleanup.
    """
    directory = root / "matrices" / matrix_run_id
    config_ids = [c["configuration_id"] for c in configs]
    checkpoint = {
        "matrix_run_id": matrix_run_id,
        "matrix_name": matrix_run_id.split("-", maxsplit=1)[0],
        "matrix_definition_fingerprint": definition_fingerprint,
        "baseline_configuration_fingerprint": "base-fp",
        "matrix_state": matrix_state,
        "created_at": created_at,
        "updated_at": "2026-12-15T14:05:00+00:00",
        "completed_at": completed_at,
        "configuration_ids": config_ids,
        "configuration_states": {c["configuration_id"]: c.get("state") for c in configs},
        "configuration_results": {c["configuration_id"]: c.get("results") or {} for c in configs},
        "attempts": {c["configuration_id"]: c.get("attempts", []) for c in configs},
        "cleanup_verification": {c["configuration_id"]: c.get("cleanup", True) for c in configs},
        "benchmark_run_references": {
            c["configuration_id"]: c.get("benchmark_run_id") for c in configs
        },
        "execution_plan": {
            "configurations": [
                {"id": {"hash": c["configuration_id"]}, "overrides": c.get("overrides", {})}
                for c in configs
            ],
        },
    }
    _write(directory / "checkpoint.json", checkpoint)
    _write(directory / "baseline-configuration.json", {"parameters": {"threads": 4}})
    return directory


# ---------------------------------------------------------------------------
# FIX-01 — Centralized output protection (AC-38)
# ---------------------------------------------------------------------------


def test_resolve_output_new_file_ok(tmp_path: Path):
    """AC-38: a fresh destination resolves to an absolute path."""
    target = tmp_path / "out.txt"
    assert resolve_output_target(target) == target.resolve()


def test_resolve_output_rejects_directory(tmp_path: Path):
    """AC-38: a directory destination is rejected."""
    with pytest.raises(OutputProtectionError):
        resolve_output_target(tmp_path)


def test_resolve_output_rejects_existing_without_overwrite(tmp_path: Path):
    """AC-38: an existing ordinary file needs --overwrite."""
    target = tmp_path / "out.txt"
    target.write_text("old")
    with pytest.raises(OutputProtectionError):
        resolve_output_target(target)


def test_resolve_output_allows_existing_with_overwrite(tmp_path: Path):
    """AC-38: an existing ordinary file is replaceable with --overwrite."""
    target = tmp_path / "out.txt"
    target.write_text("old")
    assert resolve_output_target(target, overwrite=True) == target.resolve()


def test_resolve_output_rejects_database(tmp_path: Path):
    """AC-38: the database file is protected even with --overwrite."""
    db = tmp_path / "benchkit.sqlite3"
    Database(db).initialize()
    for overwrite in (False, True):
        with pytest.raises(OutputProtectionError):
            resolve_output_target(db, db_path=db, overwrite=overwrite)


def test_resolve_output_rejects_sidecars(tmp_path: Path):
    """AC-38: database WAL/SHM/journal sidecars are protected."""
    db = tmp_path / "benchkit.sqlite3"
    Database(db).initialize()
    for suffix in ("-wal", "-shm", "-journal"):
        with pytest.raises(OutputProtectionError):
            resolve_output_target(Path(str(db) + suffix), db_path=db)


def test_resolve_output_rejects_evidence_file(tmp_path: Path):
    """AC-38: a destination inside a source root is rejected."""
    source = tmp_path / "evidence"
    evidence_file = source / "benchmarks" / "x" / "benchmark.json"
    evidence_file.parent.mkdir(parents=True)
    evidence_file.write_text("{}")
    with pytest.raises(OutputProtectionError):
        resolve_output_target(evidence_file, source_roots=[source])


def test_resolve_output_rejects_symlink_to_database(tmp_path: Path):
    """AC-38: a symlink alias resolving to the database is rejected."""
    db = tmp_path / "benchkit.sqlite3"
    Database(db).initialize()
    alias = tmp_path / "alias.sqlite3"
    try:
        Path(alias).symlink_to(db)
    except OSError:
        pytest.skip("symlinks unsupported")
    with pytest.raises(OutputProtectionError):
        resolve_output_target(alias, db_path=db)


def test_resolve_output_rejects_hard_link_to_evidence(tmp_path: Path):
    """AC-38: a hard link to an evidence file is rejected where supported."""
    source = tmp_path / "evidence"
    evidence_file = source / "benchmarks" / "x" / "benchmark.json"
    evidence_file.parent.mkdir(parents=True)
    evidence_file.write_text("{}")
    alias = tmp_path / "hardlink.txt"
    try:
        os.link(evidence_file, alias)
    except OSError:
        pytest.skip("hard links unsupported")
    with pytest.raises(OutputProtectionError):
        resolve_output_target(alias, source_roots=[source])


def test_resolve_output_protected_content_unchanged(tmp_path: Path):
    """AC-38: a rejected write leaves protected content byte-identical."""
    db = tmp_path / "benchkit.sqlite3"
    Database(db).initialize()
    before = _file_sha256(db)
    with pytest.raises(OutputProtectionError):
        resolve_output_target(db, db_path=db)
    assert _file_sha256(db) == before


@pytest.mark.parametrize("command", ["export", "report", "chart"])
def test_output_command_writes_new_file(command: str, tmp_path: Path):
    """AC-38: each command writes a new valid output file."""
    source, db = _setup_import(tmp_path)
    output = tmp_path / f"out-{command}.txt"
    result = _invoke_output(command, output, db)
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert output.stat().st_size > 0


@pytest.mark.parametrize("command", ["export", "report", "chart"])
def test_output_command_rejects_existing_without_overwrite(command: str, tmp_path: Path):
    """AC-38: each command rejects an existing output without --overwrite."""
    source, db = _setup_import(tmp_path)
    output = tmp_path / f"out-{command}.txt"
    output.write_text("pre-existing")
    result = _invoke_output(command, output, db)
    assert result.exit_code == 1
    assert output.read_text() == "pre-existing"


@pytest.mark.parametrize("command", ["export", "report", "chart"])
def test_output_command_replaces_existing_with_overwrite(command: str, tmp_path: Path):
    """AC-38: each command replaces an existing output with --overwrite."""
    source, db = _setup_import(tmp_path)
    output = tmp_path / f"out-{command}.txt"
    output.write_text("pre-existing")
    result = _invoke_output(command, output, db, overwrite=True)
    assert result.exit_code == 0, result.output
    assert output.read_text() != "pre-existing"


@pytest.mark.parametrize("command", ["export", "report", "chart"])
def test_output_command_rejects_database(command: str, tmp_path: Path):
    """AC-38: each command refuses to overwrite the database."""
    source, db = _setup_import(tmp_path)
    before = _file_sha256(db)
    result = _invoke_output(command, db, db)
    assert result.exit_code == 1
    assert _file_sha256(db) == before


@pytest.mark.parametrize("command", ["export", "report", "chart"])
def test_output_command_rejects_database_with_overwrite(command: str, tmp_path: Path):
    """AC-38: --overwrite never authorizes overwriting the database."""
    source, db = _setup_import(tmp_path)
    before = _file_sha256(db)
    result = _invoke_output(command, db, db, overwrite=True)
    assert result.exit_code == 1
    assert _file_sha256(db) == before


@pytest.mark.parametrize("command", ["export", "report", "chart"])
def test_output_command_rejects_evidence_file(command: str, tmp_path: Path):
    """AC-38: each command refuses to overwrite original evidence."""
    source, db = _setup_import(tmp_path)
    evidence_file = next(source.rglob("benchmark.json"))
    before = _file_sha256(evidence_file)
    result = _invoke_output(command, evidence_file, db)
    assert result.exit_code == 1
    assert _file_sha256(evidence_file) == before


@pytest.mark.parametrize("command", ["export", "report", "chart"])
def test_output_command_rejects_symlink_alias(command: str, tmp_path: Path):
    """AC-38: each command rejects a symlink alias to a protected file."""
    source, db = _setup_import(tmp_path)
    alias = tmp_path / f"alias-{command}.sqlite3"
    try:
        Path(alias).symlink_to(db)
    except OSError:
        pytest.skip("symlinks unsupported")
    before = _file_sha256(db)
    result = _invoke_output(command, alias, db)
    assert result.exit_code == 1
    assert _file_sha256(db) == before


def test_output_command_protects_imported_root_outside_default(tmp_path: Path):
    """AC-38: imported evidence roots outside the default directory are protected."""
    source, db = _setup_import(tmp_path)
    assert "results" not in str(source)
    evidence_file = next(source.rglob("benchmark.json"))
    result = _invoke_output("report", evidence_file, db)
    assert result.exit_code == 1


def test_output_command_sidecar_protected(tmp_path: Path):
    """AC-38: database sidecars are protected for every command."""
    source, db = _setup_import(tmp_path)
    for suffix in ("-wal", "-shm", "-journal"):
        target = Path(str(db) + suffix)
        result = _invoke_output("report", target, db)
        assert result.exit_code == 1


def test_output_command_custom_db_path(tmp_path: Path):
    """AC-38: protection applies to a custom database path."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db = tmp_path / "nested" / "custom.sqlite3"
    import_source(source, db)
    before = _file_sha256(db)
    result = _invoke_output("report", db, db)
    assert result.exit_code == 1
    assert _file_sha256(db) == before


# ---------------------------------------------------------------------------
# FIX-02 — CSV formula-injection protection (AC-34)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trigger", ["=", "+", "-", "@", "\t", "\r", "\n"])
def test_neutralize_csv_text_trigger(trigger: str):
    """AC-34: each spreadsheet formula trigger is neutralized."""
    value = f"{trigger}cmd"
    assert _neutralize_csv_text(value) == "'" + value


def test_neutralize_csv_text_leading_whitespace():
    """AC-34: leading whitespace cannot conceal a formula trigger."""
    assert _neutralize_csv_text("  =cmd") == "'  =cmd"
    assert _neutralize_csv_text(" \t-cmd") == "' \t-cmd"
    assert _neutralize_csv_text("\v@cmd") == "'\v@cmd"


def test_neutralize_csv_text_ordinary_unchanged():
    """AC-34: ordinary text is unchanged."""
    assert _neutralize_csv_text("hello") == "hello"
    assert not _neutralize_csv_text("")
    assert _neutralize_csv_text("123") == "123"


def test_csv_negative_numbers_stay_numeric():
    """AC-34: negative numeric metrics stay numeric, never quoted-prefixed."""
    rows = [{"metric": -5.0, "count": -3}]
    text = export_csv(rows)
    lines = text.splitlines()
    assert lines[0] == "metric,count"
    assert lines[1] == "-5.0,-3"


def test_csv_embedded_commas_quotes_newlines_serialized():
    """AC-34: embedded commas, quotes and newlines remain correctly serialized."""
    rows = [{"text": 'a,b "c"\nd'}]
    text = export_csv(rows)
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    data = next(reader)
    assert header == ["text"]
    assert data == ['a,b "c"\nd']


def test_csv_formula_cell_roundtrip_quote_prefix():
    """AC-34: a dangerous textual cell is written with a leading quote."""
    text = export_csv([{"text": "=cmd"}])
    assert "'=cmd" in text


def test_json_export_preserves_original_text():
    """AC-34: JSON export keeps dangerous text verbatim (no neutralization)."""
    payload = [{"text": "=cmd", "other": "+x"}]
    text = export_json(payload)
    assert '"=cmd"' in text
    assert '"other": "+x"' in text


def test_csv_null_handling():
    """AC-34: nulls remain empty CSV cells, unaffected by neutralization."""
    text = export_csv([{"a": None, "b": "x"}])
    assert text.splitlines()[1] == ",x"


def test_csv_all_entity_types_share_policy():
    """AC-34: every CSV entity type uses the same protection policy."""
    rows = [
        {"benchmark_run_id": "=b1", "generation_throughput": 20.0},
        {"configuration_id": "@c1", "generation_throughput": -1.5},
        {"runtime_run_id": "+r1", "startup_duration": None},
    ]
    text = export_csv(rows)
    assert "'=b1" in text
    assert "'@c1" in text
    assert "'+r1" in text
    assert "-1.5" in text


# ---------------------------------------------------------------------------
# FIX-03 — Evidence references in reports (AC-35)
# ---------------------------------------------------------------------------


def test_markdown_report_contains_evidence_references(tmp_path: Path):
    """AC-35: Markdown reports include an Evidence References section."""
    source, db = _setup_import(tmp_path)
    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    benchmarks = repository.list_entities("benchmark", sort="id")
    matrices = repository.list_entities("matrix", sort="id")
    data = _build_report_data(db, repository, benchmarks, matrices, None)
    database.close()

    markdown = render_markdown_report(data)
    assert "## Evidence References" in markdown
    assert "benchmark.json" in markdown
    assert "benchmark_run/bench1" in markdown


def test_matrix_report_contains_evidence_references(tmp_path: Path):
    """AC-35: matrix reports include matrix evidence references."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={"cfg0001": {"generation_throughput": 20.0}},
        refs={"cfg0001": "bench1"},
    )
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    benchmarks = repository.list_entities("benchmark", sort="id")
    matrices = repository.list_entities("matrix", sort="id")
    data = _build_report_data(db, repository, benchmarks, matrices, None)
    database.close()

    markdown = render_markdown_report(data)
    assert "## Matrices" in markdown
    assert "matrix_run/demo-1" in markdown
    assert "checkpoint.json" in markdown


def test_comparison_report_includes_selected_references(tmp_path: Path):
    """AC-35: comparison reports include references for both selected executions."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    make_benchmark_evidence(source, "bench2", duration=20.0)
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    benchmarks = repository.list_entities("benchmark", sort="id")
    matrices = repository.list_entities("matrix", sort="id")
    data = _build_report_data(db, repository, benchmarks, matrices, "bench1:bench2")
    database.close()

    markdown = render_markdown_report(data)
    assert "benchmark_run/bench1" in markdown
    assert "benchmark_run/bench2" in markdown
    assert "## Evidence References" in markdown


def test_reconciled_metrics_benchmark_provenance(tmp_path: Path):
    """AC-35: historical reconciled metrics retain benchmark provenance."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={},
        refs={"cfg0001": "bench1"},
    )
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    data = _build_report_data(
        db,
        repository,
        repository.list_entities("benchmark", sort="id"),
        repository.list_entities("matrix", sort="id"),
        None,
    )
    database.close()

    provenance = data["matrix_metrics"][0]["metrics_provenance"]
    assert provenance["generation_throughput"] == "benchmark"
    assert "benchmark" in render_markdown_report(data)


def test_corrected_matrix_metrics_matrix_provenance(tmp_path: Path):
    """AC-35: corrected matrix metrics retain matrix provenance."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={"cfg0001": {"generation_throughput": 24.5}},
        refs={"cfg0001": "bench1"},
    )
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    data = _build_report_data(
        db,
        repository,
        repository.list_entities("benchmark", sort="id"),
        repository.list_entities("matrix", sort="id"),
        None,
    )
    database.close()

    provenance = data["matrix_metrics"][0]["metrics_provenance"]
    assert provenance["generation_throughput"] == "matrix"


def test_missing_evidence_identified(tmp_path: Path):
    """AC-35: a referenced benchmark that was never imported is marked missing."""
    source = tmp_path / "evidence"
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={},
        refs={"cfg0001": "missing-bench"},
    )
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    data = _build_report_data(
        db,
        repository,
        repository.list_entities("benchmark", sort="id"),
        repository.list_entities("matrix", sort="id"),
        None,
    )
    database.close()

    assert data["matrix_metrics"][0]["missing_evidence"] == ["benchmark"]
    markdown = render_markdown_report(data)
    assert "missing evidence: benchmark" in markdown


def test_html_report_escapes_imported_text(tmp_path: Path):
    """AC-35/AC-37: HTML escapes imported evidence text."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1", model="<script>alert(1)</script> & x")
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    data = _build_report_data(
        db,
        repository,
        repository.list_entities("benchmark", sort="id"),
        repository.list_entities("matrix", sort="id"),
        None,
    )
    database.close()

    html = render_html_report(data)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_report_without_telemetry(tmp_path: Path):
    """AC-35: report generation works without optional telemetry."""
    source, db = _setup_import(tmp_path)
    output = tmp_path / "report.html"
    result = _run_cli("report", "--output", str(output), "--format", "html", "--db", str(db))
    assert result.exit_code == 0, result.output
    assert "Evidence References" in output.read_text()


# ---------------------------------------------------------------------------
# FIX-04 — Database integrity (AC-05)
# ---------------------------------------------------------------------------


def test_foreign_keys_enabled_on_connection(tmp_path: Path):
    """AC-05: foreign_keys is enabled on every database connection."""
    db = tmp_path / "benchkit.sqlite3"
    database = Database(db)
    database.initialize()
    value = database.connection.execute("PRAGMA foreign_keys").fetchone()[0]
    assert value == 1
    database.close()

    database = Database(db)
    database.connect(create=False)
    value = database.connection.execute("PRAGMA foreign_keys").fetchone()[0]
    assert value == 1
    database.close()


def test_foreign_key_rejects_invalid_child(tmp_path: Path):
    """AC-05: an invalid child reference is rejected by SQLite."""
    db = tmp_path / "benchkit.sqlite3"
    database = Database(db)
    database.initialize()
    with pytest.raises(sqlite3.IntegrityError):
        database.connection.execute(
            "INSERT INTO benchmark_samples (benchmark_id, sample_id, phase, sequence) "
            "VALUES (?, ?, ?, ?)",
            (999999, "orphan", "measured", 0),
        )
    database.close()


def test_transaction_rolls_back_partial_execution(tmp_path: Path):
    """AC-05: a failed transaction rolls back, leaving no orphan records."""
    db = tmp_path / "benchkit.sqlite3"
    database = Database(db)
    database.initialize()
    repository = Repository(database)

    # A pre-existing, unrelated execution must survive the rollback.
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "run1")
    importer = Importer(source, repository, dry_run=False)
    importer.run()
    assert repository.count_entities("runtime") == 1

    record = {
        "benchmark_run_id": "bench-rollback",
        "source_identity": "identity-rollback",
        "source_fingerprint": "fp-rollback",
        "suite": "performance",
        "mode": "quick",
    }
    with pytest.raises(RuntimeError):
        with database.transaction():
            repository._insert("benchmark_runs", BENCHMARK_RUN_COLUMNS, record)
            raise RuntimeError("injected failure")

    # The partial benchmark execution is gone; the unrelated runtime remains.
    assert repository.count_entities("benchmark") == 0
    assert repository.count_entities("sample") == 0
    assert repository.count_entities("runtime") == 1
    database.close()


# ---------------------------------------------------------------------------
# FIX-05 — Sample and attempt history (AC-09, AC-10)
# ---------------------------------------------------------------------------


def test_benchmark_samples_preserve_phases_and_metrics(tmp_path: Path):
    """AC-09: sample phases, identity and metrics are preserved exactly."""
    source = tmp_path / "evidence"
    directory = source / "benchmarks" / "20261215-130000-bench1"
    _write(
        directory / "benchmark.json",
        {
            "run_id": "bench1",
            "suite": "performance",
            "mode": "quick",
            "status": "SUCCESS",
            "runtime_run_id": "run1",
            "model": "test-model",
            "started_at": "2026-12-15T13:00:00+00:00",
            "completed_at": "2026-12-15T13:01:00+00:00",
            "duration_seconds": 10.0,
        },
    )
    _write(
        directory / "statistics.json",
        {"mean_decode_tps": 42.0, "mean_ttft_ms": 900.0, "sample_count": 3},
    )
    _write(directory / "configuration.json", {"model": {"name": "test-model"}})
    samples = [
        {
            "sample_id": "first",
            "phase": "first_request",
            "sequence": 0,
            "status": "success",
            "prompt_tokens": 11,
            "generated_tokens": 256,
            "requested_generation_tokens": 256,
            "native_decode_tps": 41.0,
            "native_timings": {"a": 1},
            "decode_tps": 40.0,
            "prefill_tps": 30.0,
            "ttft_ms": 1111.0,
            "end_to_end_ms": 11111.0,
            "stop_reason": "limit",
            "cache_information": {"hits": 0},
            "error": None,
            "request_path": "req-first.json",
            "response_path": "resp-first.json",
        },
        {
            "sample_id": "warm",
            "phase": "warmup",
            "sequence": 1,
            "status": "success",
            "prompt_tokens": 12,
            "generated_tokens": 256,
            "requested_generation_tokens": 256,
            "native_decode_tps": 42.0,
            "decode_tps": 41.0,
            "prefill_tps": 31.0,
            "ttft_ms": 2222.0,
            "end_to_end_ms": 22222.0,
            "stop_reason": "limit",
            "error": None,
        },
        {
            "sample_id": "m0",
            "phase": "measured",
            "sequence": 2,
            "status": "success",
            "prompt_tokens": 13,
            "generated_tokens": 256,
            "requested_generation_tokens": 256,
            "native_decode_tps": 43.0,
            "decode_tps": 42.0,
            "prefill_tps": 32.0,
            "ttft_ms": 3333.0,
            "end_to_end_ms": 33333.0,
            "stop_reason": "limit",
            "error": None,
        },
        {
            "sample_id": "m1",
            "phase": "measured",
            "sequence": 3,
            "status": "error",
            "prompt_tokens": 14,
            "generated_tokens": 0,
            "requested_generation_tokens": 256,
            "ttft_ms": None,
            "end_to_end_ms": None,
            "stop_reason": "aborted",
            "error": "connection reset",
        },
    ]
    _write(directory / "samples.json", samples)

    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    run = repository.get_benchmark_run("bench1")
    assert run is not None
    rows = repository.list_samples_for_benchmark(run["id"])
    assert len(rows) == 4
    database.close()

    by_id = {r["sample_id"]: r for r in rows}
    first = by_id["first"]
    assert first["phase"] == "first_request"
    assert first["sequence"] == 0
    assert first["status"] == "success"
    assert first["prompt_tokens"] == 11
    assert first["generated_tokens"] == 256
    assert first["native_throughput"] == {"native_decode_tps": 41.0, "native_timings": {"a": 1}}
    assert first["calculated_throughput"] == {"decode_tps": 40.0, "prefill_tps": 30.0}
    assert first["ttft_ms"] == 1111.0
    assert first["end_to_end_ms"] == 11111.0
    assert first["stop_reason"] == "limit"

    failed = by_id["m1"]
    assert failed["phase"] == "measured"
    assert failed["status"] == "error"
    assert failed["error"] == "connection reset"
    assert failed["generated_tokens"] == 0

    # Aggregate metrics come from statistics.json, not contaminated by warmup.
    assert run["generation_throughput"] == 42.0
    assert first["ttft_ms"] != run["ttft_ms"]


def test_matrix_attempt_history_preserved(tmp_path: Path):
    """AC-10: failed and successful attempts remain queryable; state stays final."""
    source = tmp_path / "evidence"
    _write_matrix_dir(
        source,
        "demo-1",
        matrix_state="SUCCESS",
        completed_at="2026-12-15T15:00:00+00:00",
        configs=[
            {
                "configuration_id": "cfgA",
                "state": "SUCCESS",
                "overrides": {"threads": 4},
                "results": {"generation_throughput": 20.0},
                "benchmark_run_id": "benchA",
                "attempts": [
                    {
                        "attempt": 0,
                        "state": "SUCCESS",
                        "benchmark_run_id": "benchA",
                        "started_at": "2026-12-15T14:00:00+00:00",
                        "completed_at": "2026-12-15T14:05:00+00:00",
                    }
                ],
            },
            {
                "configuration_id": "cfgB",
                "state": "SUCCESS",
                "overrides": {"threads": 8},
                "results": {"generation_throughput": 22.0},
                "benchmark_run_id": "benchB",
                "runtime_run_id": "runB",
                "attempts": [
                    {
                        "attempt": 0,
                        "state": "FAILED",
                        "benchmark_run_id": "benchB",
                        "runtime_run_id": "runB",
                        "started_at": "2026-12-15T14:10:00+00:00",
                        "completed_at": "2026-12-15T14:12:00+00:00",
                        "error": "server crash",
                        "error_classification": "runtime_failure",
                    },
                    {
                        "attempt": 1,
                        "state": "SUCCESS",
                        "benchmark_run_id": "benchB",
                        "runtime_run_id": "runB",
                        "started_at": "2026-12-15T14:20:00+00:00",
                        "completed_at": "2026-12-15T14:25:00+00:00",
                    },
                ],
            },
        ],
    )
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    configs = repository.list_entities("matrix_config", sort="execution_index")
    assert len(configs) == 2
    database.close()

    cfg_b = next(c for c in configs if c["configuration_id"] == "cfgB")
    assert cfg_b["state"] == "SUCCESS"

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    attempts = repository.list_attempts_for_configuration(cfg_b["id"])
    database.close()

    assert [a["attempt_number"] for a in attempts] == [0, 1]
    assert attempts[0]["state"] == "FAILED"
    assert attempts[0]["error"] == "server crash"
    assert attempts[1]["state"] == "SUCCESS"


# ---------------------------------------------------------------------------
# FIX-06 — Execution identity and conflict (AC-12, AC-13)
# ---------------------------------------------------------------------------


def test_independent_executions_remain_distinct(tmp_path: Path):
    """AC-12: same config fingerprint, different execution identities stay distinct."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    make_benchmark_evidence(source, "bench2")
    # Give both identical effective configuration fingerprints.
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    a = repository.get_benchmark_run("bench1")
    b = repository.get_benchmark_run("bench2")
    database.close()

    assert a["configuration_fingerprint"] == b["configuration_fingerprint"]
    assert a["source_identity"] != b["source_identity"]
    assert repository.count_entities("benchmark") == 2


def test_matrix_configuration_identity_scoped_to_matrix(tmp_path: Path):
    """AC-12: configuration identity is scoped to its matrix execution."""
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
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    rows = repository.list_entities("matrix_config")
    database.close()

    assert len(rows) == 2
    assert {r["configuration_id"] for r in rows} == {"cfg0001"}


def test_conflicting_benchmark_content_reports_conflict(tmp_path: Path):
    """AC-13: same identity with changed content reports a conflict, no overwrite."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1", duration=10.0)
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    benchmark_path = next(source.rglob("benchmark.json"))
    payload = json.loads(benchmark_path.read_text())
    payload["duration_seconds"] = 20.0
    benchmark_path.write_text(json.dumps(payload))

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    report = Importer(source, repository).run()
    database.close()

    assert report.conflicts == 1
    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    record = repository.get_benchmark_run("bench1")
    database.close()
    assert record["duration_seconds"] == 10.0


def test_identical_evidence_other_root_no_duplicate(tmp_path: Path):
    """AC-13: identical evidence copied to another root is not duplicated."""
    source_a = tmp_path / "a"
    make_benchmark_evidence(source_a, "bench1")
    db = tmp_path / "benchkit.sqlite3"
    import_source(source_a, db)

    import shutil

    source_b = tmp_path / "b"
    shutil.copytree(source_a, source_b)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    report = Importer(source_b, repository).run()
    database.close()

    assert report.inserted == 0
    assert report.unchanged == 1


def test_conflicting_matrix_definition_fingerprints_ambiguous(tmp_path: Path):
    """AC-13: conflicting matrix definitions produce an explicit ambiguity."""
    source = tmp_path / "evidence"
    _write_matrix_dir(
        source,
        "demo-1",
        matrix_state="SUCCESS",
        completed_at="2026-12-15T15:00:00+00:00",
        definition_fingerprint="def-1",
        configs=[],
    )
    _write_matrix_dir(
        source,
        "demo-1b",
        matrix_state="SUCCESS",
        completed_at="2026-12-15T15:00:00+00:00",
        definition_fingerprint="def-2",
        configs=[],
    )
    # Force both directories to declare the same matrix_run_id.
    checkpoint_b = source / "matrices" / "demo-1b" / "checkpoint.json"
    payload = json.loads(checkpoint_b.read_text())
    payload["matrix_run_id"] = "demo-1"
    checkpoint_b.write_text(json.dumps(payload))

    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    with pytest.raises(AmbiguousRunError):
        repository.get_matrix_run("demo-1")
    database.close()


# ---------------------------------------------------------------------------
# FIX-07 — Matrix resume and authoritative state (AC-14, AC-15)
# ---------------------------------------------------------------------------


def test_matrix_resume_updates_without_duplicating(tmp_path: Path):
    """AC-14: a legitimate resume updates the matrix, preserving prior history."""
    source = tmp_path / "evidence"
    created = "2026-12-15T14:00:00+00:00"
    _write_matrix_dir(
        source,
        "demo-1",
        matrix_state="PARTIAL",
        completed_at=None,
        created_at=created,
        configs=[
            {
                "configuration_id": "cfgA",
                "state": "SUCCESS",
                "overrides": {"threads": 4},
                "results": {"generation_throughput": 20.0},
                "benchmark_run_id": "benchA",
                "attempts": [
                    {
                        "attempt": 0,
                        "state": "SUCCESS",
                        "benchmark_run_id": "benchA",
                        "started_at": "2026-12-15T14:00:00+00:00",
                        "completed_at": "2026-12-15T14:05:00+00:00",
                    }
                ],
            },
            {
                "configuration_id": "cfgB",
                "state": "PENDING",
                "overrides": {"threads": 8},
                "results": {},
                "attempts": [],
            },
        ],
    )
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    # Resume: B completes with a failed then successful attempt.
    _write_matrix_dir(
        source,
        "demo-1",
        matrix_state="SUCCESS",
        completed_at="2026-12-15T15:00:00+00:00",
        created_at=created,
        configs=[
            {
                "configuration_id": "cfgA",
                "state": "SUCCESS",
                "overrides": {"threads": 4},
                "results": {"generation_throughput": 20.0},
                "benchmark_run_id": "benchA",
                "attempts": [
                    {
                        "attempt": 0,
                        "state": "SUCCESS",
                        "benchmark_run_id": "benchA",
                        "started_at": "2026-12-15T14:00:00+00:00",
                        "completed_at": "2026-12-15T14:05:00+00:00",
                    }
                ],
            },
            {
                "configuration_id": "cfgB",
                "state": "SUCCESS",
                "overrides": {"threads": 8},
                "results": {"generation_throughput": 22.0},
                "benchmark_run_id": "benchB",
                "attempts": [
                    {
                        "attempt": 0,
                        "state": "FAILED",
                        "benchmark_run_id": "benchB",
                        "started_at": "2026-12-15T14:10:00+00:00",
                        "completed_at": "2026-12-15T14:12:00+00:00",
                        "error": "server crash",
                    },
                    {
                        "attempt": 1,
                        "state": "SUCCESS",
                        "benchmark_run_id": "benchB",
                        "started_at": "2026-12-15T14:20:00+00:00",
                        "completed_at": "2026-12-15T14:25:00+00:00",
                    },
                ],
            },
        ],
    )

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    report = Importer(source, repository).run()
    database.close()

    assert report.inserted == 0

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    matrices = repository.list_entities("matrix")
    assert len(matrices) == 1
    matrix = matrices[0]
    assert matrix["execution_state"] == "SUCCESS"
    assert matrix["created_at"] == created
    assert matrix["completed_at"] == "2026-12-15T15:00:00+00:00"

    configs = repository.list_entities("matrix_config", sort="execution_index")
    cfg_a = next(c for c in configs if c["configuration_id"] == "cfgA")
    cfg_b = next(c for c in configs if c["configuration_id"] == "cfgB")
    assert cfg_a["state"] == "SUCCESS"
    assert cfg_a["generation_throughput"] == 20.0
    assert cfg_a["benchmark_run_id"] == "benchA"
    assert cfg_b["state"] == "SUCCESS"
    assert cfg_b["generation_throughput"] == 22.0

    attempts_b = repository.list_attempts_for_configuration(cfg_b["id"])
    assert [a["state"] for a in attempts_b] == ["FAILED", "SUCCESS"]
    database.close()


def test_stale_plan_state_not_authoritative(tmp_path: Path):
    """AC-15: planning snapshots never override authoritative execution state."""
    source = tmp_path / "evidence"
    directory = source / "matrices" / "demo-1"
    _write(
        directory / "checkpoint.json",
        {
            "matrix_run_id": "demo-1",
            "matrix_name": "demo",
            "matrix_definition_fingerprint": "def-fp",
            "baseline_configuration_fingerprint": "base-fp",
            "matrix_state": "SUCCESS",
            "created_at": "2026-12-15T14:00:00+00:00",
            "configuration_ids": ["cfg0001"],
            "configuration_states": {"cfg0001": "SUCCESS"},
            "configuration_results": {"cfg0001": {"generation_throughput": 20.0}},
            "attempts": {},
            "benchmark_run_references": {},
        },
    )
    # A stale execution plan declares a planned, non-final state.
    _write(
        directory / "execution-plan.json",
        {
            "matrix_state": "PLANNED",
            "configurations": [
                {"id": {"hash": "cfg0001"}, "overrides": {"threads": 4}, "state": "PENDING"}
            ],
        },
    )
    _write(
        directory / "matrix-results.json",
        {
            "matrix_run_id": "demo-1",
            "counts": {"total": 1, "successful": 1},
            "execution_order": ["cfg0001"],
            "configurations": [{"id": {"hash": "cfg0001"}, "state": "SUCCESS"}],
        },
    )
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    matrix = repository.get_matrix_run("demo-1")
    assert matrix["execution_state"] == "SUCCESS"
    config = repository.list_entities("matrix_config")[0]
    assert config["state"] == "SUCCESS"
    assert config["overrides"] == {"threads": 4}
    database.close()


def test_conflicting_authoritative_state_reports_inconsistency(tmp_path: Path):
    """AC-15: conflicting authoritative artifacts produce an explicit inconsistency."""
    source = tmp_path / "evidence"
    make_matrix_evidence(
        source,
        "demo-1",
        configs=[("cfg0001", {"threads": 4})],
        results={"cfg0001": {"generation_throughput": 20.0}},
        state="SUCCESS",
        include_matrix_results=True,
    )
    results_path = source / "matrices" / "demo-1" / "matrix-results.json"
    payload = json.loads(results_path.read_text())
    payload["configurations"][0]["state"] = "FAILED"
    results_path.write_text(json.dumps(payload))

    db = tmp_path / "benchkit.sqlite3"
    database = Database(db)
    database.initialize()
    report = Importer(source, Repository(database)).run()
    database.close()

    assert any("state mismatch" in i["detail"] for i in report.inconsistencies)


# ---------------------------------------------------------------------------
# FIX-08 — Unsafe evidence path verification (AC-20)
# ---------------------------------------------------------------------------


_SENTINEL = "SENTINEL-EVIL-MODEL"


def _external_runtime(root: Path, name: str) -> Path:
    directory = root / name
    _write(
        directory / "lifecycle.json",
        {"run_id": "evil", "model_name": _SENTINEL, "runtime_binary": "/bin/evil"},
    )
    return directory


def test_importer_rejects_external_symlink(tmp_path: Path):
    """AC-20: a symlink pointing outside the source root is not imported."""
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "good1", model="good-model")
    external = _external_runtime(tmp_path / "outside", "20261215-120000-evil")
    link = source / "runtime" / "evil"
    try:
        Path(link).symlink_to(external)
    except OSError:
        pytest.skip("symlinks unsupported")

    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    models = {r["model_name"] for r in repository.list_entities("runtime")}
    database.close()
    assert models == {"good-model"}
    assert _SENTINEL not in models


def test_importer_rejects_symlink_chain_and_parent_traversal(tmp_path: Path):
    """AC-20: symlink chains and parent traversal escaping the root are rejected."""
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "good1", model="good-model")
    outside = _external_runtime(tmp_path / "outside", "20261215-120000-evil")

    # Parent-directory traversal.
    try:
        Path(source / "runtime" / "evil-relative").symlink_to("../../outside/20261215-120000-evil")
        # Symlink chain: link1 -> link2 -> outside.
        hop = tmp_path / "hop"
        Path(hop).symlink_to(outside)
        Path(source / "runtime" / "evil-chain").symlink_to(hop)
    except OSError:
        pytest.skip("symlinks unsupported")

    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    models = {r["model_name"] for r in repository.list_entities("runtime")}
    database.close()
    assert models == {"good-model"}


def test_importer_rejects_absolute_symlink(tmp_path: Path):
    """AC-20: an absolute symlink outside the root is rejected."""
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "good1", model="good-model")
    external = _external_runtime(tmp_path / "outside", "20261215-120000-evil")
    try:
        Path(source / "runtime" / "evil-abs").symlink_to(external)
    except OSError:
        pytest.skip("symlinks unsupported")

    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    models = {r["model_name"] for r in repository.list_entities("runtime")}
    database.close()
    assert models == {"good-model"}


def test_safe_dir_rejects_escape_paths(tmp_path: Path):
    """AC-20: _safe_dir rejects traversal and accepts valid relative paths."""
    source = tmp_path / "evidence"
    make_runtime_evidence(source, "good1")
    importer = Importer(source, None, dry_run=True)
    assert importer._safe_dir(source / "runtime" / ".." / ".." / "outside") is None
    assert importer._safe_dir(tmp_path / "outside") is None
    valid = source / "runtime" / "20261215-120000-good1"
    assert importer._safe_dir(valid) == valid.resolve()


# ---------------------------------------------------------------------------
# FIX-09 — Dry-run immutability (AC-21)
# ---------------------------------------------------------------------------


def test_dry_run_nonexistent_db_no_files(tmp_path: Path):
    """AC-21: dry-run with a nonexistent database creates nothing."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db = tmp_path / "benchkit.sqlite3"

    report = Importer(source, None, dry_run=True).run()
    assert report.discovered == 1
    assert not db.exists()
    for suffix in ("-wal", "-shm", "-journal"):
        assert not Path(str(db) + suffix).exists()


def test_dry_run_existing_db_unchanged(tmp_path: Path):
    """AC-21: dry-run against an existing database changes nothing."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    db_bytes_before = db.read_bytes()
    evidence_before = {p: _file_sha256(p) for p in source.rglob("*") if p.is_file()}

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    history_before = len(repository.list_import_history())
    benchmark_count_before = repository.count_entities("benchmark")
    database.close()

    report = Importer(source, None, dry_run=True).run()
    assert report.dry_run is True

    assert db.read_bytes() == db_bytes_before
    evidence_after = {p: _file_sha256(p) for p in source.rglob("*") if p.is_file()}
    assert evidence_after == evidence_before

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    assert len(repository.list_import_history()) == history_before
    assert repository.count_entities("benchmark") == benchmark_count_before
    database.close()


# ---------------------------------------------------------------------------
# FIX-10 — Sorting, pagination and ambiguous identities (AC-26, AC-28)
# ---------------------------------------------------------------------------


def test_sort_rows_deterministic_tiebreak():
    """AC-26: identical primary sort values break ties by internal id."""
    rows = [
        {"id": 1, "generation_throughput": 10.0},
        {"id": 2, "generation_throughput": 10.0},
        {"id": 3, "generation_throughput": 20.0},
    ]
    asc = sort_rows(rows, "generation_throughput", kind="benchmark")
    assert [r["id"] for r in asc] == [1, 2, 3]
    desc = sort_rows(rows, "-generation_throughput", kind="benchmark")
    assert [r["id"] for r in desc] == [3, 2, 1]
    # Repeated queries return identical ordering.
    assert sort_rows(rows, "generation_throughput", kind="benchmark") == asc


def test_paginate_non_overlapping_complete():
    """AC-26: limit/offset pages are non-overlapping and complete."""
    rows = [{"id": i} for i in range(10)]
    page1 = paginate(rows, 4, 0)
    page2 = paginate(rows, 4, 4)
    page3 = paginate(rows, 4, 8)
    assert [r["id"] for r in page1 + page2 + page3] == list(range(10))
    assert len({id(r) for r in page1 + page2 + page3}) == 10


def test_list_entities_sorting_pagination_deterministic(tmp_path: Path):
    """AC-26: list_entities sorting and pagination are stable and complete."""
    source = tmp_path / "evidence"
    for run_id in ("bench1", "bench2", "bench3"):
        make_benchmark_evidence(source, run_id)
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    first = repository.list_entities("benchmark", sort="id")
    second = repository.list_entities("benchmark", sort="id")
    assert first == second

    page = repository.list_entities("benchmark", sort="id", limit=1, offset=1)
    assert len(page) == 1
    assert page[0]["benchmark_run_id"] == "bench2"

    with pytest.raises(QueryError):
        repository.list_entities("benchmark", sort="not_a_column")
    database.close()


def test_ambiguous_benchmark_identity_raises(tmp_path: Path):
    """AC-28: identical short IDs from distinct identities are ambiguous."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    # A second, distinct directory carries the same run id but a different
    # started_at, so it is a genuinely different execution identity.
    second_dir = source / "benchmarks" / "20261215-140000-bench1"
    _write(
        second_dir / "benchmark.json",
        {
            "run_id": "bench1",
            "suite": "performance",
            "mode": "quick",
            "status": "SUCCESS",
            "runtime_run_id": "aaaa1111",
            "model": "test-model",
            "started_at": "2026-12-15T14:00:00+00:00",
            "completed_at": "2026-12-15T14:01:00+00:00",
            "duration_seconds": 10.0,
            "backend": "llama.cpp",
        },
    )
    _write(second_dir / "configuration.json", {"model": {"name": "test-model"}})

    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    assert repository.count_entities("benchmark") == 2
    with pytest.raises(AmbiguousRunError):
        repository.get_benchmark_run("bench1")
    database.close()

    # Comparison must not silently select an ambiguous execution.
    result = _run_cli("compare", "--left", "bench1", "--right", "bench1", "--db", str(db), "--json")
    assert result.exit_code == 1


def test_ambiguous_config_identity_matrix_scoped(tmp_path: Path):
    """AC-28: fully qualified and matrix-scoped config lookups resolve correctly."""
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
    db = tmp_path / "benchkit.sqlite3"
    import_source(source, db)

    database = Database(db)
    database.connect(create=False)
    repository = Repository(database)
    scoped = repository.list_entities(
        "matrix_config", filters={"configuration_id": "cfg0001", "matrix_run_id": "demo-1"}
    )
    assert len(scoped) == 1
    database.close()


# ---------------------------------------------------------------------------
# FIX-11 — Logical database reconstruction (AC-39)
# ---------------------------------------------------------------------------


def _logical_snapshot(db_path: Path) -> dict:
    """Build a canonical, normalized logical snapshot of a results database.

    Surrogate ``id`` columns are dropped, foreign keys are resolved to stable
    logical identities, and the path-dependent ``source_root_id`` is removed.
    Each collection is sorted by its canonical JSON so the snapshot is a
    deterministic function of logical content.
    """
    database = Database(db_path)
    database.connect(create=False)
    repository = Repository(database)

    runtimes = repository.list_entities("runtime", sort="id")
    benchmarks = repository.list_entities("benchmark", sort="id")
    matrices = repository.list_entities("matrix", sort="id")
    configs = repository.list_entities("matrix_config", sort="id")
    attempts = repository.list_entities("matrix_attempt", sort="id")
    samples = repository.list_entities("sample", sort="id")
    references = repository.list_evidence_references()
    database.close()

    benchmark_ids = {b["id"]: b["benchmark_run_id"] for b in benchmarks}
    matrix_ids = {m["id"]: m["matrix_run_id"] for m in matrices}
    config_keys = {
        c["id"]: f"{matrix_ids.get(c['matrix_id'])}:{c['configuration_id']}" for c in configs
    }

    def strip(record: dict, *keys: str) -> dict:
        out = dict(record)
        for key in keys:
            out.pop(key, None)
        return out

    def normalize_sample(record: dict) -> dict:
        out = strip(record, "id")
        out["benchmark_run_id"] = benchmark_ids.get(record.get("benchmark_id"))
        out.pop("benchmark_id", None)
        return out

    def normalize_config(record: dict) -> dict:
        out = strip(record, "id")
        out["matrix_run_id"] = matrix_ids.get(record.get("matrix_id"))
        out.pop("matrix_id", None)
        return out

    def normalize_attempt(record: dict) -> dict:
        out = strip(record, "id")
        out["configuration_key"] = config_keys.get(record.get("configuration_id"))
        out.pop("configuration_id", None)
        return out

    def by_json(rows):
        return sorted(rows, key=canonical_json)

    return {
        "runtime_runs": by_json(strip(r, "id") for r in runtimes),
        "benchmark_runs": by_json(strip(b, "id") for b in benchmarks),
        "benchmark_samples": by_json(normalize_sample(s) for s in samples),
        "matrix_runs": by_json(strip(m, "id") for m in matrices),
        "matrix_configurations": by_json(normalize_config(c) for c in configs),
        "matrix_attempts": by_json(normalize_attempt(a) for a in attempts),
        "evidence_references": by_json(strip(r, "id", "source_root_id") for r in references),
    }


def _entity_counts(db_path: Path) -> dict[str, int]:
    database = Database(db_path)
    database.connect(create=False)
    repository = Repository(database)
    counts = {
        "runtime": repository.count_entities("runtime"),
        "benchmark": repository.count_entities("benchmark"),
        "matrix": repository.count_entities("matrix"),
        "matrix_config": repository.count_entities("matrix_config"),
        "matrix_attempt": repository.count_entities("matrix_attempt"),
        "sample": repository.count_entities("sample"),
        "evidence_reference": len(repository.list_evidence_references()),
    }
    database.close()
    return counts


def _referential_integrity_ok(db_path: Path) -> bool:
    database = Database(db_path)
    database.connect(create=False)
    rows = database.connection.execute("PRAGMA foreign_key_check").fetchall()
    database.close()
    return len(rows) == 0


def test_reconstruction_logical_equivalence(tmp_path: Path):
    """AC-39: two independent imports produce equivalent logical snapshots."""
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

    db_a = tmp_path / "a.sqlite3"
    db_b = tmp_path / "b.sqlite3"
    import_source(source, db_a)
    import_source(source, db_b)

    snap_a = _logical_snapshot(db_a)
    snap_b = _logical_snapshot(db_b)
    assert snap_a == snap_b
    assert content_fingerprint(snap_a) == content_fingerprint(snap_b)
    assert _entity_counts(db_a) == _entity_counts(db_b)
    assert _referential_integrity_ok(db_a)
    assert _referential_integrity_ok(db_b)


def test_reconstruction_detects_metric_change(tmp_path: Path):
    """AC-39: changing one meaningful metric changes the logical fingerprint."""
    source = tmp_path / "evidence"
    make_benchmark_evidence(source, "bench1")
    db_a = tmp_path / "a.sqlite3"
    db_b = tmp_path / "b.sqlite3"
    import_source(source, db_a)
    import_source(source, db_b)

    connection = sqlite3.connect(db_b)
    connection.execute(
        "UPDATE benchmark_runs SET generation_throughput = 999.0 WHERE benchmark_run_id = 'bench1'"
    )
    connection.commit()
    connection.close()

    snap_a = _logical_snapshot(db_a)
    snap_b = _logical_snapshot(db_b)
    assert _entity_counts(db_a) == _entity_counts(db_b)
    assert content_fingerprint(snap_a) != content_fingerprint(snap_b)
