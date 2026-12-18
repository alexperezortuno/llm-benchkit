"""Results-subsystem integration tests for the context benchmark (BENCH-006)."""

from __future__ import annotations

import json
from pathlib import Path

from llm_benchkit.results.database import Database
from llm_benchkit.results.importer import Importer
from llm_benchkit.results.models import SCHEMA_VERSION, EntityStatus
from llm_benchkit.results.repository import Repository


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_context_evidence(root: Path, run_id: str) -> Path:
    directory = root / "context" / f"20261216-120000-{run_id}"
    _write(
        directory / "context.json",
        {
            "schema_version": "1.0",
            "run_id": run_id,
            "suite": "context",
            "mode": "quick",
            "status": "SUCCESS",
            "runtime_run_id": "aaaa1111",
            "model": "test-model",
            "started_at": "2026-12-16T12:00:00",
            "completed_at": "2026-12-16T12:01:00",
            "dataset": {
                "generator_version": "1.0",
                "dataset_seed": 42,
                "dataset_fingerprint": "fp-42",
            },
            "config": {"target_prompt_tokens": [1024]},
            "statistics": {
                "planned_cases": 2,
                "skipped_cases": 0,
                "attempted_cases": 2,
                "failed_cases": 0,
                "evaluated_cases": 2,
                "success_cases": 2,
                "context_overflow_count": 0,
                "exact_match_accuracy": 0.5,
                "needle_retrieval_accuracy": 0.75,
                "complete_retrieval_accuracy": 0.5,
                "execution_success_rate": 1.0,
            },
            "cases": [
                {
                    "case_id": "case-1",
                    "execution_id": "exec-1",
                    "target_prompt_tokens": 1024,
                    "requested_position": 0.25,
                    "retrieval_mode": "single",
                    "repetition": 1,
                    "state": "success",
                    "actual_prompt_tokens": 1030,
                    "context_budget_ok": True,
                    "evaluation": {
                        "needle_correct": 1,
                        "needle_expected": 1,
                        "complete": True,
                        "exact_match": True,
                    },
                    "truncation": {"status": "none"},
                },
                {
                    "case_id": "case-2",
                    "execution_id": "exec-2",
                    "target_prompt_tokens": 2048,
                    "requested_position": 0.75,
                    "retrieval_mode": "single",
                    "repetition": 1,
                    "state": "success",
                    "actual_prompt_tokens": 2060,
                    "context_budget_ok": True,
                    "evaluation": {
                        "needle_correct": 0,
                        "needle_expected": 1,
                        "complete": False,
                        "exact_match": False,
                    },
                    "truncation": {"status": "none"},
                },
            ],
        },
    )
    return directory


def test_schema_v2_includes_context_tables(tmp_path: Path):
    """AC: the v2 migration creates context_runs and context_cases."""
    db = Database(tmp_path / "benchkit.sqlite3")
    db.initialize()
    assert db.schema_version() == SCHEMA_VERSION
    tables = {
        row[0]
        for row in db.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert "context_runs" in tables
    assert "context_cases" in tables
    db.close()


def test_repository_upsert_context_run_is_idempotent(tmp_path: Path):
    """AC: re-importing an unchanged context run reports unchanged."""
    db = Database(tmp_path / "benchkit.sqlite3")
    db.initialize()
    repo = Repository(db)
    record = {
        "context_run_id": "ctx1",
        "source_identity": "identity-1",
        "runtime_run_id": "r1",
        "mode": "quick",
        "status": "SUCCESS",
        "model_name": "test-model",
        "dataset_fingerprint": "fp",
        "generator_version": "1.0",
        "dataset_seed": 42,
        "planned_cases": 2,
        "attempted_cases": 2,
        "success_cases": 2,
        "skipped_cases": 0,
        "failed_cases": 0,
        "evaluated_cases": 2,
        "context_overflow_count": 0,
        "exact_match_accuracy": 1.0,
        "needle_retrieval_accuracy": 1.0,
        "complete_retrieval_accuracy": 1.0,
        "execution_success_rate": 1.0,
        "context_config": {"target_prompt_tokens": [1024]},
        "source_timestamps": {"started_at": "2026-12-16T12:00:00"},
        "normalized_started_at": "2026-12-16T12:00:00",
        "normalized_completed_at": None,
        "timezone_uncertainty": 0,
        "source_fingerprint": "",
    }
    record["source_fingerprint"] = json.dumps(record, sort_keys=True, default=str)
    status, row_id = repo.upsert_context_run(record)
    assert status == EntityStatus.INSERTED.value
    status2, row_id2 = repo.upsert_context_run(record)
    assert status2 == EntityStatus.UNCHANGED.value
    assert row_id == row_id2
    assert repo.get_context_run("ctx1")["context_run_id"] == "ctx1"
    db.close()


def test_repository_upsert_context_case_and_list(tmp_path: Path):
    """AC: context cases are stored and listed by run."""
    db = Database(tmp_path / "benchkit.sqlite3")
    db.initialize()
    repo = Repository(db)
    run_record = {
        "context_run_id": "ctx1",
        "source_identity": "identity-1",
        "mode": "quick",
        "status": "SUCCESS",
        "model_name": "test-model",
        "dataset_fingerprint": "fp",
        "generator_version": "1.0",
        "dataset_seed": 42,
        "planned_cases": 1,
        "attempted_cases": 1,
        "success_cases": 1,
        "skipped_cases": 0,
        "failed_cases": 0,
        "evaluated_cases": 1,
        "context_overflow_count": 0,
        "exact_match_accuracy": 1.0,
        "needle_retrieval_accuracy": 1.0,
        "complete_retrieval_accuracy": 1.0,
        "execution_success_rate": 1.0,
        "context_config": None,
        "source_timestamps": {"started_at": "2026-12-16T12:00:00"},
        "normalized_started_at": "2026-12-16T12:00:00",
        "normalized_completed_at": None,
        "timezone_uncertainty": 0,
        "source_fingerprint": "",
    }
    run_record["source_fingerprint"] = json.dumps(run_record, sort_keys=True, default=str)
    _status, context_id = repo.upsert_context_run(run_record)

    case_record = {
        "context_id": context_id,
        "case_id": "case-1",
        "execution_id": "exec-1",
        "target_prompt_tokens": 1024,
        "needle_position": 0.25,
        "retrieval_mode": "single",
        "repetition": 1,
        "state": "success",
        "requested_prompt_tokens": 1024,
        "actual_prompt_tokens": 1030,
        "prompt_token_delta": 6,
        "tokenizer_available": 1,
        "exact_tokenization": 1,
        "configured_context": 4096,
        "effective_context_capacity": 4096,
        "context_budget_ok": 1,
        "skip_reason": None,
        "actual_normalized_position": 0.25,
        "placement_deviation": 0.0,
        "position_verification": "derived",
        "needle_correct": 1,
        "needle_expected": 1,
        "complete": 1,
        "exact_match": 1,
        "truncation_status": "none",
        "evaluation": {"needle_correct": 1, "needle_expected": 1},
        "error": None,
        "error_classification": None,
        "evidence_references": None,
    }
    status, _row_id = repo.upsert_context_case(case_record)
    assert status == EntityStatus.INSERTED.value
    cases = repo.list_context_cases_for_run(context_id)
    assert len(cases) == 1
    assert cases[0]["case_id"] == "case-1"
    assert cases[0]["evaluation"] == {"needle_correct": 1, "needle_expected": 1}
    db.close()


def test_importer_imports_context_evidence(tmp_path: Path):
    """AC: the importer discovers and imports context evidence."""
    source = tmp_path / "evidence"
    _make_context_evidence(source, "ctx-run-1")

    db = Database(tmp_path / "benchkit.sqlite3")
    db.initialize()
    report = Importer(source, Repository(db)).run()
    db.close()

    assert report.discovered == 1
    assert report.inserted == 1
    assert report.final_status == "success"

    db = Database(tmp_path / "benchkit.sqlite3")
    repo = Repository(db)
    run = repo.get_context_run("ctx-run-1")
    assert run is not None
    assert run["model_name"] == "test-model"
    assert run["exact_match_accuracy"] == 0.5
    cases = repo.list_context_cases_for_run(run["id"])
    assert len(cases) == 2
    assert {c["case_id"] for c in cases} == {"case-1", "case-2"}
    db.close()


def test_importer_context_idempotent(tmp_path: Path):
    """AC: re-importing unchanged context evidence reports unchanged."""
    source = tmp_path / "evidence"
    _make_context_evidence(source, "ctx-run-1")

    db = Database(tmp_path / "benchkit.sqlite3")
    db.initialize()
    first = Importer(source, Repository(db)).run()
    second = Importer(source, Repository(db)).run()
    db.close()

    assert first.inserted == 1
    assert second.unchanged == 1
    assert second.inserted == 0


def test_importer_context_dry_run(tmp_path: Path):
    """AC: a context dry run discovers without writing."""
    source = tmp_path / "evidence"
    _make_context_evidence(source, "ctx-run-1")
    db_path = tmp_path / "benchkit.sqlite3"

    report = Importer(source, None, dry_run=True).run()
    assert report.discovered == 1
    assert not db_path.exists()


def test_query_list_context_kind(tmp_path: Path):
    """AC: the repository lists context runs with filters."""
    source = tmp_path / "evidence"
    _make_context_evidence(source, "ctx-run-1")

    db = Database(tmp_path / "benchkit.sqlite3")
    db.initialize()
    Importer(source, Repository(db)).run()
    repo = Repository(db)

    rows = repo.list_entities("context")
    assert len(rows) == 1
    assert rows[0]["mode"] == "quick"

    filtered = repo.list_entities("context", filters={"mode": "quick"})
    assert len(filtered) == 1
    assert repo.list_entities("context", filters={"mode": "full"}) == []

    case_rows = repo.list_entities("context_case", filters={"retrieval_mode": "single"})
    assert len(case_rows) == 2
    db.close()
