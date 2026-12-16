# BENCH-005: Results and Reporting

## Status: IMPLEMENTED / AUTOMATED_VALIDATION_PASS / HUMAN_VALIDATION_PASS / ACCEPTED

**Implementation Date**: 2026-12-16
**Automated Validation**: AUTOMATED_VALIDATION_PASS — 397 automated tests passed; 44 of 45 criteria verified before operator validation.
**Human Validation**: HUMAN_VALIDATION_PASS — AC-44 verified through operator validation (12 steps, no physical execution required).
**Final State**: ACCEPTED — 45/45 PASS.

## Objective

Implement a standalone results storage, import, query, comparison, export and
reporting subsystem for llm-benchkit. The subsystem ingests the runtime,
benchmark and matrix evidence produced by earlier tasks into a local SQLite
database, preserves missing metrics as `NULL`, reconciles historical matrix
results, and exposes offline query, comparison, export, chart and report
commands.

## Scope

### In Scope

- Standalone `src/llm_benchkit/results/` package, Python standard library only
- Versioned SQLite schema with idempotent initialization
- Import of runtime, benchmark and matrix evidence (samples and attempts)
- Null preservation
- Idempotent re-import and path-independent source identity
- Historical metric reconciliation with per-metric provenance
- Dry-run import
- Query (list/show) with parameterized filters, sorting, pagination
- Comparison with comparability classification
- JSON / CSV / Markdown export
- Offline SVG charts
- Standalone HTML and Markdown reports
- Database reconstruction
- CLI `results` group
- Automated tests, MkDocs documentation, task evidence

### Out of Scope

- Scoring and ranking (BENCH-009)
- Context, code quality and agent benchmarks (BENCH-006/007/008)
- LARM integration (BENCH-010)
- Cross-platform validation (BENCH-011)
- Hardware monitoring telemetry (BENCH-003, closed with limitations)
- Any runtime or model startup

## Architecture

```
src/llm_benchkit/results/
    __init__.py      Public exports
    models.py        Normalized columns, units, fingerprints, timestamps
    migrations.py    Versioned SQLite schema (version 1)
    database.py      Connection management, init, version checks
    repository.py    Upserts and query/list with FK resolution
    importer.py      Evidence discovery, parsing, reconciliation
    comparison.py    Comparability classification and metric deltas
    query.py         Parameterized SQL filters, sort allowlist
    exporters.py     JSON / CSV / Markdown serialization
    charts.py        Offline SVG bar and comparison charts
    reporting.py     Standalone HTML and Markdown reports
    output.py        Shared output destination safety for generated artifacts
    cli.py           Typer sub-application (results_app)
```

### Architectural Decisions

| Decision | Rationale |
|----------|-----------|
| Plain dicts with stable column tuples per table | No ORM; single source of truth for field names and order |
| JSON-encoded dict/list payload columns | SQLite has no native nested type; `decode_record` restores structure on read |
| SQL-parameterized allowlist + Python-side JSON filters | Avoids SQLite JSON extensions; deterministic on small result sets |
| `sqlite3` autocommit mode (`isolation_level = None`); `Database.transaction()` context manager runs explicit `BEGIN`/`COMMIT`/`ROLLBACK` transactions | Individual statements commit immediately; explicit transactions wrap migrations and multi-statement work, rolling back partial execution (verified by FIX-04 / AC-05) |
| `source_identity` = fingerprint of normalized content, not path | Re-imports are stable across relocations and renames |
| Checkpoint metrics first, then `matrix-results.json`, then referenced `statistics.json` | Corrected matrices preserve stored values; historical matrices recover metrics with exact provenance |
| `metrics_provenance` recorded per metric (`matrix` vs `benchmark`) | Traceable reconciliation |
| Naive timestamps recorded as timezone-uncertain | Never assume UTC; comparison surfaces uncertainty |
| `model_fingerprint` comparison only for `kind == "benchmark"` | Matrix configurations legitimately vary the same model |
| Single `resolve_output_target` shared by export/report/chart | No per-command drift in overwrite protection; DB, sidecars and evidence always protected |
| CSV neutralization applied only to textual cells | Numeric/negative metrics keep their value; formula-trigger text is quoted |

## Acceptance Criteria

> Reconciliation note: the table below lists the operator-authorized 45
> acceptance criteria. An earlier revision of this file recorded a different,
> implementation-oriented set of 45 criteria; that set is preserved in the
> appendix at the end of this document and in
> `tests/evidence/BENCH-005/acceptance-results.json` (`previous_criteria`).

| ID | Criterion |
|----|-----------|
| AC-01 | Existing available regression tests pass |
| AC-02 | SQLite initialization is idempotent |
| AC-03 | Schema versioning and migrations work |
| AC-04 | Unsupported schema versions are safely rejected |
| AC-05 | Foreign keys and transaction integrity are enforced |
| AC-06 | Runtime evidence imports successfully |
| AC-07 | Benchmark evidence imports successfully |
| AC-08 | Matrix evidence imports successfully |
| AC-09 | Benchmark sample phases and metrics are preserved |
| AC-10 | Matrix configuration and attempt history are preserved |
| AC-11 | Repeated imports create no duplicate executions |
| AC-12 | Independent executions remain distinct |
| AC-13 | Conflicting execution identities are explicitly reported |
| AC-14 | Legitimate matrix resume updates are imported safely |
| AC-15 | Planning snapshots are not treated as final execution state |
| AC-16 | Historical missing metrics remain distinguishable from zero |
| AC-17 | Reconciled metrics preserve exact source provenance |
| AC-18 | Missing hardware telemetry does not block import |
| AC-19 | Malformed evidence does not corrupt unrelated records |
| AC-20 | Unsafe evidence paths are rejected |
| AC-21 | Dry-run does not create or modify the database |
| AC-22 | Existing metric definitions and units are preserved |
| AC-23 | Generated token semantics remain correct |
| AC-24 | Timestamp uncertainty is preserved |
| AC-25 | Query filters return correct results |
| AC-26 | Sorting and pagination are deterministic |
| AC-27 | SQL queries use safe parameter binding |
| AC-28 | Ambiguous run identities are handled explicitly |
| AC-29 | Configuration differences are accurately reported |
| AC-30 | Metric differences are accurately calculated |
| AC-31 | Missing metrics and zero baselines are handled safely |
| AC-32 | Comparability warnings identify relevant differences |
| AC-33 | JSON exports are valid and documented |
| AC-34 | CSV exports preserve numeric values and protect textual fields |
| AC-35 | Markdown reports contain metrics and evidence references |
| AC-36 | SVG charts are valid and readable |
| AC-37 | HTML reports work offline and safely escape evidence |
| AC-38 | Output overwrite protection works |
| AC-39 | Database reconstruction produces equivalent logical results |
| AC-40 | Existing CLI behavior remains compatible |
| AC-41 | Results operations do not start runtimes or load models |
| AC-42 | MkDocs strict build passes |
| AC-43 | No new lint or formatting regressions are introduced |
| AC-44 | Operator validation using existing physical evidence passes |
| AC-45 | No unauthorized changes or destructive operations occur |

Per-criterion status and evidence are in
`tests/evidence/BENCH-005/acceptance-results.json`. The evidence-mapped
reconciliation is in
`tests/evidence/BENCH-005/acceptance-reconciliation-report.md`.

Summary: 45 PASS, 0 FAIL, 0 NOT_VERIFIED, 0 HUMAN_VALIDATION_PENDING.

## CLI Commands

| Command | Description |
|---------|-------------|
| `results init [--db PATH]` | Initialize the results database schema |
| `results import [--source DIR] [--db PATH] [--dry-run]` | Import evidence into the database |
| `results list KIND [--db PATH] [--model N] [--mode M] [--state S] [--sort K] [--limit N]` | List normalized records |
| `results show KIND IDENTITY [--db PATH] [--matrix ID]` | Show one record |
| `results compare --left A --right B [--kind benchmark|matrix_config] [--matrix ID]` | Compare two records |
| `results export KIND [--format json|csv|markdown] [-o FILE] [--overwrite]` | Export query results |
| `results report [--format html|markdown] -o FILE [--compare A:B] [--overwrite]` | Generate a standalone report |
| `results chart -o FILE [--metric M | --compare A:B] [--overwrite]` | Generate an offline SVG chart |

Exit codes: `0` success, `1` failure, `2` partial import. No runtime or model
is ever started.

## Physical Validation

No physical validation is required for BENCH-005. The subsystem operates
purely on pre-existing evidence files; no model was loaded and no llama-server
was started. The operator procedure is documented in
`tests/evidence/BENCH-005/operator-validation-procedure.md`.

## Evidence

| File | Content |
|------|---------|
| `tests/evidence/BENCH-005/report.md` | Implementation and acceptance report |
| `tests/evidence/BENCH-005/acceptance-results.json` | Per-criterion results (45 ACs) |
| `tests/evidence/BENCH-005/test-results.json` | Machine-readable test results |
| `tests/evidence/BENCH-005/environment.json` | Execution environment snapshot |
| `tests/evidence/BENCH-005/commands.log` | Commands executed with exit codes |
| `tests/evidence/BENCH-005/schema.json` | Full version-1 SQLite DDL |
| `tests/evidence/BENCH-005/import.json` | First import report |
| `tests/evidence/BENCH-005/idempotency.json` | Re-import report |
| `tests/evidence/BENCH-005/comparison.json` | Corrected matrix comparison |
| `tests/evidence/BENCH-005/export.json` | Export format validation summary |
| `tests/evidence/BENCH-005/reconstruction-verification.json` | Historical count-based reconstruction evidence (reconstructed database reproduced the same entity counts) |
| `tests/evidence/BENCH-005/fix-report.md` | BENCH-005.FIX completion report |
| `tests/evidence/BENCH-005/fix-test-results.json` | Machine-readable fix test results |
| `tests/evidence/BENCH-005/output-protection-verification.json` | AC-38 verification |
| `tests/evidence/BENCH-005/csv-security-verification.json` | AC-34 verification |
| `tests/evidence/BENCH-005/report-provenance-verification.json` | AC-35 verification |
| `tests/evidence/BENCH-005/logical-reconstruction-verification.json` | Final logical reconstruction verification (AC-39: canonical logical snapshot, surrogate ids dropped, FKs resolved, SHA-256 fingerprint) |
| `tests/evidence/BENCH-005/operator-validation-procedure.md` | Operator validation procedure |

## Known Limitations

- No scoring, ranking or automatic optimization.
- Sorting and pagination happen in Python (small result sets).
- CSV export flattens JSON payload columns to JSON-encoded strings.
- The `--matrix` scope of `compare` applies to both sides.
- Import is directory-scoped; there is no single-file incremental import.
- Hard-link detection for evidence files is best-effort and is skipped when the
  source root is not walkable.

## Appendix — Previous Acceptance Criteria (superseded)

The following criteria were recorded in an earlier revision of this document.
They are implementation-oriented and are superseded by the operator-authorized
criteria above. Preserved for auditability.

| ID | Criterion |
|----|-----------|
| AC-01 | Existing available regression tests pass |
| AC-02 | Results subsystem uses only the Python standard library |
| AC-03 | Schema version 1 initializes idempotently and newer versions are rejected |
| AC-04 | The database reconstructs deterministically from schema migrations |
| AC-05 | Missing metrics stay NULL, never default to zero |
| AC-06 | Canonical JSON and content fingerprints are deterministic |
| AC-07 | Non-finite numeric values are rejected before storage |
| AC-08 | Runtime evidence imports correctly |
| AC-09 | Benchmark evidence imports correctly |
| AC-10 | Matrix evidence imports with configurations and attempts |
| AC-11 | Benchmark samples import correctly |
| AC-12 | Re-importing unchanged evidence is idempotent |
| AC-13 | Source identity is independent of the filesystem path |
| AC-14 | Dry-run never opens or creates the database |
| AC-15 | A missing source directory yields a failed report |
| AC-16 | A partial import reports partial status with exit code 2 |
| AC-17 | Historical matrices without stored metrics reconcile from benchmark statistics.json |
| AC-18 | Corrected matrices preserve stored metrics with matrix provenance |
| AC-19 | Metric reconciliation provenance is recorded per metric |
| AC-20 | Conflicting metric sources are reported as inconsistencies |
| AC-21 | Timezone-uncertain timestamps are flagged, not assumed UTC |
| AC-22 | Cleanup verification and total generated tokens are populated |
| AC-23 | List supports all entity kinds with filters |
| AC-24 | SQL filters are parameterized and validated |
| AC-25 | Sort keys are allowlisted |
| AC-26 | Show resolves a single record by identity |
| AC-27 | Ambiguous matrix_config lookups require --matrix |
| AC-28 | Comparable classification with a single controlled difference |
| AC-29 | Different models are not comparable |
| AC-30 | Timezone uncertainty yields comparable-with-warnings |
| AC-31 | No common metrics yields insufficient evidence |
| AC-32 | Per-metric deltas and percent change are computed |
| AC-33 | Model fingerprint check applies to benchmark comparisons only |
| AC-34 | JSON export is deterministic |
| AC-35 | CSV export has a header and one row per record |
| AC-36 | Markdown export produces a pipe table |
| AC-37 | Unknown export formats are rejected |
| AC-38 | Charts are self-contained offline SVG documents |
| AC-39 | Chart input validation rejects empty and mismatched series |
| AC-40 | HTML reports are standalone with no external resources |
| AC-41 | Markdown reports include title and summary |
| AC-42 | The full CLI flow works end to end |
| AC-43 | Exit codes 0 (success), 1 (failure), 2 (partial) are honored |
| AC-44 | Export refuses to overwrite the results database |
| AC-45 | Documentation builds with MkDocs strict mode; no new lint or format regressions |

## Related Files

- [Results and Reporting Feature](../features/results-and-reporting.md)
- [Results Database Feature](../features/results-database.md)
- [Roadmap](../roadmap.md)
- [Task Index](../tasks/index.md)
