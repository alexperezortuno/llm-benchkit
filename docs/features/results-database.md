# Results Database

## Purpose

The results database is the SQLite-backed persistence layer for the results and
reporting subsystem. It stores normalized runtime, benchmark and matrix
records, preserves the provenance of every imported value, and reconstructs
deterministically from a versioned migration.

## Relevant Implementation Files

| File | Responsibility |
|------|----------------|
| `src/llm_benchkit/results/migrations.py` | Versioned schema DDL |
| `src/llm_benchkit/results/database.py` | Connection, initialize, version checks |
| `src/llm_benchkit/results/repository.py` | Upserts, entity listing, FK resolution |
| `src/llm_benchkit/results/models.py` | Column order, JSON payload decoding |

## Schema Version

- Current version: `1` (`SCHEMA_VERSION`).
- Initialization is idempotent: running `init` on an existing database reports
  `created: false` and changes nothing.
- A database whose `PRAGMA user_version` exceeds the supported version is
  rejected without modification.

## Tables

| Table | Purpose | Key columns |
|-------|---------|-------------|
| `schema_migrations` | Applied migrations | `version`, `applied_at` |
| `runtime_runs` | Normalized runtime lifecycle runs | `runtime_run_id`, `source_identity` (unique) |
| `benchmark_runs` | Normalized benchmark runs | `benchmark_run_id`, `source_identity` (unique) |
| `benchmark_samples` | Per-sample measurements | `benchmark_id` FK, unique `(benchmark_id, phase, sequence)` |
| `matrix_runs` | Matrix execution state | `matrix_run_id`, `source_identity` (unique) |
| `matrix_configurations` | Per-configuration results | `matrix_id` FK, unique `(matrix_id, configuration_id)` |
| `matrix_attempts` | Attempt history per configuration | `configuration_id` FK, unique `(configuration_id, attempt_number)` |
| `evidence_references` | Source-file provenance per entity | `entity_type`, `entity_identity`, `relative_path` |
| `import_history` | One row per import execution | `import_execution_id` (unique) |

The full DDL is captured in `tests/evidence/BENCH-005/schema.json`.

## Identity and Provenance

- `source_identity` is a SHA-256 fingerprint of the normalized record content,
  not the filesystem path. Relocating or renaming the evidence directory does
  not change identity.
- `source_fingerprint` is the SHA-256 of the parsed source payload; it detects
  content changes on re-import.
- `evidence_references` records the relative path and fingerprint of every
  source file that contributed to an entity.
- `metrics_provenance` (on matrix configurations) records per metric whether
  the value came from the matrix checkpoint (`matrix`) or was reconciled from
  a referenced benchmark `statistics.json` (`benchmark`).

## Null Semantics

Missing measurements are stored as SQL `NULL`. They are never coerced to zero.
This preserves the distinction between "measured as zero" and "not measured",
and lets comparison skip metrics absent on both sides.

## Timestamps

Timestamps with a known timezone are normalized to UTC. Timestamps without
timezone information are stored as `NULL` in the normalized columns and flagged
via `timezone_uncertainty`; the original value is always preserved in
`source_timestamps`. Comparison reports `COMPARABLE_WITH_WARNINGS` when either
side carries timezone uncertainty.

## JSON Payload Columns

Columns such as `effective_config`, `hardware`, `native_metrics`,
`cleanup_verification` and `metrics_provenance` store structured values as
JSON text. The `decode_record` helper restores them to dicts/lists on read;
exporters render them as JSON or compact text.

## Reconstruction

The database is fully reconstructable from the migration DDL plus the evidence
directory. A fresh `init` followed by `import` reproduces equivalent logical
results, verified by a canonical logical snapshot that drops surrogate `id`
columns, resolves foreign keys to stable logical identities and removes the
path-dependent `source_root_id`; two independent imports produce byte-identical
logical fingerprints (`tests/evidence/BENCH-005/logical-reconstruction-verification.json`).

## Usage

```bash
uv run llm-benchkit results init --db results/benchkit.sqlite3
uv run llm-benchkit results import --source results --db results/benchkit.sqlite3
```

```python
from llm_benchkit.results import Database, Repository

database = Database("results/benchkit.sqlite3")
database.connect(create=False)
repository = Repository(database)
rows = repository.list_entities("benchmark", filters={"mode": "quick"})
database.close()
```

## Related Task IDs

- BENCH-005 (Results and Reporting) — this database
- BENCH-009 (Scoring and Ranking) — future consumer
