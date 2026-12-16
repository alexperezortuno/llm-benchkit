# Results and Reporting

## Purpose

The results and reporting subsystem imports the runtime, benchmark and matrix
evidence produced by earlier tasks into a local SQLite database, and provides
offline query, comparison, export, chart and report commands.

It exists to turn raw evidence files into a queryable, comparable record of
benchmark runs without requiring a running runtime or model. The operator can
import evidence, inspect it, compare two configurations, and export a
standalone HTML or Markdown report.

The subsystem deliberately does **not** score, rank or automatically optimize
configurations; that is the responsibility of BENCH-009.

## Relevant Implementation Files

| File | Responsibility |
|------|----------------|
| `src/llm_benchkit/results/models.py` | Normalized columns, units, fingerprints, timestamps |
| `src/llm_benchkit/results/migrations.py` | Versioned SQLite schema (version 1) |
| `src/llm_benchkit/results/database.py` | Connection management, init, version checks |
| `src/llm_benchkit/results/repository.py` | Upserts and query/list with FK resolution |
| `src/llm_benchkit/results/importer.py` | Evidence discovery, parsing, reconciliation |
| `src/llm_benchkit/results/comparison.py` | Comparability classification and metric deltas |
| `src/llm_benchkit/results/query.py` | Parameterized SQL filters, sort allowlist |
| `src/llm_benchkit/results/exporters.py` | JSON / CSV / Markdown serialization |
| `src/llm_benchkit/results/charts.py` | Offline SVG bar and comparison charts |
| `src/llm_benchkit/results/reporting.py` | Standalone HTML and Markdown reports |
| `src/llm_benchkit/results/output.py` | Shared output destination safety |
| `src/llm_benchkit/results/cli.py` | Typer sub-application (`results_app`) |

## Public Interfaces

The package exports a small, stable API from `llm_benchkit.results`:

| Name | Kind | Purpose |
|------|------|---------|
| `SCHEMA_VERSION` | int | Current SQLite schema version |
| `Database` | class | Connection, initialize, schema version, exists |
| `DatabaseError` / `DatabaseNotFoundError` / `UnsupportedSchemaVersionError` | exceptions | Precise database failures |
| `Importer` | class | Evidence import (dry-run aware) |
| `ImportError` / `ImportReport` | exceptions / model | Import outcome |
| `Repository` | class | Upserts and entity listing |
| `RunNotFoundError` / `AmbiguousRunError` | exceptions | Lookup failures |
| `compare_records` | function | Comparability classification and metric deltas |
| `ComparisonResult` / `MetricComparison` / `ComparisonError` | models / exception | Comparison output |
| `ComparisonStatus` / `EntityStatus` / `ImportStatus` | enums | Status vocabulary |

Internal modules (`models`, `query`, `exporters`, `charts`, `reporting`,
`repository`, `migrations`) are importable directly but are not part of the
stable public surface.

## Configuration

No configuration is required. The default database path is
`results/benchkit.sqlite3`; every command accepts `--db` to override it.

## Usage

### Import evidence

```bash
# Preview without writing
uv run llm-benchkit results import --source results --dry-run --json

# Initialize and import
uv run llm-benchkit results init --db results/benchkit.sqlite3
uv run llm-benchkit results import --source results --db results/benchkit.sqlite3
```

Re-importing the same source is idempotent: unchanged records report
`unchanged`, never duplicated.

### Query

```bash
# List normalized records of a kind
uv run llm-benchkit results list benchmark --db results/benchkit.sqlite3
uv run llm-benchkit results list benchmark --model my-model --mode quick --json

# Show a single record by identity
uv run llm-benchkit results show benchmark 967e005a --db results/benchkit.sqlite3
```

Entity kinds: `runtime`, `benchmark`, `matrix`, `matrix_config`, `sample`.

### Compare

```bash
uv run llm-benchkit results compare \
  --left 967e005a --right 6a960a91 --kind benchmark \
  --db results/benchkit.sqlite3 --json
```

Classification is one of `COMPARABLE`, `COMPARABLE_WITH_WARNINGS`,
`NOT_COMPARABLE` or `INSUFFICIENT_EVIDENCE`. For `matrix_config` comparisons
that are ambiguous across matrices, pass `--matrix RUN_ID` to disambiguate.

### Export, chart and report

```bash
uv run llm-benchkit results export benchmark --format csv --db results/benchkit.sqlite3
uv run llm-benchkit results chart --metric generation_throughput -o chart.svg --db results/benchkit.sqlite3
uv run llm-benchkit results report --format html -o report.html --db results/benchkit.sqlite3
uv run llm-benchkit results report --format html -o report.html \
  --compare "967e005a:6a960a91" --db results/benchkit.sqlite3
```

`export`, `report` and `chart` accept `--overwrite` to replace an existing
ordinary output file. They always refuse to write over the database, its
sidecars or original evidence files. Textual CSV cells beginning with a
spreadsheet formula trigger (`=`, `+`, `-`, `@` or a leading control
character) are neutralized with a leading apostrophe; numeric cells are
written verbatim. Reports include an "Evidence References" section and, for
matrix data, a "Metric Provenance" section.

## Expected Behavior

- Import never starts a runtime or loads a model.
- Missing metrics are stored as `NULL`, never `0`.
- A dry run never creates the database file.
- A partial import (some directories corrupt) exits `2`; a complete success
  exits `0`; an unrecoverable failure exits `1`.
- HTML reports and SVG charts are self-contained (no external resources).
- Generated outputs never overwrite the database, its sidecars or source
  evidence files; existing ordinary outputs require `--overwrite`.

## Error Handling

| Condition | Behavior |
|-----------|----------|
| Missing database | `DatabaseNotFoundError`; CLI exits `1` |
| Newer schema version | `UnsupportedSchemaVersionError`; database unmodified |
| Missing source directory | import report `failed`; CLI exits `1` |
| Corrupt evidence file | recorded as a failed entity; import may exit `2` |
| Ambiguous `matrix_config` identity | `QueryError`; specify `--matrix` |
| Unknown filter, sort key, format or kind | `QueryError` / `BadParameter` |

## Tests

`tests/test_results.py` — 49 tests covering models, database, query,
repository, importer, comparison, exporters, charts, reporting and CLI.
`tests/test_results_fixes.py` — 83 tests covering the BENCH-005.FIX defects
(AC-34 CSV neutralization, AC-35 evidence references, AC-38 output protection)
and the previously NOT_VERIFIED criteria.

```bash
uv run pytest tests/test_results.py -q
uv run pytest tests/test_results_fixes.py -q
```

## Known Limitations

- Sorting and pagination happen in Python, sized for small result sets.
- CSV export flattens JSON payload columns to JSON-encoded strings.
- The `--matrix` scope of `compare` applies to both sides.
- Import is directory-scoped; there is no single-file incremental import.

## Troubleshooting

- **`Results database not found`**: run `results init` first.
- **`matrix_config 'X' matches N records`**: pass `--matrix RUN_ID`.
- **Import exits `2`**: inspect the `inconsistencies` and `errors` fields of
  the JSON report; corrupt directories are isolated per entity.

## Related Task IDs

- BENCH-002 (Performance Benchmark) — source of benchmark evidence
- BENCH-004 (Configuration Matrix) — source of matrix evidence
- BENCH-005 (Results and Reporting) — this subsystem
- BENCH-009 (Scoring and Ranking) — future consumer of comparison output
