"""Typer sub-application for the results and reporting commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from llm_benchkit.results.charts import (
    ChartError,
    bar_chart_svg,
    comparison_chart_svg,
)
from llm_benchkit.results.comparison import ComparisonError, compare_records
from llm_benchkit.results.database import (
    Database,
    DatabaseNotFoundError,
)
from llm_benchkit.results.exporters import ExportError, export_rows
from llm_benchkit.results.importer import Importer, ImportReport
from llm_benchkit.results.models import DEFAULT_DB_PATH
from llm_benchkit.results.output import OutputProtectionError, resolve_output_target
from llm_benchkit.results.query import QueryError
from llm_benchkit.results.reporting import (
    render_html_report,
    render_markdown_report,
    report_timestamp,
)
from llm_benchkit.results.repository import Repository

console = Console(stderr=True)

results_app = typer.Typer(
    name="results",
    help="Results storage, querying, comparison and reporting",
    no_args_is_help=True,
)

# Entity kinds accepted by list/show/export.
ENTITY_KINDS = (
    "runtime",
    "benchmark",
    "matrix",
    "matrix_config",
    "sample",
    "context",
    "context_case",
)
EXPORT_FORMATS = ("json", "csv", "markdown")
REPORT_FORMATS = ("html", "markdown")


def _db_path(db: str | Path) -> Path:
    return Path(db)


def _open_database(db: Path, *, create: bool = False) -> Database:
    database = Database(db)
    if create:
        database.initialize()
    else:
        if not database.exists():
            raise DatabaseNotFoundError(f"Results database not found: {db}")
        database.connect(create=False)
    return database


def _imported_source_roots(repository: Repository) -> list[Path]:
    """Return the distinct source roots recorded by past imports."""
    roots: list[Path] = []
    for row in repository.list_import_history():
        value = row.get("source_directory")
        if not value:
            continue
        path = Path(value).expanduser().resolve()
        if path not in roots:
            roots.append(path)
    return roots


def _resolve_output(
    output: Path,
    *,
    db: Path,
    source_roots: list[Path],
    overwrite: bool,
) -> Path:
    """Resolve and validate a generated output destination."""
    return resolve_output_target(
        output,
        db_path=db,
        source_roots=source_roots,
        overwrite=overwrite,
    )


def _print_rows_human(kind: str, rows: list[dict]) -> None:
    if not rows:
        console.print(f"No {kind} records found.")
        return
    columns = _display_columns(rows)
    table = Table(show_header=True, box=None, padding=(0, 1))
    for column in columns:
        table.add_column(column)
    for row in rows:
        table.add_row(*[_display_value(row.get(column)) for column in columns])
    console.print(table)


def _display_columns(rows: list[dict]) -> list[str]:
    excluded = {
        "id",
        "source_identity",
        "source_fingerprint",
        "source_timestamps",
        "native_metrics",
        "effective_config",
        "benchmark_params",
        "metrics_provenance",
        "metric_availability",
        "effective_args",
    }
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in excluded and key not in columns:
                columns.append(key)
    return columns[:12]


def _display_value(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _parse_filters(specs: list[str] | None) -> dict:
    filters: dict = {}
    for spec in specs or []:
        if "=" not in spec:
            raise QueryError(f"Invalid filter '{spec}': expected key=value")
        key, value = spec.split("=", 1)
        filters[key] = _coerce_filter_value(value)
    return filters


def _coerce_filter_value(value: str):
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


@results_app.command("init")
def results_init(
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Initialize the results database schema."""
    database = Database(db)
    existed = database.exists()
    database.initialize()
    version = database.schema_version()
    database.close()

    result = {
        "database": str(db),
        "created": not existed,
        "schema_version": version,
    }
    if json_output:
        typer.echo(json.dumps(result, indent=2, sort_keys=True))
        return
    if not existed:
        console.print("[green]✓ Created results database[/green]")
    else:
        console.print("[green]✓ Results database already exists[/green]")
    console.print(f"  Path: {db}")
    console.print(f"  Schema version: {version}")


@results_app.command("import")
def results_import(
    source: Annotated[
        Path,
        typer.Option("--source", help="Evidence directory (contains runtime/benchmarks/matrices)"),
    ] = Path("results"),
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Discover and predict without writing"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Import evidence from runtime, benchmark and matrix directories."""
    if not source.is_dir():
        if json_output:
            typer.echo(
                json.dumps({"valid": False, "error": f"Source directory not found: {source}"})
            )
        else:
            console.print(f"[red]✗ Source directory not found: {source}[/red]")
        raise typer.Exit(1)

    report: ImportReport
    if dry_run:
        # A dry run never opens or creates the database: it only discovers and
        # parses evidence so the caller can preview the outcome.
        try:
            report = Importer(source, None, dry_run=True).run()
        except Exception as exc:
            if json_output:
                typer.echo(json.dumps({"valid": False, "error": str(exc)}))
            else:
                console.print("[red]✗ Import failed[/red]")
                console.print(f"  Error: {exc}")
            raise typer.Exit(1) from None
    else:
        database = _open_database(db, create=True)
        try:
            importer = Importer(source, Repository(database), dry_run=False)
            report = importer.run()
        except Exception as exc:
            if json_output:
                typer.echo(json.dumps({"valid": False, "error": str(exc)}))
            else:
                console.print("[red]✗ Import failed[/red]")
                console.print(f"  Error: {exc}")
            raise typer.Exit(1) from None
        finally:
            database.close()

    if json_output:
        typer.echo(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        raise typer.Exit(_import_exit_code(report))

    _print_import_report(report)
    raise typer.Exit(_import_exit_code(report))


def _import_exit_code(report: ImportReport) -> int:
    if report.failed > 0 and report.inserted == 0 and report.updated == 0:
        return 1
    if report.failed > 0 or report.conflicts > 0:
        return 2
    return 0


def _print_import_report(report: ImportReport) -> None:
    status = report.final_status
    counts = report.to_dict()["counts"]
    if status == "success":
        console.print("[green]✓ Import completed[/green]")
    elif status == "partial":
        console.print("[yellow]⚠ Import completed with partial results[/yellow]")
    else:
        console.print("[red]✗ Import failed[/red]")

    console.print(f"  Source: {report.source_directory}")
    console.print(f"  Dry run: {report.dry_run}")
    console.print(f"  Discovered: {counts['discovered']}")
    console.print(f"  Inserted: {counts['inserted']}")
    console.print(f"  Updated: {counts['updated']}")
    console.print(f"  Unchanged: {counts['unchanged']}")
    console.print(f"  Skipped: {counts['skipped']}")
    console.print(f"  Conflicts: {counts['conflict']}")
    console.print(f"  Failed: {counts['failed']}")
    if report.inconsistencies:
        console.print(f"  Inconsistencies: {len(report.inconsistencies)}")
        for inconsistency in report.inconsistencies[:5]:
            console.print(f"    - {inconsistency['detail']}")


@results_app.command("list")
def results_list(
    kind: Annotated[str, typer.Argument(help="Entity kind to list")],
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    model: Annotated[str | None, typer.Option("--model", help="Filter by model name")] = None,
    state: Annotated[str | None, typer.Option("--state", help="Filter by state/status")] = None,
    suite: Annotated[str | None, typer.Option("--suite", help="Filter by suite")] = None,
    mode: Annotated[str | None, typer.Option("--mode", help="Filter by mode")] = None,
    backend: Annotated[str | None, typer.Option("--backend", help="Filter by backend")] = None,
    matrix_name: Annotated[
        str | None, typer.Option("--matrix-name", help="Filter by matrix name")
    ] = None,
    runtime_version: Annotated[
        str | None, typer.Option("--runtime-version", help="Filter by runtime version")
    ] = None,
    filters: Annotated[
        list[str] | None,
        typer.Option("--filter", help="Additional key=value filter (repeatable)"),
    ] = None,
    sort: Annotated[
        str | None, typer.Option("--sort", help="Sort key (prefix - for descending)")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Maximum rows", min=1)] = None,
    offset: Annotated[int | None, typer.Option("--offset", help="Row offset", min=0)] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """List normalized records of a given kind."""
    if kind not in ENTITY_KINDS:
        raise typer.BadParameter(f"Unknown kind '{kind}'")

    filter_dict = _parse_filters(filters)
    if model is not None:
        filter_dict["model"] = model
    if state is not None:
        filter_dict["state"] = state
    if suite is not None:
        filter_dict["suite"] = suite
    if mode is not None:
        filter_dict["mode"] = mode
    if backend is not None:
        filter_dict["backend"] = backend
    if matrix_name is not None:
        filter_dict["matrix_name"] = matrix_name
    if runtime_version is not None:
        filter_dict["runtime_version"] = runtime_version

    database = None
    try:
        database = _open_database(db)
        repository = Repository(database)
        rows = repository.list_entities(
            kind, filters=filter_dict or None, sort=sort, limit=limit, offset=offset
        )
    except (QueryError, DatabaseNotFoundError) as exc:
        if json_output:
            typer.echo(json.dumps({"valid": False, "error": str(exc)}))
        else:
            console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(1) from None
    finally:
        if database is not None:
            database.close()

    if json_output:
        typer.echo(json.dumps(rows, indent=2, sort_keys=True, default=str))
        return
    _print_rows_human(kind, rows)


@results_app.command("show")
def results_show(
    kind: Annotated[str, typer.Argument(help="Entity kind")],
    identity: Annotated[str, typer.Argument(help="Run or configuration identity")],
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    matrix: Annotated[
        str | None,
        typer.Option("--matrix", help="Matrix run id (scopes matrix_config lookups)"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Show a single normalized record by identity."""
    if kind not in ENTITY_KINDS:
        raise typer.BadParameter(f"Unknown kind '{kind}'")

    database = None
    try:
        database = _open_database(db)
        repository = Repository(database)
        record = _resolve_entity(repository, kind, identity, matrix_run_id=matrix)
    except (QueryError, DatabaseNotFoundError) as exc:
        if json_output:
            typer.echo(json.dumps({"valid": False, "error": str(exc)}))
        else:
            console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(1) from None
    finally:
        if database is not None:
            database.close()

    if record is None:
        if json_output:
            typer.echo(json.dumps({"valid": False, "error": f"{kind} '{identity}' not found"}))
        else:
            console.print(f"[red]✗ {kind} '{identity}' not found[/red]")
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(record, indent=2, sort_keys=True, default=str))
        return
    _print_single_record(record)


def _resolve_entity(
    repository: Repository,
    kind: str,
    identity: str,
    matrix_run_id: str | None = None,
) -> dict | None:
    simple = {
        "runtime": repository.get_runtime_run,
        "benchmark": repository.get_benchmark_run,
        "matrix": repository.get_matrix_run,
        "context": repository.get_context_run,
    }
    if kind in simple:
        return simple[kind](identity)

    if kind == "context_case":
        rows = repository.list_entities("context_case", filters={"case_id": identity})
    elif kind == "matrix_config":
        filters = {"configuration_id": identity}
        if matrix_run_id:
            filters["matrix_run_id"] = matrix_run_id
        rows = repository.list_entities("matrix_config", filters=filters)
        if len(rows) > 1:
            raise QueryError(
                f"matrix_config '{identity}' matches {len(rows)} records; "
                "specify --matrix to disambiguate"
            )
    elif kind == "sample":
        rows = repository.list_entities("sample", filters={"sample_status": identity})
    else:
        return None
    return rows[0] if rows else None


def _print_single_record(record: dict) -> None:
    table = Table(show_header=True, box=None, padding=(0, 1))
    table.add_column("Field")
    table.add_column("Value")
    excluded = {"id", "source_identity", "source_fingerprint", "source_timestamps"}
    for key, value in record.items():
        if key in excluded:
            continue
        table.add_row(key, _display_value(value))
    console.print(table)


@results_app.command("compare")
def results_compare(
    left: Annotated[str, typer.Option("--left", help="Left benchmark run id or configuration id")],
    right: Annotated[
        str, typer.Option("--right", help="Right benchmark run id or configuration id")
    ],
    kind: Annotated[
        str,
        typer.Option("--kind", help="benchmark or matrix_config"),
    ] = "benchmark",
    matrix: Annotated[
        str | None,
        typer.Option("--matrix", help="Matrix run id (scopes matrix_config lookups)"),
    ] = None,
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Compare two records and classify comparability."""
    if kind not in {"benchmark", "matrix_config"}:
        raise typer.BadParameter("--kind must be 'benchmark' or 'matrix_config'")

    database = None
    error = None
    result = None
    try:
        database = _open_database(db)
        repository = Repository(database)
        if kind == "benchmark":
            left_record = repository.get_benchmark_run(left)
            right_record = repository.get_benchmark_run(right)
        else:
            left_record = _resolve_entity(repository, "matrix_config", left, matrix_run_id=matrix)
            right_record = _resolve_entity(repository, "matrix_config", right, matrix_run_id=matrix)

        if left_record is None or right_record is None:
            missing = left if left_record is None else right
            error = f"{kind} '{missing}' not found"
        else:
            result = compare_records(left_record, right_record, kind=kind)
    except (QueryError, ComparisonError, DatabaseNotFoundError) as exc:
        error = str(exc)
    finally:
        if database is not None:
            database.close()

    if error is not None:
        if json_output:
            typer.echo(json.dumps({"valid": False, "error": error}))
        else:
            console.print(f"[red]✗ {error}[/red]")
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return
    _print_comparison(result)


def _print_comparison(result) -> None:
    status = result.status
    if status == "COMPARABLE":
        console.print("[green]✓ COMPARABLE[/green]")
    elif status == "COMPARABLE_WITH_WARNINGS":
        console.print("[yellow]⚠ COMPARABLE_WITH_WARNINGS[/yellow]")
    elif status == "NOT_COMPARABLE":
        console.print("[red]✗ NOT_COMPARABLE[/red]")
    else:
        console.print("[dim]INSUFFICIENT_EVIDENCE[/dim]")

    console.print(f"  {result.left_identity} vs {result.right_identity}")
    if result.controlled_differences:
        console.print(f"  Controlled differences: {', '.join(result.controlled_differences)}")
    for warning in result.warnings:
        console.print(f"  Warning: {warning}")
    for reason in result.reasons:
        console.print(f"  Reason: {reason}")

    table = Table(show_header=True, box=None, padding=(0, 1))
    table.add_column("Metric")
    table.add_column("Left")
    table.add_column("Right")
    table.add_column("Delta")
    table.add_column("Change %")
    for metric in result.metrics:
        if metric.left is None and metric.right is None:
            continue
        table.add_row(
            metric.label,
            _display_value(metric.left),
            _display_value(metric.right),
            _display_value(metric.delta),
            _display_value(metric.pct_change),
        )
    console.print(table)


@results_app.command("export")
def results_export(
    kind: Annotated[str, typer.Argument(help="Entity kind to export")],
    fmt: Annotated[
        str,
        typer.Option("--format", help="json, csv or markdown"),
    ] = "json",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output file path (defaults to stdout)"),
    ] = None,
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    filters: Annotated[
        list[str] | None,
        typer.Option("--filter", help="Additional key=value filter (repeatable)"),
    ] = None,
    sort: Annotated[
        str | None, typer.Option("--sort", help="Sort key (prefix - for descending)")
    ] = None,
    limit: Annotated[int | None, typer.Option("--limit", help="Maximum rows", min=1)] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Replace an existing ordinary output file"),
    ] = False,
) -> None:
    """Export query results to JSON, CSV or Markdown."""
    if kind not in ENTITY_KINDS:
        raise typer.BadParameter(f"Unknown kind '{kind}'")
    if fmt not in EXPORT_FORMATS:
        raise typer.BadParameter("--format must be json, csv or markdown")

    filter_dict = _parse_filters(filters)
    database = None
    try:
        database = _open_database(db)
        repository = Repository(database)
        source_roots = _imported_source_roots(repository)
        output_target = None
        if output is not None:
            output_target = _resolve_output(
                output, db=db, source_roots=source_roots, overwrite=overwrite
            )
        rows = repository.list_entities(kind, filters=filter_dict or None, sort=sort, limit=limit)
        text = export_rows(rows, fmt)
    except (QueryError, ExportError, DatabaseNotFoundError, OutputProtectionError) as exc:
        console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(1) from None
    finally:
        if database is not None:
            database.close()

    if output_target is not None:
        output_target.write_text(text, encoding="utf-8")
        console.print(f"[green]✓ Exported {len(rows)} rows to {output_target}[/green]")
    else:
        typer.echo(text)


@results_app.command("report")
def results_report(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output file path (required for html)"),
    ] = None,
    fmt: Annotated[
        str,
        typer.Option("--format", help="html or markdown"),
    ] = "html",
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    compare: Annotated[
        str | None,
        typer.Option("--compare", help="Compare two ids 'left:right' (benchmark kind)"),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Replace an existing ordinary output file"),
    ] = False,
) -> None:
    """Generate a standalone HTML or Markdown report."""
    if fmt not in REPORT_FORMATS:
        raise typer.BadParameter("--format must be html or markdown")
    if output is None:
        raise typer.BadParameter("--output is required for reports")

    database = None
    try:
        database = _open_database(db)
        repository = Repository(database)
        source_roots = _imported_source_roots(repository)
        output_target = _resolve_output(
            output, db=db, source_roots=source_roots, overwrite=overwrite
        )
        benchmarks = repository.list_entities("benchmark", sort="id")
        matrices = repository.list_entities("matrix", sort="id")
        data = _build_report_data(db, repository, benchmarks, matrices, compare)
    except (QueryError, ComparisonError, DatabaseNotFoundError, OutputProtectionError) as exc:
        console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(1) from None
    finally:
        if database is not None:
            database.close()

    if fmt == "html":
        text = render_html_report(data)
    else:
        text = render_markdown_report(data)
    output_target.write_text(text, encoding="utf-8")
    console.print(f"[green]✓ Wrote {fmt} report to {output_target}[/green]")


def _build_report_data(
    db: Path,
    repository: Repository,
    benchmarks: list[dict],
    matrices: list[dict],
    compare: str | None,
) -> dict:
    summary = {
        "runtime_runs": repository.count_entities("runtime"),
        "benchmark_runs": len(benchmarks),
        "matrix_runs": len(matrices),
        "matrix_configurations": repository.count_entities("matrix_config"),
        "benchmark_samples": repository.count_entities("sample"),
    }
    comparisons = []
    charts = []
    if compare:
        if ":" not in compare:
            raise QueryError("--compare expects 'left:right'")
        left, right = compare.split(":", 1)
        left_record = repository.get_benchmark_run(left)
        right_record = repository.get_benchmark_run(right)
        if left_record is None or right_record is None:
            raise QueryError("one or both compare ids not found")
        result = compare_records(left_record, right_record, kind="benchmark")
        comparisons.append(result.to_dict())
        try:
            charts.append(
                {
                    "title": f"{result.left_identity} vs {result.right_identity}",
                    "svg": comparison_chart_svg(result),
                }
            )
        except ChartError:
            pass

    matrix_configurations = repository.list_entities("matrix_config", sort="execution_index")
    evidence_references = repository.list_evidence_references()
    evidence_references.sort(key=_evidence_reference_sort_key)

    return {
        "title": "llm-benchkit results report",
        "generated_at": report_timestamp(),
        "database": str(db),
        "summary": summary,
        "benchmarks": benchmarks,
        "matrices": matrices,
        "matrix_configurations": matrix_configurations,
        "comparisons": comparisons,
        "charts": charts,
        "evidence_references": evidence_references,
        "matrix_metrics": _build_matrix_metrics(
            repository, matrices, matrix_configurations, benchmarks
        ),
    }


def _evidence_reference_sort_key(ref: dict) -> tuple:
    return (
        ref.get("entity_type") or "",
        ref.get("entity_identity") or "",
        ref.get("role") or "",
        ref.get("relative_path") or "",
    )


def _build_matrix_metrics(
    repository: Repository,
    matrices: list[dict],
    configurations: list[dict],
    benchmarks: list[dict],
) -> list[dict]:
    """Summarize metric provenance and missing referenced evidence per matrix config."""
    benchmark_ids = {b.get("benchmark_run_id") for b in benchmarks}
    runtime_ids = {r.get("runtime_run_id") for r in repository.list_entities("runtime")}
    matrices_by_id = {m.get("id"): m for m in matrices}
    rows: list[dict] = []
    for config in configurations:
        matrix = matrices_by_id.get(config.get("matrix_id"))
        if matrix is None:
            matrix = repository.get_matrix_run_by_id(config.get("matrix_id"))
        matrix_run_id = matrix.get("matrix_run_id") if matrix else None
        benchmark_run_id = config.get("benchmark_run_id")
        runtime_run_id = config.get("runtime_run_id")
        missing: list[str] = []
        if benchmark_run_id and benchmark_run_id not in benchmark_ids:
            missing.append("benchmark")
        if runtime_run_id and runtime_run_id not in runtime_ids:
            missing.append("runtime")
        rows.append(
            {
                "matrix_run_id": matrix_run_id,
                "configuration_id": config.get("configuration_id"),
                "benchmark_run_id": benchmark_run_id,
                "metrics_provenance": config.get("metrics_provenance") or {},
                "missing_evidence": missing,
            }
        )
    rows.sort(key=lambda row: (row.get("matrix_run_id") or "", row.get("configuration_id") or ""))
    return rows


@results_app.command("chart")
def results_chart(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output SVG file path"),
    ],
    db: Annotated[
        Path,
        typer.Option("--db", help="Path to the SQLite results database"),
    ] = Path(DEFAULT_DB_PATH),
    compare: Annotated[
        str | None,
        typer.Option("--compare", help="Compare two ids 'left:right' (benchmark kind)"),
    ] = None,
    metric: Annotated[
        str | None,
        typer.Option("--metric", help="Metric name for a single-series chart"),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Replace an existing ordinary output file"),
    ] = False,
) -> None:
    """Generate an offline SVG chart."""
    database = None
    try:
        database = _open_database(db)
        repository = Repository(database)
        source_roots = _imported_source_roots(repository)
        output_target = _resolve_output(
            output, db=db, source_roots=source_roots, overwrite=overwrite
        )
        svg = _build_chart(repository, compare, metric)
    except (
        QueryError,
        ComparisonError,
        ChartError,
        DatabaseNotFoundError,
        OutputProtectionError,
    ) as exc:
        console.print(f"[red]✗ {exc}[/red]")
        raise typer.Exit(1) from None
    finally:
        if database is not None:
            database.close()

    output_target.write_text(svg, encoding="utf-8")
    console.print(f"[green]✓ Wrote chart to {output_target}[/green]")


def _build_chart(repository: Repository, compare: str | None, metric: str | None) -> str:
    if compare:
        if ":" not in compare:
            raise QueryError("--compare expects 'left:right'")
        left, right = compare.split(":", 1)
        left_record = repository.get_benchmark_run(left)
        right_record = repository.get_benchmark_run(right)
        if left_record is None or right_record is None:
            raise QueryError("one or both compare ids not found")
        result = compare_records(left_record, right_record, kind="benchmark")
        return comparison_chart_svg(
            result, title=f"{result.left_identity} vs {result.right_identity}"
        )

    if metric:
        benchmarks = repository.list_entities("benchmark", sort="id")
        if not benchmarks:
            raise ChartError("no benchmarks available to chart")
        labels = [b.get("benchmark_run_id", "?") for b in benchmarks]
        values = [b.get(metric) for b in benchmarks]
        return bar_chart_svg(labels, values, title=metric, unit=_metric_unit(metric))

    raise ChartError("provide --compare or --metric")


def _metric_unit(metric: str) -> str:
    from llm_benchkit.results.models import METRIC_UNITS

    return METRIC_UNITS.get(metric, "")


__all__ = ["results_app"]
