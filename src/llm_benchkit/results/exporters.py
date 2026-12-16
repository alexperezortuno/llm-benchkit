"""Deterministic exporters for normalized results and comparisons."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from llm_benchkit.results.models import (
    METRIC_LABELS,
    METRIC_UNITS,
    decode_record,
)

# Columns excluded from tabular exports (internal keys and verbose payloads).
_TABULAR_EXCLUDED = frozenset(
    {
        "id",
        "source_identity",
        "source_fingerprint",
        "source_timestamps",
        "native_metrics",
        "effective_config",
        "benchmark_params",
        "metrics_provenance",
        "metric_availability",
    }
)


class ExportError(ValueError):
    """Raised for unsupported export formats or invalid export targets."""


# Spreadsheet formula triggers. A textual CSV cell beginning with any of these
# (or with one of them hidden behind leading whitespace/control characters)
# could be interpreted as a formula by a spreadsheet application. Such cells
# are neutralized by prefixing a single quote, per the OWASP CSV-injection
# guidance. Numeric values are never neutralized: a negative metric such as
# ``-5.0`` is a number, not a formula, and is written verbatim.
_CSV_FORMULA_TRIGGERS = "=+-@"
_CSV_LEADING_CONTROL = "=+-@\t\r\n"
_CSV_STRIP = " \t\r\n\v\f"


def _neutralize_csv_text(value: str) -> str:
    """Neutralize a textual CSV cell that begins with a formula trigger.

    Only string values pass through this path; numbers, booleans and nulls are
    handled by the CSV writer as-is. Returns the unchanged string when the
    cell is not dangerous, otherwise the string prefixed with a single quote.
    """
    if not value:
        return value
    if value[0] in _CSV_LEADING_CONTROL:
        return "'" + value
    stripped = value.lstrip(_CSV_STRIP)
    if stripped and stripped[0] in _CSV_FORMULA_TRIGGERS:
        return "'" + value
    return value


def _csv_cell(value: Any) -> Any:
    """Serialize a value for a CSV cell, protecting textual cells."""
    scalar = _scalar(value)
    if isinstance(scalar, str):
        return _neutralize_csv_text(scalar)
    return scalar


def _tabular_columns(rows: list[dict[str, Any]]) -> list[str]:
    """Return the stable, ordered column list for a set of rows."""
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key in _TABULAR_EXCLUDED or key in seen:
                continue
            seen.add(key)
            columns.append(key)
    return columns


def _scalar(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, default=str)
    return value


def export_json(payload: Any, *, indent: int = 2) -> str:
    """Serialize a payload to deterministic JSON text."""
    return json.dumps(payload, indent=indent, sort_keys=True, default=str)


def export_csv(rows: list[dict[str, Any]]) -> str:
    """Serialize rows to deterministic CSV text with a header row.

    Textual cells that could be interpreted as a spreadsheet formula are
    neutralized with a leading single quote (see ``_neutralize_csv_text``).
    Numeric cells are written verbatim so negative metrics keep their value.
    """
    columns = _tabular_columns(rows)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_csv_cell(row.get(column)) for column in columns])
    return buffer.getvalue()


def export_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Serialize rows to a Markdown table."""
    columns = _tabular_columns(rows)
    if not columns:
        return ""
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, separator]
    for row in rows:
        cells = [_format_cell(_scalar(row.get(column))) for column in columns]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def export_rows(rows: list[dict[str, Any]], fmt: str) -> str:
    """Export decoded rows in the requested format."""
    decoded = [decode_record(dict(row)) for row in rows]
    if fmt == "json":
        return export_json(decoded)
    if fmt == "csv":
        return export_csv(decoded)
    if fmt == "markdown":
        return export_markdown_table(decoded)
    raise ExportError(f"Unsupported export format: {fmt}")


def comparison_metric_label(name: str) -> str:
    return METRIC_LABELS.get(name, name)


def comparison_metric_unit(name: str) -> str:
    return METRIC_UNITS.get(name, "")


__all__ = [
    "ExportError",
    "comparison_metric_label",
    "comparison_metric_unit",
    "export_csv",
    "export_json",
    "export_markdown_table",
    "export_rows",
]
