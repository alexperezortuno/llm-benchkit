"""Standalone Markdown and HTML report rendering.

The HTML report is fully self-contained: all CSS is inlined and all charts are
embedded SVG, so the file renders correctly with no network access.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime
from typing import Any

from llm_benchkit.results.exporters import export_markdown_table
from llm_benchkit.results.models import METRIC_LABELS, METRIC_UNITS

_REPORT_TABULAR_EXCLUDED = frozenset(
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


def _escape(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _tabular_columns(rows: list[dict[str, Any]]) -> list[str]:
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key in _REPORT_TABULAR_EXCLUDED or key in seen:
                continue
            seen.add(key)
            columns.append(key)
    return columns


def _scalar(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return str(value)
    return value


def _metric_rows(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for name, label in METRIC_LABELS.items():
        value = record.get(name)
        if value is None:
            continue
        unit = METRIC_UNITS.get(name, "")
        rows.append((label, f"{value:.6g}", unit))
    return rows


def _md_inline(value: Any) -> str:
    """Render a value safely as inline Markdown code, one line only."""
    text = str(value).replace("`", "'").replace("\r", " ").replace("\n", " ")
    return f"`{text}`"


def _render_evidence_reference_rows_markdown(lines: list[str], data: dict[str, Any]) -> None:
    references = data.get("evidence_references") or []
    if not references:
        return
    lines.append("## Evidence References")
    lines.append("")
    for ref in references:
        entity = f"{ref.get('entity_type')}/{ref.get('entity_identity')}"
        role = ref.get("role") or "-"
        relative_path = ref.get("relative_path") or "-"
        availability = ref.get("availability") or "unknown"
        lines.append(f"- {_md_inline(entity)} {role}: {_md_inline(relative_path)} [{availability}]")
    lines.append("")


def _render_matrix_metrics_markdown(lines: list[str], data: dict[str, Any]) -> None:
    matrix_metrics = data.get("matrix_metrics") or []
    if not matrix_metrics:
        return
    lines.append("## Metric Provenance")
    lines.append("")
    for entry in matrix_metrics:
        provenance = entry.get("metrics_provenance") or {}
        provenance_parts = [f"{k}: {v}" for k, v in sorted(provenance.items())]
        missing = entry.get("missing_evidence") or []
        line = (
            f"- {_md_inline(entry.get('matrix_run_id'))} / "
            f"{_md_inline(entry.get('configuration_id'))} — benchmark "
            f"{_md_inline(entry.get('benchmark_run_id') or '-')}"
        )
        if provenance_parts:
            line += " — provenance: " + ", ".join(provenance_parts)
        if missing:
            line += " — missing evidence: " + ", ".join(missing)
        lines.append(line)
    lines.append("")


def render_markdown_report(data: dict[str, Any]) -> str:
    """Render a Markdown report from a report data dict."""
    lines: list[str] = []
    lines.append(f"# {data.get('title', 'Results report')}")
    lines.append("")
    lines.append(f"Generated: {data.get('generated_at', '')}")
    lines.append(f"Database: `{data.get('database', '')}`")
    lines.append("")

    summary = data.get("summary") or {}
    if summary:
        lines.append("## Summary")
        lines.append("")
        for key, value in summary.items():
            lines.append(f"- **{key.replace('_', ' ').title()}:** {value}")
        lines.append("")

    benchmarks = data.get("benchmarks") or []
    if benchmarks:
        lines.append("## Benchmarks")
        lines.append("")
        lines.append(export_markdown_table(benchmarks))
        lines.append("")

    matrices = data.get("matrices") or []
    if matrices:
        lines.append("## Matrices")
        lines.append("")
        lines.append(export_markdown_table(matrices))
        lines.append("")

    comparisons = data.get("comparisons") or []
    if comparisons:
        lines.append("## Comparisons")
        lines.append("")
        for comparison in comparisons:
            lines.append(
                f"### {comparison.get('left_identity')} vs {comparison.get('right_identity')}"
            )
            lines.append("")
            lines.append(f"**Status:** {comparison.get('status')}")
            if comparison.get("controlled_differences"):
                lines.append(
                    f"**Controlled differences:** {', '.join(comparison['controlled_differences'])}"
                )
            if comparison.get("warnings"):
                lines.append("")
                lines.append("**Warnings:**")
                for warning in comparison["warnings"]:
                    lines.append(f"- {warning}")
            if comparison.get("reasons"):
                lines.append("")
                lines.append("**Not comparable because:**")
                for reason in comparison["reasons"]:
                    lines.append(f"- {reason}")
            lines.append("")
            metric_table = []
            for metric in comparison.get("metrics", []):
                if metric.get("left") is None and metric.get("right") is None:
                    continue
                metric_table.append(
                    {
                        "Metric": metric.get("label") or metric.get("name"),
                        "Left": _fmt_number(metric.get("left")),
                        "Right": _fmt_number(metric.get("right")),
                        "Delta": _fmt_number(metric.get("delta")),
                        "Change %": _fmt_number(metric.get("pct_change")),
                        "Unit": metric.get("unit", ""),
                    }
                )
            if metric_table:
                lines.append(export_markdown_table(metric_table))
                lines.append("")

    _render_evidence_reference_rows_markdown(lines, data)
    _render_matrix_metrics_markdown(lines, data)
    return "\n".join(lines)


def _fmt_number(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_html_report(data: dict[str, Any]) -> str:
    """Render a standalone HTML report from a report data dict."""
    title = _escape(data.get("title", "Results report"))
    generated_at = _escape(data.get("generated_at", ""))
    database = _escape(data.get("database", ""))

    body: list[str] = []
    body.append(f"<h1>{title}</h1>")
    body.append(
        f'<p class="meta">Generated: {generated_at} &middot; Database: <code>{database}</code></p>'
    )

    summary = data.get("summary") or {}
    if summary:
        body.append("<h2>Summary</h2>")
        body.append('<div class="cards">')
        for key, value in summary.items():
            body.append(
                f'<div class="card"><div class="value">{_escape(value)}</div>'
                f'<div class="label">{_escape(key.replace("_", " ").title())}</div></div>'
            )
        body.append("</div>")

    benchmarks = data.get("benchmarks") or []
    if benchmarks:
        body.append("<h2>Benchmarks</h2>")
        body.append(_html_table(benchmarks))

    matrices = data.get("matrices") or []
    if matrices:
        body.append("<h2>Matrices</h2>")
        body.append(_html_table(matrices))

    comparisons = data.get("comparisons") or []
    for comparison in comparisons:
        left = _escape(comparison.get("left_identity"))
        right = _escape(comparison.get("right_identity"))
        status = _escape(comparison.get("status"))
        status_class = status.lower().replace("_", "-")
        body.append(f"<h2>Comparison: {left} vs {right}</h2>")
        body.append(f'<p class="status {status_class}">Status: {status}</p>')
        if comparison.get("controlled_differences"):
            body.append(
                "<p><strong>Controlled differences:</strong> "
                f"{_escape(', '.join(comparison['controlled_differences']))}</p>"
            )
        if comparison.get("warnings"):
            body.append('<ul class="warnings">')
            for warning in comparison["warnings"]:
                body.append(f"<li>{_escape(warning)}</li>")
            body.append("</ul>")
        if comparison.get("reasons"):
            body.append('<ul class="reasons">')
            for reason in comparison["reasons"]:
                body.append(f"<li>{_escape(reason)}</li>")
            body.append("</ul>")
        metric_rows = [
            m
            for m in comparison.get("metrics", [])
            if m.get("left") is not None or m.get("right") is not None
        ]
        if metric_rows:
            body.append(_html_metric_table(metric_rows))

    charts = data.get("charts") or []
    if charts:
        body.append("<h2>Charts</h2>")
        for chart in charts:
            body.append(f"<h3>{_escape(chart.get('title', ''))}</h3>")
            body.append(chart.get("svg", ""))

    references = data.get("evidence_references") or []
    if references:
        body.append("<h2>Evidence References</h2>")
        body.append('<ul class="references">')
        for ref in references:
            entity = f"{ref.get('entity_type')}/{ref.get('entity_identity')}"
            role = ref.get("role") or "-"
            relative_path = ref.get("relative_path") or "-"
            availability = ref.get("availability") or "unknown"
            body.append(
                f"<li><code>{_escape(entity)}</code> {_escape(role)}: "
                f"<code>{_escape(relative_path)}</code> [{_escape(availability)}]</li>"
            )
        body.append("</ul>")

    matrix_metrics = data.get("matrix_metrics") or []
    if matrix_metrics:
        body.append("<h2>Metric Provenance</h2>")
        body.append('<ul class="provenance">')
        for entry in matrix_metrics:
            provenance = entry.get("metrics_provenance") or {}
            provenance_parts = [f"{k}: {v}" for k, v in sorted(provenance.items())]
            missing = entry.get("missing_evidence") or []
            body.append(
                f"<li><code>{_escape(entry.get('matrix_run_id'))}</code> / "
                f"<code>{_escape(entry.get('configuration_id'))}</code> — benchmark "
                f"<code>{_escape(entry.get('benchmark_run_id') or '-')}</code>"
            )
            if provenance_parts:
                body.append(f" — provenance: {_escape(', '.join(provenance_parts))}")
            if missing:
                body.append(f" — missing evidence: {_escape(', '.join(missing))}")
            body.append("</li>")
        body.append("</ul>")

    css = """
    :root { color-scheme: light dark; }
    body {
      font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
      max-width: 1100px; margin: 0 auto; padding: 2rem 1.5rem;
      color: #1a202c; background: #ffffff; line-height: 1.5;
    }
    @media (prefers-color-scheme: dark) {
      body { color: #e2e8f0; background: #1a202c; }
      svg text { fill: #e2e8f0; }
      table, th, td { border-color: #4a5568; }
    }
    h1 { font-size: 1.8rem; }
    h2 { margin-top: 2rem; border-bottom: 2px solid #e2e8f0; padding-bottom: 0.25rem; }
    .meta { color: #718096; }
    code { background: #f7fafc; padding: 0.1rem 0.35rem; border-radius: 4px; }
    .cards { display: flex; flex-wrap: wrap; gap: 0.75rem; }
    .card { border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.75rem 1rem; min-width: 8rem; }
    .card .value { font-size: 1.5rem; font-weight: 700; }
    .card .label { color: #718096; font-size: 0.85rem; }
    table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.9rem; }
    th, td {
      border: 1px solid #e2e8f0; padding: 0.4rem 0.6rem;
      text-align: left; vertical-align: top;
    }
    th { background: #f7fafc; }
    .status { font-weight: 700; }
    .comparable { color: #2f855a; }
    .comparable-with-warnings { color: #b7791f; }
    .not-comparable { color: #c53030; }
    .insufficient-evidence { color: #718096; }
    .warnings { color: #b7791f; }
    .reasons { color: #c53030; }
    svg { max-width: 100%; height: auto; }
    """

    html_doc = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{title}</title>",
        f"<style>{css}</style>",
        "</head>",
        "<body>",
        *body,
        "</body>",
        "</html>",
    ]
    return "\n".join(html_doc)


def _html_table(rows: list[dict[str, Any]]) -> str:
    columns = _tabular_columns(rows)
    parts = ["<table><thead><tr>"]
    for column in columns:
        parts.append(f"<th>{_escape(column)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for column in columns:
            parts.append(f"<td>{_escape(_scalar(row.get(column)))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def _html_metric_table(metrics: list[dict[str, Any]]) -> str:
    parts = [
        "<table><thead><tr><th>Metric</th><th>Left</th><th>Right</th>"
        "<th>Delta</th><th>Change %</th><th>Unit</th></tr></thead><tbody>"
    ]
    for metric in metrics:
        parts.append("<tr>")
        parts.append(f"<td>{_escape(metric.get('label') or metric.get('name'))}</td>")
        parts.append(f"<td>{_fmt_number(metric.get('left'))}</td>")
        parts.append(f"<td>{_fmt_number(metric.get('right'))}</td>")
        parts.append(f"<td>{_fmt_number(metric.get('delta'))}</td>")
        parts.append(f"<td>{_fmt_number(metric.get('pct_change'))}</td>")
        parts.append(f"<td>{_escape(metric.get('unit', ''))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def report_timestamp() -> str:
    """Return the current UTC timestamp for report metadata."""
    return datetime.now(UTC).isoformat()


__all__ = [
    "render_html_report",
    "render_markdown_report",
    "report_timestamp",
]
