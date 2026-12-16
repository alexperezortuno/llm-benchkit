"""Offline SVG chart generation using only the standard library.

Charts are deterministic, self-contained SVG documents with no external
stylesheets, scripts or image resources. They are written to files so the
reports stay fully offline.
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from typing import Any

from llm_benchkit.results.models import METRIC_LABELS, METRIC_UNITS

_PADDING = 48
_BAR_GAP = 16
_BAR_MIN_WIDTH = 24
_HEIGHT = 300
_AXIS_COLOR = "#4a5568"
_BAR_COLORS = ("#6366f1", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4")


class ChartError(ValueError):
    """Raised when a chart cannot be rendered from the inputs."""


def _escape(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _nice_max(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 10 ** (len(str(int(value))) - 1) if value >= 1 else 0.1
    return float(int(value / magnitude + 1) * magnitude)


def bar_chart_svg(
    labels: Iterable[str],
    values: Iterable[float | None],
    *,
    title: str = "",
    unit: str = "",
    series_name: str = "value",
    color: str = _BAR_COLORS[0],
) -> str:
    """Render a single-series vertical bar chart as an SVG document."""
    label_list = list(labels)
    value_list = list(values)
    if len(label_list) != len(value_list):
        raise ChartError("labels and values must have the same length")
    if not label_list:
        raise ChartError("cannot render an empty bar chart")

    numeric = [v for v in value_list if v is not None]
    if not numeric:
        raise ChartError("cannot render a bar chart with no numeric values")

    max_value = max(numeric)
    scale_max = _nice_max(max_value)
    chart_width = max(320.0, len(label_list) * (_BAR_MIN_WIDTH + _BAR_GAP) + 2 * _PADDING)
    chart_height = _HEIGHT + 2 * _PADDING
    plot_height = _HEIGHT

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{chart_width:.0f}" '
        f'height="{chart_height:.0f}" viewBox="0 0 {chart_width:.0f} {chart_height:.0f}" '
        f'font-family="sans-serif">'
    )
    if title:
        parts.append(
            f'<text x="{chart_width / 2:.1f}" y="28" text-anchor="middle" '
            f'font-size="16" font-weight="bold" fill="#1a202c">{_escape(title)}</text>'
        )

    baseline = _PADDING + plot_height
    parts.append(
        f'<line x1="{_PADDING}" y1="{baseline:.1f}" '
        f'x2="{chart_width - _PADDING:.1f}" y2="{baseline:.1f}" '
        f'stroke="{_AXIS_COLOR}" stroke-width="1"/>'
    )

    grid_lines = 5
    for i in range(grid_lines + 1):
        value = scale_max * i / grid_lines
        y = baseline - (value / scale_max) * plot_height
        parts.append(
            f'<line x1="{_PADDING}" y1="{y:.1f}" '
            f'x2="{chart_width - _PADDING:.1f}" y2="{y:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_PADDING - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="{_AXIS_COLOR}">{_escape(f"{value:.4g}")}</text>'
        )

    slot_width = (chart_width - 2 * _PADDING) / len(label_list)
    bar_width = max(_BAR_MIN_WIDTH, slot_width - _BAR_GAP)
    for index, (label, value) in enumerate(zip(label_list, value_list, strict=False)):
        x = _PADDING + index * slot_width + (slot_width - bar_width) / 2
        if value is None:
            parts.append(
                f'<text x="{x + bar_width / 2:.1f}" y="{baseline - 6:.1f}" '
                f'text-anchor="middle" font-size="11" fill="#a0aec0">-</text>'
            )
        else:
            height = (value / scale_max) * plot_height
            y = baseline - height
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                f'height="{height:.1f}" fill="{color}" rx="2"/>'
            )
            parts.append(
                f'<text x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" '
                f'text-anchor="middle" font-size="11" fill="#2d3748">'
                f"{_escape(f'{value:.4g}')}</text>"
            )
        parts.append(
            f'<text x="{x + bar_width / 2:.1f}" y="{baseline + 16:.1f}" '
            f'text-anchor="middle" font-size="11" fill="#4a5568">'
            f"{_escape(label)}</text>"
        )

    if unit:
        parts.append(
            f'<text x="{_PADDING}" y="{_PADDING - 8:.1f}" '
            f'font-size="11" fill="{_AXIS_COLOR}">unit: {_escape(unit)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def grouped_bar_chart_svg(
    labels: Iterable[str],
    left_values: Iterable[float | None],
    right_values: Iterable[float | None],
    *,
    title: str = "",
    unit: str = "",
    left_name: str = "left",
    right_name: str = "right",
) -> str:
    """Render a grouped bar chart comparing two series."""
    label_list = list(labels)
    left = list(left_values)
    right = list(right_values)
    if not (len(label_list) == len(left) == len(right)):
        raise ChartError("labels and both value series must have equal length")
    if not label_list:
        raise ChartError("cannot render an empty grouped bar chart")

    numeric = [v for v in left + right if v is not None]
    if not numeric:
        raise ChartError("cannot render a grouped bar chart with no numeric values")

    scale_max = _nice_max(max(numeric))
    chart_width = max(360.0, len(label_list) * 72 + 2 * _PADDING)
    chart_height = _HEIGHT + 2 * _PADDING
    plot_height = _HEIGHT

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{chart_width:.0f}" '
        f'height="{chart_height:.0f}" viewBox="0 0 {chart_width:.0f} {chart_height:.0f}" '
        f'font-family="sans-serif">'
    )
    if title:
        parts.append(
            f'<text x="{chart_width / 2:.1f}" y="28" text-anchor="middle" '
            f'font-size="16" font-weight="bold" fill="#1a202c">{_escape(title)}</text>'
        )

    baseline = _PADDING + plot_height
    parts.append(
        f'<line x1="{_PADDING}" y1="{baseline:.1f}" '
        f'x2="{chart_width - _PADDING:.1f}" y2="{baseline:.1f}" '
        f'stroke="{_AXIS_COLOR}" stroke-width="1"/>'
    )

    slot_width = (chart_width - 2 * _PADDING) / len(label_list)
    group_width = min(slot_width - 8, 56)
    bar_width = group_width / 2
    colors = (_BAR_COLORS[0], _BAR_COLORS[1])
    for index, label in enumerate(label_list):
        center = _PADDING + index * slot_width + slot_width / 2
        for series, values, _name, color in (
            (0, left, left_name, colors[0]),
            (1, right, right_name, colors[1]),
        ):
            value = values[index]
            x = center - group_width / 2 + series * (group_width / 2)
            if value is None:
                continue
            height = (value / scale_max) * plot_height
            y = baseline - height
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width - 2:.1f}" '
                f'height="{height:.1f}" fill="{color}" rx="1"/>'
            )
        parts.append(
            f'<text x="{center:.1f}" y="{baseline + 16:.1f}" '
            f'text-anchor="middle" font-size="11" fill="#4a5568">'
            f"{_escape(label)}</text>"
        )

    # Legend.
    legend_x = chart_width - _PADDING
    for series, name, color in (
        (0, left_name, colors[0]),
        (1, right_name, colors[1]),
    ):
        x = legend_x - 130 + series * 70
        parts.append(f'<rect x="{x:.1f}" y="24" width="12" height="12" fill="{color}" rx="2"/>')
        parts.append(
            f'<text x="{x + 16:.1f}" y="34" font-size="11" fill="#2d3748">{_escape(name)}</text>'
        )

    if unit:
        parts.append(
            f'<text x="{_PADDING}" y="{_PADDING - 8:.1f}" '
            f'font-size="11" fill="{_AXIS_COLOR}">unit: {_escape(unit)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def comparison_chart_svg(
    result: Any,
    *,
    title: str = "Metric comparison",
) -> str:
    """Render a grouped bar chart from a comparison result."""
    labels: list[str] = []
    left_values: list[float | None] = []
    right_values: list[float | None] = []
    for metric in result.metrics:
        if metric.left is None and metric.right is None:
            continue
        labels.append(metric.label or metric.name)
        left_values.append(metric.left)
        right_values.append(metric.right)
    if not labels:
        raise ChartError("comparison has no metric values to chart")
    unit = METRIC_UNITS.get(result.metrics[0].name, "") if result.metrics else ""
    return grouped_bar_chart_svg(
        labels,
        left_values,
        right_values,
        title=title,
        unit=unit,
        left_name=result.left_identity,
        right_name=result.right_identity,
    )


def metric_label(name: str) -> str:
    return METRIC_LABELS.get(name, name)


__all__ = [
    "ChartError",
    "bar_chart_svg",
    "comparison_chart_svg",
    "grouped_bar_chart_svg",
    "metric_label",
]
