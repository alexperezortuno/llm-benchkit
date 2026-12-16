"""Context benchmark evidence persistence.

Writes a self-contained evidence directory under
``<output>/context/<timestamp>-<run_id>/``. All artifacts are JSON or Markdown
and remain fully offline.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_benchkit.context.models import ContextResult


class ContextEvidenceError(Exception):
    """Failed to persist context evidence."""


class ContextEvidenceManager:
    """Manages context benchmark evidence persistence."""

    def __init__(self, output_dir: Path, run_id: str | None = None):
        self.output_dir = Path(output_dir)
        self.run_id = run_id or str(uuid.uuid4())[:8]
        self.run_dir: Path | None = None
        self._evidence_paths: dict[str, str] = {}

    def create_run_directory(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = self.output_dir / "context" / f"{timestamp}-{self.run_id}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir

    def get_evidence_paths(self) -> dict[str, str]:
        return self._evidence_paths.copy()

    def persist_plan(self, plan: dict[str, Any]) -> None:
        self._write_json("plan.json", plan)

    def persist_dataset_manifest(self, manifest: dict[str, Any]) -> None:
        self._write_json("dataset-manifest.json", manifest)

    def persist_cases(self, cases: list[dict[str, Any]]) -> None:
        self._write_json("cases.json", cases)

    def persist_result(self, result: ContextResult) -> None:
        data = result.to_dict()
        data["evidence_paths"] = self._evidence_paths.copy()
        self._write_json("context.json", data)
        result.evidence_paths = self._evidence_paths.copy()

    def persist_report(self, result: ContextResult) -> None:
        self._write_text("report.md", self._render_report(result))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _write_json(self, filename: str, data: Any) -> None:
        self._require_run_dir()
        path = self.run_dir / filename
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        temp.replace(path)
        self._evidence_paths[filename.removesuffix(".json")] = str(path)

    def _write_text(self, filename: str, text: str) -> None:
        self._require_run_dir()
        path = self.run_dir / filename
        path.write_text(text, encoding="utf-8")
        self._evidence_paths[filename.removesuffix(".md")] = str(path)

    def _require_run_dir(self) -> None:
        if self.run_dir is None:
            raise ContextEvidenceError("run directory not created")

    @staticmethod
    def _render_report(result: ContextResult) -> str:
        stats = result.statistics
        lines = [
            "# Context Benchmark Report",
            "",
            f"**Run ID:** {result.run_id}",
            f"**Suite:** {result.suite}",
            f"**Mode:** {result.mode}",
            f"**Model:** {result.model}",
            f"**Status:** {result.status.value}",
            f"**Runtime Version:** {result.runtime_version or 'unknown'}",
            "",
            "## Dataset",
            "",
            f"- **Generator version:** {result.dataset.get('generator_version', 'unknown')}",
            f"- **Seed:** {result.dataset.get('dataset_seed', 'unknown')}",
            f"- **Fingerprint:** {result.dataset.get('dataset_fingerprint', 'unknown')}",
            "",
            "## Results",
            "",
        ]
        if stats is not None:
            d = stats.to_dict()
            lines.extend(
                [
                    f"- **Planned cases:** {d['planned_cases']}",
                    f"- **Skipped cases:** {d['skipped_cases']}",
                    f"- **Attempted cases:** {d['attempted_cases']}",
                    f"- **Failed cases:** {d['failed_cases']}",
                    f"- **Evaluated cases:** {d['evaluated_cases']}",
                    f"- **Success cases:** {d['success_cases']}",
                    f"- **Exact-match accuracy:** {d['exact_match_accuracy']}",
                    f"- **Needle-retrieval accuracy:** {d['needle_retrieval_accuracy']}",
                    f"- **Complete-retrieval accuracy:** {d['complete_retrieval_accuracy']}",
                    f"- **Execution success rate:** {d['execution_success_rate']}",
                    f"- **Context overflow count:** {d['context_overflow_count']}",
                ]
            )
        else:
            lines.append("- No statistics available")

        if result.error:
            lines.extend(["", "## Error", "", result.error])

        if result.evidence_paths:
            lines.extend(["", "## Evidence", ""])
            for key, path in result.evidence_paths.items():
                lines.append(f"- **{key}:** `{path}`")

        lines.append("")
        return "\n".join(lines)


__all__ = ["ContextEvidenceError", "ContextEvidenceManager"]
