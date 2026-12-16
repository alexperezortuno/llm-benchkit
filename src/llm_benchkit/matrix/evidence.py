"""Matrix evidence persistence."""

import json
import platform
from pathlib import Path
from typing import Any

from llm_benchkit.matrix.models import MatrixPlan, MatrixState


class MatrixEvidenceManager:
    """Persist matrix run artifacts under the shared results directory."""

    def __init__(self, base_dir: Path, run_id: str):
        self.base_dir = Path(base_dir)
        self.run_id = run_id
        self.run_dir = self.base_dir / "matrices" / run_id
        self.matrix_definition_file = self.run_dir / "matrix-definition.json"
        self.baseline_config_file = self.run_dir / "baseline-configuration.json"
        self.execution_plan_file = self.run_dir / "execution-plan.json"
        self.checkpoint_file = self.run_dir / "checkpoint.json"
        self.matrix_results_file = self.run_dir / "matrix-results.json"
        self.environment_file = self.run_dir / "environment.json"
        self.report_file = self.run_dir / "report.md"

    def create_run_directory(self) -> Path:
        """Create the matrix run directory and return it."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir

    # ------------------------------------------------------------------
    # Writers
    # ------------------------------------------------------------------
    def persist_matrix_definition(self, definition: dict[str, Any]) -> None:
        """Persist the matrix definition."""
        self._write_json(self.matrix_definition_file, definition)

    def persist_baseline_configuration(self, configuration: dict[str, Any]) -> None:
        """Persist the baseline configuration."""
        self._write_json(self.baseline_config_file, configuration)

    def persist_execution_plan(self, plan: MatrixPlan) -> None:
        """Persist the execution plan."""
        self._write_json(self.execution_plan_file, plan.to_dict())

    def persist_matrix_results(self, plan: MatrixPlan) -> None:
        """Persist the matrix results."""
        self._write_json(self.matrix_results_file, plan.to_dict())

    def persist_environment(self, environment: dict[str, Any] | None = None) -> None:
        """Persist an environment snapshot."""
        payload = environment or {
            "python_version": platform.python_version(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        }
        self._write_json(self.environment_file, payload)

    def persist_report(self, plan: MatrixPlan, state: MatrixState) -> None:
        """Persist the human-readable report."""
        self.report_file.parent.mkdir(parents=True, exist_ok=True)
        self.report_file.write_text(self._build_report(plan, state), encoding="utf-8")

    def _write_json(self, path: Path, payload: Any) -> None:
        """Write JSON evidence atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
        temp.replace(path)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    def _build_report(self, plan: MatrixPlan, state: MatrixState) -> str:
        """Render the Markdown report."""
        succeeded = [c for c in plan.configurations if c.state.value == "SUCCESS"]
        failed = [c for c in plan.configurations if c.state.value == "FAILED"]
        pending = [c for c in plan.configurations if c.state.value == "PENDING"]
        interrupted = [c for c in plan.configurations if c.state.value == "INTERRUPTED"]

        lines = [
            "# Matrix Execution Report",
            "",
            f"**Matrix:** {plan.matrix_name}",
            f"**Run ID:** {plan.matrix_run_id}",
            f"**State:** {state.value}",
            f"**Strategy:** {plan.strategy}",
            f"**Created:** {plan.created_at}",
            f"**Completed:** {plan.completed_at or 'n/a'}",
            "",
            "## Counts",
            "",
            f"- Total generated: {plan.total_generated}",
            f"- Excluded: {plan.excluded}",
            f"- Duplicates removed: {plan.duplicate}",
            f"- Invalid: {plan.invalid}",
            f"- Executable: {plan.executable}",
            "",
            "## Progress",
            "",
            f"- Success: {len(succeeded)}",
            f"- Failed: {len(failed)}",
            f"- Interrupted: {len(interrupted)}",
            f"- Pending: {len(pending)}",
            "",
            "## Configuration Outcomes",
            "",
            "| # | Configuration ID | State | Attempts | Decode t/s | Prefill t/s | TTFT ms |",
            "|---|-----------------|-------|----------|-------------|--------------|---------|",
        ]

        for configuration in plan.configurations:
            decode = (
                f"{configuration.generation_throughput:.2f}"
                if configuration.generation_throughput is not None
                else "n/a"
            )
            prefill = (
                f"{configuration.prompt_throughput:.2f}"
                if configuration.prompt_throughput is not None
                else "n/a"
            )
            ttft = f"{configuration.ttft_ms:.2f}" if configuration.ttft_ms is not None else "n/a"
            lines.append(
                f"| {configuration.index + 1} | `{configuration.id.short()}` | "
                f"{configuration.state.value} | {configuration.attempt} | {decode} | "
                f"{prefill} | {ttft} |"
            )
            if configuration.benchmark_run_id:
                lines.append(f"| | benchmark run: `{configuration.benchmark_run_id}` | | | | | |")

        if failed:
            lines.extend(["", "## Failures", ""])
            for configuration in failed:
                lines.append(
                    f"- `{configuration.id.short()}`: {configuration.error or 'unknown error'}"
                )

        lines.extend(["", "## Evidence References", ""])
        for key, path in self.get_evidence_paths().items():
            lines.append(f"- **{key}:** `{path}`")

        return "\n".join(lines) + "\n"

    def get_evidence_paths(self) -> dict[str, str]:
        """Return all matrix evidence file paths."""
        return {
            "matrix_definition": str(self.matrix_definition_file),
            "baseline_configuration": str(self.baseline_config_file),
            "execution_plan": str(self.execution_plan_file),
            "checkpoint": str(self.checkpoint_file),
            "matrix_results": str(self.matrix_results_file),
            "environment": str(self.environment_file),
            "report": str(self.report_file),
        }


__all__ = ["MatrixEvidenceManager"]
