"""Benchmark evidence persistence."""

import json
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_benchkit.benchmark.models import (
    BenchmarkConfigWithDefaults,
    BenchmarkResult,
    BenchmarkSample,
    BenchmarkStatistics,
)
from llm_benchkit.runtime import LifecycleResult


class EvidencePersistenceError(Exception):
    """Failed to persist benchmark evidence."""

    def __init__(self, cause: Exception, run_dir: Path):
        self.cause = cause
        self.run_dir = run_dir
        super().__init__(f"Failed to persist benchmark evidence to {run_dir}: {cause}")


class BenchmarkEvidenceManager:
    """Manages benchmark evidence persistence."""

    def __init__(self, output_dir: Path, run_id: str | None = None):
        self.output_dir = Path(output_dir)
        self.run_id = run_id or str(uuid.uuid4())[:8]
        self.run_dir: Path | None = None
        self._evidence_paths: dict[str, str] = {}

    def create_run_directory(self) -> Path:
        """Create unique run directory."""
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = self.output_dir / "benchmarks" / f"{timestamp}-{self.run_id}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        (self.run_dir / "requests").mkdir(exist_ok=True)
        (self.run_dir / "responses").mkdir(exist_ok=True)

        return self.run_dir

    def get_run_directory(self) -> Path | None:
        """Get the current run directory."""
        return self.run_dir

    def persist_configuration(
        self,
        benchmark_config: BenchmarkConfigWithDefaults,
        runtime_config: dict[str, Any],
        model_config: dict[str, Any],
        parameters_config: dict[str, Any],
    ) -> None:
        """Persist initial benchmark configuration."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        config_data = {
            "benchmark": benchmark_config.model_dump(mode="json"),
            "runtime": runtime_config,
            "model": model_config,
            "parameters": parameters_config,
        }
        path = self.run_dir / "configuration.json"
        self._write_json_atomic(path, config_data)
        self._evidence_paths["configuration"] = str(path)

    def persist_plan(
        self,
        plan: dict[str, Any],
    ) -> None:
        """Persist benchmark execution plan."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        path = self.run_dir / "plan.json"
        self._write_json_atomic(path, plan)
        self._evidence_paths["plan"] = str(path)

    def persist_environment(self, environment: dict[str, Any]) -> None:
        """Persist environment snapshot."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        path = self.run_dir / "environment.json"
        self._write_json_atomic(path, environment)
        self._evidence_paths["environment"] = str(path)

    def persist_fingerprints(self, fingerprints: dict[str, Any]) -> None:
        """Persist fingerprinting results."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        path = self.run_dir / "fingerprints.json"
        self._write_json_atomic(path, fingerprints)
        self._evidence_paths["fingerprints"] = str(path)

    def persist_runtime_reference(self, lifecycle: LifecycleResult) -> None:
        """Persist reference to runtime evidence."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        ref = {
            "runtime_run_id": lifecycle.run_id,
            "runtime_evidence_directory": str(
                Path(lifecycle.evidence_paths.get("configuration", "")).parent
            ),
            "runtime_lifecycle_status": lifecycle.overall_status,
            "runtime_cleanup_verification": {
                "process_exit_verified": lifecycle.process_exit_verified,
                "process_group_cleanup_verified": lifecycle.process_group_cleanup_verified,
                "port_release_verified": lifecycle.port_release_verified,
            },
            "runtime_evidence_paths": lifecycle.evidence_paths,
        }
        path = self.run_dir / "runtime-reference.json"
        self._write_json_atomic(path, ref)
        self._evidence_paths["runtime_reference"] = str(path)

    def update_runtime_reference_cleanup(self, lifecycle: LifecycleResult) -> None:
        """Update runtime reference with actual cleanup verification after shutdown."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        ref = {
            "runtime_run_id": lifecycle.run_id,
            "runtime_evidence_directory": str(
                Path(lifecycle.evidence_paths.get("configuration", "")).parent
            ),
            "runtime_lifecycle_status": lifecycle.overall_status,
            "runtime_cleanup_verification": {
                "process_exit_verified": lifecycle.process_exit_verified,
                "process_group_cleanup_verified": lifecycle.process_group_cleanup_verified,
                "port_release_verified": lifecycle.port_release_verified,
            },
            "runtime_evidence_paths": lifecycle.evidence_paths,
        }
        path = self.run_dir / "runtime-reference.json"
        self._write_json_atomic(path, ref)

    def persist_sample_request(
        self,
        sample: BenchmarkSample,
        request: dict[str, Any],
    ) -> None:
        """Persist sample request."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        phase_name = sample.phase.value
        seq = sample.sequence
        filename = f"{phase_name}-{seq:03d}.json"
        path = self.run_dir / "requests" / filename
        self._write_json_atomic(path, request)
        sample.request_path = str(path)

    def persist_sample_response(
        self,
        sample: BenchmarkSample,
        raw_events: list[Any],
    ) -> None:
        """Persist sample raw SSE response."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        phase_name = sample.phase.value
        seq = sample.sequence
        filename = f"{phase_name}-{seq:03d}.sse"
        path = self.run_dir / "responses" / filename

        # Write raw events as JSON lines
        with path.open("w", encoding="utf-8") as f:
            for event in raw_events:
                if hasattr(event, "to_dict"):
                    f.write(json.dumps(event.to_dict()) + "\n")
                elif hasattr(event, "__dict__"):
                    f.write(json.dumps(event.__dict__) + "\n")
                else:
                    f.write(json.dumps({"raw": str(event)}) + "\n")

        sample.response_path = str(path)

    def persist_samples(self, samples: list[BenchmarkSample]) -> None:
        """Persist all samples as JSON."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        data = [s.to_dict() for s in samples]
        path = self.run_dir / "samples.json"
        self._write_json_atomic(path, data)
        self._evidence_paths["samples"] = str(path)

    def persist_statistics(self, statistics: Any) -> None:
        """Persist statistical aggregates."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        data = statistics.to_dict() if hasattr(statistics, "to_dict") else asdict(statistics)
        path = self.run_dir / "statistics.json"
        self._write_json_atomic(path, data)
        self._evidence_paths["statistics"] = str(path)

    def persist_benchmark_result(self, result: BenchmarkResult) -> None:
        """Persist complete benchmark result."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        result.evidence_paths = self._evidence_paths.copy()
        data = result.to_dict()
        path = self.run_dir / "benchmark.json"
        self._write_json_atomic(path, data)
        self._evidence_paths["benchmark"] = str(path)

    def persist_report(self, result: BenchmarkResult) -> None:
        """Persist human-readable report."""
        if not self.run_dir:
            raise EvidencePersistenceError(ValueError("Run directory not created"), Path())

        # Use current evidence paths (includes benchmark and report keys)
        current_paths = self._evidence_paths.copy()
        current_paths["report"] = str(self.run_dir / "report.md")
        report = self._generate_report_with_paths(result, current_paths)
        path = self.run_dir / "report.md"
        path.write_text(report, encoding="utf-8")
        self._evidence_paths["report"] = str(path)

    def get_evidence_paths(self) -> dict[str, str]:
        """Get all evidence paths."""
        return self._evidence_paths.copy()

    @staticmethod
    def _write_json_atomic(path: Path, data: Any) -> None:
        """Write JSON atomically using temporary file."""
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        temp_path.replace(path)

    @staticmethod
    def _generate_report(result: BenchmarkResult) -> str:
        """Generate human-readable benchmark report."""
        paths = result.evidence_paths or {}
        return BenchmarkEvidenceManager._generate_report_with_paths(result, paths)

    @staticmethod
    def _generate_report_with_paths(result: BenchmarkResult, evidence_paths: dict[str, str]) -> str:
        """Generate human-readable benchmark report with explicit evidence paths."""
        lines = [
            "# Benchmark Report",
            "",
            f"**Run ID:** {result.run_id}",
            f"**Suite:** {result.suite.value}",
            f"**Mode:** {result.mode.value}",
            f"**Model:** {result.model}",
            f"**Runtime Version:** {result.runtime_version or 'unknown'}",
            f"**Status:** {result.status.value}",
            f"**Runtime Status:** {result.runtime_status or 'N/A'}",
            "",
            "## Timing",
            "",
        ]

        BenchmarkEvidenceManager._add_timing_section(lines, result)
        BenchmarkEvidenceManager._add_first_request_section(lines, result)
        BenchmarkEvidenceManager._add_samples_section(
            lines, "Warmup Samples", result.warmup_samples
        )
        BenchmarkEvidenceManager._add_samples_section(
            lines, "Measured Repetitions", result.measured_samples
        )

        if result.statistics:
            BenchmarkEvidenceManager._add_statistics_section(lines, result.statistics)

        if result.cleanup_verification:
            cv = result.cleanup_verification
            pe = cv.get("process_exit_verified")
            pg = cv.get("process_group_cleanup_verified")
            pr = cv.get("port_release_verified")
            lines.extend(
                [
                    "## Cleanup Verification",
                    "",
                    f"- **Process Exit Verified:** {'✓' if pe else '✗'}",
                    f"- **Process Group Cleanup Verified:** {'✓' if pg else '✗'}",
                    f"- **Port Release Verified:** {'✓' if pr else '✗'}",
                    "",
                ]
            )

        # Monitoring section (BENCH-003)
        if result.monitoring_summary:
            mon = result.monitoring_summary
            lines.extend(
                [
                    "## Hardware Monitoring",
                    "",
                    f"- **Status:** {mon.monitoring_status.value}",
                    f"- **Sampling Interval:** {mon.config.interval_ms if mon.config else 'N/A'} ms" if mon.config else "- **Sampling Interval:** N/A",
                    f"- **Total Samples:** {mon.total_samples}",
                    f"- **Valid Samples:** {mon.valid_samples}",
                    f"- **Missed Intervals:** {mon.missed_intervals}",
                    f"- **Provider Errors:** {mon.provider_errors}",
                ]
            )
            if mon.mean_collection_duration_ms is not None:
                lines.append(f"- **Mean Collection Time:** {mon.mean_collection_duration_ms:.2f} ms")
            if mon.peak_system_cpu_percent is not None:
                lines.append(f"- **Peak System CPU:** {mon.peak_system_cpu_percent:.1f}%")
            if mon.peak_runtime_rss_bytes is not None:
                lines.append(f"- **Peak Runtime RSS:** {mon.peak_runtime_rss_bytes / (1024**3):.2f} GiB")
            if mon.peak_gpu_utilization_percent is not None:
                lines.append(f"- **Peak GPU Utilization:** {mon.peak_gpu_utilization_percent:.1f}%")
            if mon.peak_gpu_memory_bytes is not None:
                lines.append(f"- **Peak GPU Memory:** {mon.peak_gpu_memory_bytes / (1024**3):.2f} GiB")
            if mon.peak_gpu_temperature_celsius is not None:
                lines.append(f"- **Peak GPU Temperature:** {mon.peak_gpu_temperature_celsius:.1f}°C")
            if mon.gpu_energy_joules is not None:
                lines.append(f"- **GPU Energy:** {mon.gpu_energy_joules:.0f} J ({mon.gpu_energy_watt_hours:.3f} Wh)")
            if mon.baseline_system_memory_bytes is not None and mon.post_cleanup_system_memory_bytes is not None:
                diff_mb = (mon.post_cleanup_system_memory_bytes - mon.baseline_system_memory_bytes) / (1024**2)
                lines.append(f"- **System Memory Delta (baseline→post):** {diff_mb:+.1f} MiB")
            lines.append("")

        if evidence_paths:
            lines.extend(["## Evidence", ""])
            for key, path in evidence_paths.items():
                lines.append(f"- **{key}:** `{path}`")

        if result.monitoring_evidence_paths:
            lines.extend(["## Monitoring Evidence", ""])
            for key, path in result.monitoring_evidence_paths.items():
                lines.append(f"- **{key}:** `{path}`")

        if result.error:
            lines.extend(["", "## Error", "", result.error, ""])

        return "\n".join(lines)

    @staticmethod
    def _add_timing_section(lines: list[str], result: "BenchmarkResult") -> None:
        """Add timing section to report."""
        if result.started_at:
            lines.append(f"- **Started:** {result.started_at}")
        if result.completed_at:
            lines.append(f"- **Completed:** {result.completed_at}")
        if result.duration_seconds is not None:
            lines.append(f"- **Total Duration:** {result.duration_seconds:.2f}s")
        if result.startup_seconds is not None:
            lines.append(f"- **Runtime Startup:** {result.startup_seconds:.2f}s")
        if result.shutdown_seconds is not None:
            lines.append(f"- **Runtime Shutdown:** {result.shutdown_seconds:.2f}s")

    @staticmethod
    def _add_first_request_section(lines: list[str], result: BenchmarkResult) -> None:
        """Add first request section to report."""
        lines.extend(["", "## First Request", ""])
        if result.first_request:
            fr = result.first_request
            lines.extend(
                [
                    f"- **Status:** {fr.status.value}",
                    f"- **Decode Throughput:** {fr.decode_tps:.2f} t/s"
                    if fr.decode_tps
                    else "- **Decode Throughput:** N/A",
                    f"- **Prefill Throughput:** {fr.prefill_tps:.2f} t/s"
                    if fr.prefill_tps
                    else "- **Prefill Throughput:** N/A",
                    f"- **TTFT:** {fr.ttft_ms:.2f} ms" if fr.ttft_ms else "- **TTFT:** N/A",
                    f"- **Generated Tokens:** {fr.generated_tokens}"
                    if fr.generated_tokens
                    else "- **Generated Tokens:** N/A",
                    f"- **Stop Reason:** {fr.stop_reason}" if fr.stop_reason else "",
                    f"- **Error:** {fr.error}" if fr.error else "",
                    "",
                ]
            )

    @staticmethod
    def _add_samples_section(lines: list[str], title: str, samples: list) -> None:
        """Add samples section to report."""
        lines.extend([f"## {title}", ""])
        if samples:
            for i, s in enumerate(samples):
                label = "Warmup" if "Warmup" in title else "Repetition"
                lines.append(
                    f"- **{label} {i + 1}:** {s.status.value}"
                    + (f", decode={s.decode_tps:.2f} t/s" if s.decode_tps else "")
                    + (f", TTFT={s.ttft_ms:.2f} ms" if s.ttft_ms else "")
                    + (f" ({s.error})" if s.error else "")
                )
        else:
            lines.append("- None")
        lines.append("")

    @staticmethod
    def _add_statistics_section(lines: list[str], stats: "BenchmarkStatistics") -> None:
        """Add statistics section to report."""
        lines.extend(
            [
                "## Statistics",
                "",
                "### Decode Throughput (t/s)",
                "",
            ]
        )
        BenchmarkEvidenceManager._add_throughput_lines(lines, stats, "decode")
        lines.extend(["", "### Prefill Throughput (t/s)", ""])
        BenchmarkEvidenceManager._add_throughput_lines(lines, stats, "prefill")
        lines.extend(["", "### Time to First Token (ms)", ""])
        BenchmarkEvidenceManager._add_latency_lines(lines, stats, "ttft", "ms")
        lines.extend(["", "### End-to-End Latency (s)", ""])
        BenchmarkEvidenceManager._add_latency_lines(lines, stats, "end_to_end", "s")
        lines.extend(
            [
                "",
                "### Sample Counts",
                "",
                f"- **Expected:** {stats.sample_count}",
                f"- **Successful:** {stats.successful_count}",
                f"- **Failed:** {stats.failed_count}",
                f"- **Incomplete:** {stats.incomplete_count}",
                "",
            ]
        )

    @staticmethod
    def _add_throughput_lines(lines: list[str], stats: "BenchmarkStatistics", prefix: str) -> None:
        """Add throughput stat lines."""
        fields = ["mean", "median", "min", "max", "stdev", "cv"]
        for f in fields:
            val = getattr(stats, f"{f}_{prefix}_tps")
            if f == "cv":
                lines.append(
                    f"- **{f.capitalize()}:** {val:.2f}%" if val else f"- **{f.capitalize()}:** N/A"
                )
            else:
                lines.append(
                    f"- **{f.capitalize()}:** {val:.2f}" if val else f"- **{f.capitalize()}:** N/A"
                )
        # Effective decode throughput
        if prefix == "decode":
            eff = getattr(stats, "effective_decode_tps", None)
            lines.append(f"- **Effective:** {eff:.2f}" if eff else "- **Effective:** N/A")

    @staticmethod
    def _add_latency_lines(
        lines: list[str], stats: "BenchmarkStatistics", prefix: str, unit: str
    ) -> None:
        """Add latency stat lines."""
        fields = ["mean", "median", "min", "max", "stdev", "cv"]
        for f in fields:
            val = getattr(stats, f"{f}_{prefix}_{unit}")
            if f == "cv":
                lines.append(
                    f"- **{f.capitalize()}:** {val:.2f}%" if val else f"- **{f.capitalize()}:** N/A"
                )
            else:
                fmt = ".3f" if unit == "s" else ".2f"
                lines.append(
                    f"- **{f.capitalize()}:** {val:{fmt}}"
                    if val
                    else f"- **{f.capitalize()}:** N/A"
                )
