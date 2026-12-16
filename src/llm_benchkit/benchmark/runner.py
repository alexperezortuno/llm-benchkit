"""Benchmark runner orchestrating runtime lifecycle and benchmark execution."""

import asyncio
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_benchkit.benchmark.client import LlamaCppClient
from llm_benchkit.benchmark.evidence import BenchmarkEvidenceManager, EvidencePersistenceError
from llm_benchkit.benchmark.models import (
    BenchmarkConfigWithDefaults,
    BenchmarkResult,
    BenchmarkSample,
    BenchmarkStatus,
    ReproducibilityInput,
    collect_reproducibility_metadata,
    fingerprint_model_shards,
    fingerprint_runtime_binary,
)
from llm_benchkit.benchmark.performance import ExecutionContext, PerformanceSuite
from llm_benchkit.config import BenchkitConfig

# Hardware monitoring (BENCH-003) is optional. When the monitoring
# implementation is unavailable, monitoring degrades to "not collected"
# instead of failing the benchmark.
try:
    from llm_benchkit.monitoring.evidence import (
        generate_monitoring_report,
        persist_monitoring_evidence,
    )
    from llm_benchkit.monitoring.models import TelemetryPhase
    from llm_benchkit.monitoring.monitor import HardwareMonitor

    MONITORING_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on BENCH-003 availability
    HardwareMonitor = None  # type: ignore[assignment,misc]
    TelemetryPhase = None  # type: ignore[assignment,misc]
    MONITORING_AVAILABLE = False

    def generate_monitoring_report(*args, **kwargs):  # type: ignore[misc]
        """Return an empty monitoring report when monitoring is unavailable."""
        return ""

    def persist_monitoring_evidence(*args, **kwargs):  # type: ignore[misc]
        """Return no monitoring evidence paths when monitoring is unavailable."""
        return {}


from llm_benchkit.runtime import LifecycleResult, LlamaCppRuntime


class BenchmarkRunner:
    """Orchestrates complete benchmark execution."""

    def __init__(
        self,
        config: BenchkitConfig,
        benchmark_config: BenchmarkConfigWithDefaults,
        evidence_dir: Path | None = None,
        fingerprint: bool = False,
    ):
        self.config = config
        self.benchmark_config = benchmark_config
        self.evidence_dir = evidence_dir or Path(config.output.directory)
        self.fingerprint = fingerprint

        self.runtime: LlamaCppRuntime | None = None
        self.client: LlamaCppClient | None = None
        self.evidence: BenchmarkEvidenceManager | None = None
        self.lifecycle: LifecycleResult | None = None
        self.result: BenchmarkResult | None = None
        self.monitor: HardwareMonitor | None = None

        self._start_time: float | None = None
        self._benchmark_start_time: float | None = None

    async def run(self) -> BenchmarkResult:
        """Execute complete benchmark lifecycle."""
        self._start_time = time.monotonic()
        self._benchmark_start_time = time.monotonic()

        # Initialize result
        self.result = BenchmarkResult(
            suite=self.benchmark_config.suite,
            mode=self.benchmark_config.mode,
            model=self.config.model.name,
        )

        # Initialize evidence manager
        self.evidence = BenchmarkEvidenceManager(self.evidence_dir, self.result.run_id)
        self.evidence.create_run_directory()

        # Initialize monitoring if enabled
        if MONITORING_AVAILABLE and self.config.monitoring and self.config.monitoring.enabled:
            monitor_evidence_dir = self.evidence.run_dir / "monitoring"
            self.monitor = HardwareMonitor(
                config=self.config.monitoring,
                evidence_dir=monitor_evidence_dir,
                run_id=self.result.run_id,
            )

        try:
            # Phase 1: Validate and prepare
            await self._prepare()

            # Phase 2: Start monitoring (before runtime)
            if self.monitor:
                await self.monitor.start()

            # Phase 3: Start runtime
            await self._start_runtime()

            # Attach runtime to monitor
            if self.monitor and self.runtime and self.runtime.lifecycle:
                # Convert ISO timestamp to Unix timestamp for process identity verification
                create_time = None
                if self.runtime.lifecycle.start_timestamp:
                    from datetime import datetime

                    create_time = datetime.fromisoformat(
                        self.runtime.lifecycle.start_timestamp
                    ).timestamp()
                await self.monitor.attach_runtime(self.runtime.lifecycle.pid or 0, create_time)

            # Phase 4: Validate context capacity
            await self._validate_context()

            # Phase 5: Execute benchmark
            await self._execute_benchmark()

            # Phase 6: Finalize
            await self._finalize_success()

        except asyncio.CancelledError:
            await self._handle_interruption("Controller interrupted (cancelled)")
            raise
        except KeyboardInterrupt:
            await self._handle_interruption("Keyboard interrupt")
            raise
        except Exception as e:
            await self._handle_failure(e)

        return self.result

    async def _prepare(self) -> None:
        """Validate configuration and collect metadata."""
        # Build effective runtime arguments (reuses BENCH-001 logic, does not start runtime)
        runtime_for_args = LlamaCppRuntime(self.config)
        effective_runtime_args = runtime_for_args.build_args()

        # Create and persist execution plan
        plan = create_benchmark_plan(self.config, self.benchmark_config)
        plan["fingerprinting_enabled"] = self.fingerprint
        plan["effective_runtime_args"] = effective_runtime_args
        self.evidence.persist_plan(plan)

        # Persist initial configuration
        self.evidence.persist_configuration(
            benchmark_config=self.benchmark_config,
            runtime_config=self.config.runtime.model_dump(mode="json"),
            model_config=self.config.model.model_dump(mode="json"),
            parameters_config=self.config.parameters.model_dump(mode="json"),
        )

        # Collect reproducibility metadata
        repro_meta = collect_reproducibility_metadata(
            ReproducibilityInput(
                config_path=Path(),  # Will be filled by caller
                benchmark_config=self.benchmark_config,
                runtime_config=self.config.runtime,
                model_config=self.config.model,
                runtime_binary=self.config.runtime.binary,
                model_path=self.config.model.path,
            )
        )
        repro_meta["run_id"] = self.result.run_id
        repro_meta["runtime_version"] = ""  # Filled after runtime start
        repro_meta["effective_runtime_args"] = effective_runtime_args

        # Fingerprinting if enabled
        fingerprints = {}
        if self.fingerprint:
            fingerprint_start = time.monotonic()
            runtime_sha256 = fingerprint_runtime_binary(self.config.runtime.binary)
            model_shards = fingerprint_model_shards(self.config.model.path)
            fingerprints["runtime_binary"] = runtime_sha256
            fingerprints["model_shards"] = model_shards
            fingerprints["fingerprinting_duration_seconds"] = time.monotonic() - fingerprint_start
            # Update reproducibility metadata with actual fingerprints
            if self.result.reproducibility:
                self.result.reproducibility["runtime_binary_sha256"] = runtime_sha256
                self.result.reproducibility["model_shards_sha256"] = model_shards
        else:
            fingerprints["runtime_binary"] = "not_collected"
            fingerprints["model_shards"] = "not_collected"

        self.evidence.persist_fingerprints(fingerprints)
        self.evidence.persist_environment(repro_meta)
        self.result.reproducibility = repro_meta

    async def _start_runtime(self) -> None:
        """Start and wait for runtime readiness."""
        self.runtime = LlamaCppRuntime(self.config, evidence_dir=self.evidence_dir / "runtime")
        self.runtime.start()
        await self.runtime.wait_until_ready()
        await self.runtime.collect_metadata()

        # Get lifecycle info
        self.lifecycle = self.runtime.lifecycle
        # Set overall status to SUCCESS since we're keeping runtime running
        self.lifecycle.overall_status = "SUCCESS"
        self.result.runtime_status = self.lifecycle.overall_status
        self.result.runtime_run_id = self.lifecycle.run_id
        self.result.runtime_version = self.lifecycle.runtime_version
        self.result.startup_seconds = self.lifecycle.startup_duration

        # Reference runtime evidence
        self.evidence.persist_runtime_reference(self.lifecycle)

        # Create client after runtime is ready
        self.client = LlamaCppClient(
            host=self.config.runtime.host,
            port=self.config.runtime.port,
            request_timeout=self.benchmark_config.request_timeout,
        )

        # Verify runtime is actually responsive
        healthy = await self.client.health_check()
        if not healthy:
            raise RuntimeError("Health check failed after lifecycle completion")  # ruff: ignore[raise-exception-with-message]

    async def _validate_context(self) -> None:
        """Validate prompt fits in context with generation budget."""
        if not self.client:
            raise RuntimeError("Client not initialized")  # ruff: ignore[raise-exception-with-message]

        # Tokenize prompt
        prompt_tokens = await self.client.tokenize(self.benchmark_config.prompt)
        if prompt_tokens is None:
            # Try to get context size from props as fallback
            context_size = await self.client.get_context_size()
            if context_size is None:
                raise RuntimeError("Cannot validate context: tokenization unavailable")  # ruff: ignore[raise-exception-with-message]

            # Estimate based on character count (rough approximation)
            estimated_tokens = len(self.benchmark_config.prompt) // 4
            prompt_tokens = estimated_tokens
        else:
            prompt_tokens = len(prompt_tokens)

        # Get actual context size from runtime
        context_size = await self.client.get_context_size()
        if context_size is None:
            context_size = self.config.parameters.context

        total_needed = prompt_tokens + self.benchmark_config.max_tokens
        if total_needed > context_size:
            raise RuntimeError(  # ruff: ignore[raise-exception-with-message]
                f"Prompt + generation ({total_needed} tokens) exceeds context size ({context_size})"
            )

        # Account for parallel slots
        effective_context = context_size // max(1, self.config.parameters.parallel)
        if total_needed > effective_context:
            raise RuntimeError(  # ruff: ignore[raise-exception-with-message]
                f"Prompt + generation ({total_needed} tokens) exceeds effective "
                f"context per slot ({effective_context})"
            )

        # Store for performance suite
        self.performance_context = ExecutionContext(
            client=self.client,
            config=self.benchmark_config,
            prompt_tokens=prompt_tokens,
        )

    async def _execute_benchmark(self) -> None:
        """Execute the benchmark suite."""
        self.performance_suite = PerformanceSuite(self.performance_context)

        # First request
        if self.monitor:
            await self.monitor.set_phase(TelemetryPhase.FIRST_REQUEST)
        self.result.first_request = await self.performance_suite.execute_first_request()
        self._persist_sample(self.result.first_request)

        # Warmup
        warmup_count = self.benchmark_config.warmup_runs
        if warmup_count > 0:
            if self.monitor:
                await self.monitor.set_phase(TelemetryPhase.WARMUP)
            self.result.warmup_samples = await self.performance_suite.execute_warmup(warmup_count)
            for sample in self.result.warmup_samples:
                self._persist_sample(sample)

        # Measured repetitions
        repetitions = self.benchmark_config.repetitions
        if self.monitor:
            await self.monitor.set_phase(TelemetryPhase.MEASURED)
        self.result.measured_samples = await self.performance_suite.execute_measured(repetitions)
        for i, sample in enumerate(self.result.measured_samples):
            if self.monitor:
                await self.monitor.set_phase(
                    TelemetryPhase.MEASURED, repetition=i + 1, benchmark_sample_id=sample.sample_id
                )
            self._persist_sample(sample)

        # Aggregate statistics
        self.result.statistics = self.performance_suite.aggregate_statistics(
            self.result.measured_samples
        )

        # Persist samples and statistics
        all_samples = []
        if self.result.first_request:
            all_samples.append(self.result.first_request)
        all_samples.extend(self.result.warmup_samples)
        all_samples.extend(self.result.measured_samples)
        self.evidence.persist_samples(all_samples)
        self.evidence.persist_statistics(self.result.statistics)

    def _persist_sample(self, sample: BenchmarkSample) -> None:
        """Persist a single sample's request and response."""
        # Build request dict
        request_dict = self.performance_suite._build_request().to_dict()
        self.evidence.persist_sample_request(sample, request_dict)

        # Persist raw response events
        if sample.raw_events:
            self.evidence.persist_sample_response(sample, sample.raw_events)

    async def _finalize_success(self) -> None:
        """Finalize successful benchmark."""
        # Shutdown phase for monitoring
        if self.monitor:
            await self.monitor.set_phase(TelemetryPhase.SHUTDOWN)

        # Shutdown runtime
        if self.runtime:
            self.runtime.stop()
            self.result.shutdown_seconds = self.runtime.lifecycle.shutdown_duration

            # Persist runtime evidence (lifecycle.json, metadata.json, report.md)
            try:
                await self.runtime.persist_evidence({})
            except Exception as e:
                # Runtime lifecycle succeeded but evidence persistence failed
                self.runtime.lifecycle.overall_status = "EVIDENCE_FAILED"
                self.runtime.lifecycle.failure_reason = str(e)

            # Verify cleanup
            lifecycle = self.runtime.lifecycle
            self.result.cleanup_verification = {
                "process_exit_verified": lifecycle.process_exit_verified,
                "process_group_cleanup_verified": lifecycle.process_group_cleanup_verified,
                "port_release_verified": lifecycle.port_release_verified,
            }

            # Update runtime reference with actual cleanup verification AND complete evidence paths
            self.evidence.update_runtime_reference_cleanup(self.runtime.lifecycle)

        # Post-cleanup phase for monitoring
        if self.monitor:
            await self.monitor.set_phase(TelemetryPhase.POST_CLEANUP)

        # Stop monitoring and get summary
        monitoring_summary = None
        monitoring_evidence_paths = {}
        if self.monitor:
            monitoring_summary = await self.monitor.stop()
            monitoring_evidence_paths = persist_monitoring_evidence(
                self.evidence.run_dir / "monitoring",
                monitoring_summary,
            )

        # Close client
        if self.client:
            await self.client.close()

        # Finalize result
        self.result.completed_at = datetime.now().isoformat()
        self.result.duration_seconds = time.monotonic() - self._benchmark_start_time
        self.result.status = BenchmarkStatus.SUCCESS

        # Store monitoring results
        self.result.monitoring_summary = monitoring_summary
        self.result.monitoring_evidence_paths = monitoring_evidence_paths

        # Update reproducibility metadata
        if self.result.reproducibility:
            self.result.reproducibility["completed_at"] = self.result.completed_at
            self.result.reproducibility["runtime_version"] = self.result.runtime_version

        # Persist final artifacts
        self.evidence.persist_benchmark_result(self.result)
        self.evidence.persist_report(self.result)
        self.result.evidence_paths = self.evidence.get_evidence_paths()

        # Persist monitoring report if monitoring was enabled
        if self.monitor and monitoring_summary:
            report_path = self.evidence.run_dir / "monitoring" / "report.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_content = generate_monitoring_report(
                monitoring_summary, monitoring_evidence_paths
            )
            report_path.write_text(report_content, encoding="utf-8")

    async def _handle_failure(self, error: Exception) -> None:
        """Handle benchmark failure."""
        self.result.status = BenchmarkStatus.MEASUREMENT_FAILED
        self.result.error = str(error)
        self.result.completed_at = datetime.now().isoformat()
        self.result.duration_seconds = time.monotonic() - self._benchmark_start_time

        # Stop monitoring on failure
        if self.monitor:
            await self.monitor.set_phase(TelemetryPhase.SHUTDOWN)
            monitoring_summary = await self.monitor.stop()
            if monitoring_summary:
                self.result.monitoring_summary = monitoring_summary
                self.result.monitoring_evidence_paths = persist_monitoring_evidence(
                    self.evidence.run_dir / "monitoring",
                    monitoring_summary,
                )

        await self._cleanup_runtime_and_client()
        await self._persist_final_evidence(fail_on_error=True)

    async def _handle_interruption(self, reason: str) -> None:
        """Handle controller interruption."""
        self.result.status = BenchmarkStatus.INTERRUPTED
        self.result.error = reason
        self.result.completed_at = datetime.now().isoformat()
        self.result.duration_seconds = time.monotonic() - self._benchmark_start_time

        # Stop monitoring on interruption
        if self.monitor:
            await self.monitor.set_phase(TelemetryPhase.SHUTDOWN)
            monitoring_summary = await self.monitor.stop()
            if monitoring_summary:
                self.result.monitoring_summary = monitoring_summary
                self.result.monitoring_evidence_paths = persist_monitoring_evidence(
                    self.evidence.run_dir / "monitoring",
                    monitoring_summary,
                )

        await self._cleanup_runtime_and_client()
        await self._persist_final_evidence(fail_on_error=False)

    async def _cleanup_runtime_and_client(self) -> None:
        """Stop runtime, persist runtime evidence, close client."""
        if self.runtime:
            try:
                await self._stop_runtime_and_persist_evidence()
            except Exception:
                pass

        if self.client:
            try:
                await self.client.close()
            except Exception:
                pass

    async def _stop_runtime_and_persist_evidence(self) -> None:
        """Stop runtime and persist its evidence."""
        self.runtime.stop()
        if self.runtime.lifecycle:
            try:
                await self.runtime.persist_evidence({})
            except Exception:
                pass
            lc = self.runtime.lifecycle
            self.result.cleanup_verification = {
                "process_exit_verified": lc.process_exit_verified,
                "process_group_cleanup_verified": lc.process_group_cleanup_verified,
                "port_release_verified": lc.port_release_verified,
            }
            self.evidence.update_runtime_reference_cleanup(self.runtime.lifecycle)

    async def _persist_final_evidence(self, fail_on_error: bool) -> None:
        """Persist benchmark result and report."""
        try:
            self.evidence.persist_benchmark_result(self.result)
            self.evidence.persist_report(self.result)
            self.result.evidence_paths = self.evidence.get_evidence_paths()
        except EvidencePersistenceError:
            if fail_on_error:
                self.result.status = BenchmarkStatus.EVIDENCE_FAILED
            self.result.evidence_paths = self.evidence.get_evidence_paths()


def create_benchmark_plan(
    config: BenchkitConfig,
    benchmark_config: BenchmarkConfigWithDefaults,
) -> dict[str, Any]:
    """Create a benchmark execution plan without starting runtime."""
    total_requests = 1 + benchmark_config.warmup_runs + benchmark_config.repetitions
    total_tokens = benchmark_config.max_tokens * (
        benchmark_config.repetitions + 1 + benchmark_config.warmup_runs
    )

    return {
        "suite": benchmark_config.suite.value,
        "mode": benchmark_config.mode.value,
        "first_request_count": 1,
        "warmup_count": benchmark_config.warmup_runs,
        "measured_repetition_count": benchmark_config.repetitions,
        "total_inference_requests": total_requests,
        "tokens_per_inference": benchmark_config.max_tokens,
        "total_requested_generation_tokens": total_tokens,
        "output_directory": str(Path(config.output.directory) / "benchmarks"),
        "fingerprinting_enabled": False,  # Set by caller
        "context_validation": "deferred_until_execution",
        "effective_benchmark_config": benchmark_config.model_dump(mode="json"),
    }
