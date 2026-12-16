"""Sequential matrix execution runner."""

import asyncio
import time
from pathlib import Path
from typing import Any

from llm_benchkit.benchmark.models import (
    BenchmarkConfigWithDefaults,
    BenchmarkResult,
    BenchmarkStatus,
)
from llm_benchkit.benchmark.runner import BenchmarkRunner
from llm_benchkit.config import BenchkitConfig
from llm_benchkit.matrix.checkpoint import (
    ConfigurationAttempt,
    MatrixCheckpoint,
    MatrixCheckpointConflictError,
    MatrixCheckpointData,
    MatrixCheckpointError,
    MatrixLockError,
)
from llm_benchkit.matrix.evidence import MatrixEvidenceManager
from llm_benchkit.matrix.models import (
    Configuration,
    ExecutionState,
    MatrixPlan,
    MatrixRunnerError,
    MatrixState,
    utc_now,
)
from llm_benchkit.matrix.planner import MatrixPlanner


class MatrixRunner:
    """Execute matrix configurations sequentially using the BENCH-002 runner."""

    def __init__(
        self,
        config: BenchkitConfig,
        benchmark_config: BenchmarkConfigWithDefaults,
        plan: MatrixPlan,
        evidence_dir: Path | None = None,
        fingerprint: bool = False,
        planner: MatrixPlanner | None = None,
    ):
        self.config = config
        self.benchmark_config = benchmark_config
        self.plan = plan
        self.evidence_dir = Path(evidence_dir or config.output.directory)
        self.fingerprint = fingerprint
        self.planner = planner
        self.checkpoint = MatrixCheckpoint(self.evidence_dir, plan.matrix_run_id)
        self.evidence = MatrixEvidenceManager(self.evidence_dir, plan.matrix_run_id)
        self._lock_held = False
        self._state = MatrixState.CREATED
        self._completed_at: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    async def run(
        self,
        continue_on_failure: bool = True,
        cooldown_seconds: float = 5.0,
        limit: int | None = None,
    ) -> MatrixPlan:
        """Execute the plan sequentially.

        Args:
            continue_on_failure: Continue after a configuration fails.
            cooldown_seconds: Delay between configurations.
            limit: Maximum number of configurations to execute.

        Returns:
            The updated execution plan.
        """
        self._acquire_lock()
        try:
            if self.checkpoint.exists():
                raise MatrixRunnerError(
                    f"Matrix run '{self.plan.matrix_run_id}' already exists; "
                    "use `matrix resume --run-id ...` to continue it"
                )
            self.evidence.create_run_directory()
            self._persist_definitions()

            selected = self._select_pending(limit)
            for configuration in selected:
                outcome = await self._run_configuration(configuration, cooldown_seconds)
                if outcome is False and not continue_on_failure:
                    self._set_matrix_state(MatrixState.FAILED)
                    break
                if outcome is False:
                    self._set_matrix_state(MatrixState.PARTIAL)
                    continue
            else:
                self._set_matrix_state(self._derive_state())

            self._finalize()
            return self.plan
        except (asyncio.CancelledError, KeyboardInterrupt):
            self._set_matrix_state(MatrixState.INTERRUPTED)
            self._finalize()
            raise
        finally:
            self._release_lock()

    async def resume(
        self,
        retry_failed: bool = False,
        cooldown_seconds: float = 5.0,
        limit: int | None = None,
    ) -> MatrixPlan:
        """Resume a previously interrupted matrix run.

        Successful configurations are never rerun. Failed configurations are
        only retried when ``retry_failed`` is set.
        """
        self._acquire_lock()
        try:
            checkpoint = self.checkpoint.load()
            if self.planner is not None:
                self.checkpoint.verify_compatible(
                    checkpoint,
                    self.planner.definition_fingerprint,
                    self.planner.baseline_fingerprint,
                )
            else:
                self.checkpoint.verify_compatible(
                    checkpoint,
                    self.plan.definition_fingerprint,
                    self.plan.baseline_fingerprint,
                )

            self._restore_checkpoint_state(checkpoint)
            self._recover_stale_running(checkpoint)

            self.evidence.create_run_directory()
            self._persist_definitions()

            selected = self._select_pending(limit, retry_failed=retry_failed)
            for configuration in selected:
                outcome = await self._run_configuration(configuration, cooldown_seconds)
                if outcome is False:
                    self._set_matrix_state(MatrixState.PARTIAL)
                    continue
            self._set_matrix_state(self._derive_state())

            self._finalize()
            return self.plan
        except (asyncio.CancelledError, KeyboardInterrupt):
            self._set_matrix_state(MatrixState.INTERRUPTED)
            self._finalize()
            raise
        finally:
            self._release_lock()

    # ------------------------------------------------------------------
    # Execution internals
    # ------------------------------------------------------------------
    def _select_pending(self, limit: int | None, retry_failed: bool = False) -> list[Configuration]:
        """Return configurations eligible for execution."""
        selected: list[Configuration] = []
        for configuration in self.plan.configurations:
            if configuration.state == ExecutionState.SUCCESS:
                continue
            if configuration.state == ExecutionState.FAILED and not retry_failed:
                continue
            if configuration.state == ExecutionState.RUNNING:
                # Stale RUNNING state: recover conservatively, do not adopt.
                configuration.state = ExecutionState.INTERRUPTED
                if not retry_failed:
                    continue
            selected.append(configuration)
            if limit is not None and len(selected) >= limit:
                break
        return selected

    def _restore_checkpoint_state(self, checkpoint: MatrixCheckpointData) -> None:
        """Restore recorded results, timestamps and metrics into the plan.

        Without this a resume would treat already successful configurations as
        pending and rerun them, and would drop their persisted results.
        """
        if checkpoint.created_at:
            self.plan.created_at = checkpoint.created_at
        self._completed_at = checkpoint.completed_at or None

        for configuration in self.plan.configurations:
            recorded_state = checkpoint.configuration_states.get(configuration.id.hash)
            if recorded_state:
                configuration.state = ExecutionState(recorded_state)

            result_record = checkpoint.configuration_results.get(configuration.id.hash)
            if result_record:
                configuration.restore_result_record(result_record)
            else:
                self._restore_legacy_result(configuration, checkpoint)

            entries = checkpoint.attempts.get(configuration.id.hash, [])
            if entries:
                recorded_attempts = [int(e.get("attempt", 0)) for e in entries]
                configuration.attempt = max(configuration.attempt, *recorded_attempts)

            benchmark_run_id = checkpoint.benchmark_run_references.get(configuration.id.hash)
            if benchmark_run_id:
                configuration.benchmark_run_id = benchmark_run_id

            runtime_run_id = checkpoint.runtime_evidence_references.get(configuration.id.hash)
            if runtime_run_id:
                configuration.runtime_run_id = runtime_run_id

            error = checkpoint.errors.get(configuration.id.hash)
            if error and configuration.state == ExecutionState.FAILED:
                configuration.error = error

            cleanup_verified = checkpoint.cleanup_verification.get(configuration.id.hash)
            if cleanup_verified is not None:
                configuration.cleanup_verified = cleanup_verified

            evidence_paths = checkpoint.evidence_paths.get(configuration.id.hash)
            if evidence_paths:
                configuration.evidence_paths.update(evidence_paths)

    def _restore_legacy_result(
        self, configuration: Configuration, checkpoint: MatrixCheckpointData
    ) -> None:
        """Recover result fields from checkpoints without configuration_results.

        Metrics were never persisted by legacy checkpoints and stay unavailable.
        Timestamps and the error classification are recovered from the recorded
        attempt history as a best effort.
        """
        entries = checkpoint.attempts.get(configuration.id.hash, [])
        if not entries:
            return
        latest = max(entries, key=lambda e: int(e.get("attempt", 0)))
        if configuration.started_at is None:
            configuration.started_at = latest.get("started_at")
        if configuration.completed_at is None:
            configuration.completed_at = latest.get("completed_at")
        if configuration.error_classification is None:
            configuration.error_classification = latest.get("error_classification")

    async def _run_configuration(
        self, configuration: Configuration, cooldown_seconds: float
    ) -> bool:
        """Execute one configuration and persist its state.

        Returns:
            True when the configuration succeeded, False otherwise.
        """
        configuration.attempt += 1
        configuration.state = ExecutionState.RUNNING
        configuration.started_at = utc_now()
        configuration.error = None
        configuration.error_classification = None
        configuration.metrics_reason = None
        self._persist_checkpoint()

        start = time.monotonic()
        try:
            effective_config = self._effective_config(configuration)
            benchmark_runner = BenchmarkRunner(
                config=effective_config,
                benchmark_config=self.benchmark_config,
                evidence_dir=self.evidence_dir,
                fingerprint=self.fingerprint,
            )
            result: BenchmarkResult = await benchmark_runner.run()
            configuration.benchmark_run_id = result.run_id
            configuration.runtime_run_id = result.runtime_run_id
            configuration.evidence_paths = dict(result.evidence_paths)
            configuration.monitoring_evidence_paths = dict(result.monitoring_evidence_paths)
            configuration.duration_seconds = result.duration_seconds
            configuration.completed_at = utc_now()

            if result.status == BenchmarkStatus.SUCCESS:
                configuration.state = ExecutionState.SUCCESS
                self._apply_metrics(configuration, result)
                self._record_attempt(configuration, ExecutionState.SUCCESS)
                self._persist_checkpoint()
                if configuration.cleanup_verified is False:
                    # Cleanup could not be verified: stop the matrix because
                    # a stale runtime may still own the port.
                    configuration.error = configuration.error or "runtime cleanup unverified"
                    self._set_matrix_state(MatrixState.FAILED)
                    return False
                return True

            configuration.state = ExecutionState.FAILED
            configuration.error = result.error or f"benchmark status {result.status.value}"
            configuration.error_classification = result.status.value
            self._apply_metrics(configuration, result)
            self._record_attempt(configuration, ExecutionState.FAILED)
            self._persist_checkpoint()
            return False

        except asyncio.CancelledError:
            configuration.state = ExecutionState.INTERRUPTED
            configuration.completed_at = utc_now()
            configuration.duration_seconds = time.monotonic() - start
            configuration.error = "Matrix execution interrupted"
            self._record_attempt(configuration, ExecutionState.INTERRUPTED)
            self._persist_checkpoint()
            self._set_matrix_state(MatrixState.INTERRUPTED)
            raise
        except KeyboardInterrupt:
            configuration.state = ExecutionState.INTERRUPTED
            configuration.completed_at = utc_now()
            configuration.duration_seconds = time.monotonic() - start
            configuration.error = "Keyboard interrupt"
            self._record_attempt(configuration, ExecutionState.INTERRUPTED)
            self._persist_checkpoint()
            self._set_matrix_state(MatrixState.INTERRUPTED)
            raise
        except Exception as exc:
            configuration.state = ExecutionState.FAILED
            configuration.completed_at = utc_now()
            configuration.duration_seconds = time.monotonic() - start
            configuration.error = str(exc)
            configuration.error_classification = type(exc).__name__
            self._record_attempt(configuration, ExecutionState.FAILED)
            self._persist_checkpoint()
            return False
        finally:
            if cooldown_seconds > 0:
                await asyncio.sleep(cooldown_seconds)

    def _effective_config(self, configuration: Configuration) -> BenchkitConfig:
        """Apply the configuration overrides onto the baseline configuration."""
        if self.planner is not None:
            return self.planner.effective_configuration(configuration.override)
        data = self.config.model_dump()
        parameters = dict(data["parameters"])
        for name, value in configuration.override.active_items():
            parameters[name] = value
        data["parameters"] = parameters
        return BenchkitConfig(**data)

    def _apply_metrics(self, configuration: Configuration, result: BenchmarkResult) -> None:
        """Copy BENCH-002 metrics onto the configuration record.

        Metrics are only copied for successful benchmarks. Missing values stay
        None; they are never reported as zero.
        """
        cleanup = result.cleanup_verification or {}
        configuration.cleanup_verified = bool(
            cleanup.get("process_exit_verified") and cleanup.get("port_release_verified")
        )
        if cleanup and not configuration.cleanup_verified:
            configuration.error_classification = "CLEANUP_UNVERIFIED"

        if result.status != BenchmarkStatus.SUCCESS:
            return

        statistics = result.statistics
        if statistics is None:
            configuration.metrics_reason = (
                "benchmark completed successfully but produced no statistics"
            )
            return

        configuration.generation_throughput = statistics.mean_decode_tps
        configuration.prompt_throughput = statistics.mean_prefill_tps
        configuration.ttft_ms = statistics.mean_ttft_ms
        configuration.end_to_end_ms = (
            statistics.mean_end_to_end_s * 1000 if statistics.mean_end_to_end_s else None
        )
        configuration.generated_tokens = (
            int(statistics.mean_generated_tokens)
            if statistics.mean_generated_tokens is not None
            else None
        )

        missing = [
            name
            for name, value in (
                ("generation_throughput", configuration.generation_throughput),
                ("prompt_throughput", configuration.prompt_throughput),
                ("ttft_ms", configuration.ttft_ms),
                ("end_to_end_ms", configuration.end_to_end_ms),
                ("generated_tokens", configuration.generated_tokens),
            )
            if value is None
        ]
        if missing:
            configuration.metrics_reason = "unavailable metrics: " + ", ".join(missing)

    # ------------------------------------------------------------------
    # Checkpoint handling
    # ------------------------------------------------------------------
    def _persist_definitions(self) -> None:
        """Persist matrix definition, baseline configuration and plan."""
        definition = {
            "matrix_name": self.plan.matrix_name,
            "strategy": self.plan.strategy,
            "baseline_fingerprint": self.plan.baseline_fingerprint,
            "definition_fingerprint": self.plan.definition_fingerprint,
            "execution_order": self.plan.execution_order,
        }
        if self.planner is not None:
            definition["definition"] = self.planner.config.model_dump(mode="json")
        self.evidence.persist_matrix_definition(definition)
        self.evidence.persist_baseline_configuration(self.config.model_dump(mode="json"))
        self.evidence.persist_execution_plan(self.plan)
        self.evidence.persist_environment()

    def _persist_checkpoint(self) -> None:
        """Persist checkpoint state atomically."""
        checkpoint = self._build_checkpoint()
        self.checkpoint.save(checkpoint)

    def _build_checkpoint(self) -> MatrixCheckpointData:
        """Build checkpoint payload from the current plan state."""
        checkpoint = MatrixCheckpointData.from_plan(self.plan)
        checkpoint.matrix_state = self._matrix_state_value()

        # Preserve previously recorded result data.
        if self.checkpoint.exists():
            try:
                previous = self.checkpoint.load()
            except MatrixCheckpointError:
                previous = None
            if previous is not None:
                checkpoint.attempts = {key: list(value) for key, value in previous.attempts.items()}
                checkpoint.created_at = previous.created_at or checkpoint.created_at
                checkpoint.completed_at = previous.completed_at
                checkpoint.configuration_results = {
                    key: dict(value) for key, value in previous.configuration_results.items()
                }

        for configuration in self.plan.configurations:
            checkpoint.configuration_states[configuration.id.hash] = configuration.state.value
            checkpoint.configuration_results[configuration.id.hash] = configuration.result_record()
            if configuration.benchmark_run_id:
                checkpoint.benchmark_run_references[configuration.id.hash] = (
                    configuration.benchmark_run_id
                )
            if configuration.runtime_run_id:
                checkpoint.runtime_evidence_references[configuration.id.hash] = (
                    configuration.runtime_run_id
                )
            if configuration.monitoring_evidence_paths:
                checkpoint.monitoring_evidence_references[configuration.id.hash] = dict(
                    configuration.monitoring_evidence_paths
                )
            if configuration.cleanup_verified is not None:
                checkpoint.cleanup_verification[configuration.id.hash] = (
                    configuration.cleanup_verified
                )
            if configuration.evidence_paths:
                checkpoint.evidence_paths[configuration.id.hash] = dict(
                    configuration.evidence_paths
                )
            if configuration.error:
                checkpoint.errors[configuration.id.hash] = configuration.error
        if self._completed_at:
            checkpoint.completed_at = self._completed_at
        return checkpoint

    def _record_attempt(self, configuration: Configuration, state: ExecutionState) -> None:
        """Record the current attempt, replacing an entry with the same number."""
        self._write_attempt(configuration, state, replace=True)

    def _append_attempt(self, configuration: Configuration, state: ExecutionState) -> None:
        """Append a new attempt entry for a configuration."""
        self._write_attempt(configuration, state, replace=False)

    def _write_attempt(
        self,
        configuration: Configuration,
        state: ExecutionState,
        replace: bool,
    ) -> None:
        """Write one attempt entry into the checkpoint payload."""
        checkpoint = self._build_checkpoint()
        attempts = checkpoint.attempts.setdefault(configuration.id.hash, [])
        attempt = ConfigurationAttempt(
            attempt=configuration.attempt,
            state=state.value,
            started_at=configuration.started_at,
            completed_at=configuration.completed_at,
            benchmark_run_id=configuration.benchmark_run_id,
            runtime_run_id=configuration.runtime_run_id,
            error=configuration.error,
            error_classification=configuration.error_classification,
            evidence_paths=dict(configuration.evidence_paths),
        ).to_dict()

        if replace:
            for index, existing in enumerate(attempts):
                if existing.get("attempt") == attempt["attempt"]:
                    attempts[index] = attempt
                    break
            else:
                attempts.append(attempt)
        else:
            attempts.append(attempt)

        self.checkpoint.save(checkpoint)

    def _attempts_for(self, configuration_id: str) -> list[dict[str, Any]]:
        """Return the recorded attempts for one configuration."""
        checkpoint = self.checkpoint.load()
        return list(checkpoint.attempts.get(configuration_id, []))

    def _recover_stale_running(self, checkpoint: MatrixCheckpointData) -> None:
        """Mark stale RUNNING configurations as INTERRUPTED."""
        stale = self.checkpoint.stale_running_configurations(checkpoint)
        if not stale:
            return
        for configuration in self.plan.configurations:
            if configuration.id.hash in stale:
                configuration.state = ExecutionState.INTERRUPTED
                configuration.error = "Recovered stale RUNNING state after interruption"
                checkpoint.configuration_states[configuration.id.hash] = (
                    ExecutionState.INTERRUPTED.value
                )

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _matrix_state(self) -> MatrixState:
        """Current matrix state."""
        return self._state

    def _set_matrix_state(self, state: MatrixState) -> None:
        """Set the matrix state."""
        self._state = state

    def _matrix_state_value(self) -> str:
        """Current matrix state as string."""
        return self._state.value

    def _derive_state(self) -> MatrixState:
        """Derive the final matrix state from configuration states."""
        states = [c.state for c in self.plan.configurations]
        if any(s == ExecutionState.INTERRUPTED for s in states):
            return MatrixState.INTERRUPTED
        if any(s == ExecutionState.PENDING for s in states):
            return MatrixState.PARTIAL
        if all(s == ExecutionState.SUCCESS for s in states):
            return MatrixState.SUCCESS
        if any(s == ExecutionState.SUCCESS for s in states):
            return MatrixState.PARTIAL
        return MatrixState.FAILED

    def _finalize(self) -> None:
        """Persist final results and report.

        ``completed_at`` is only recorded once no configuration remains
        pending. A limited or interrupted run keeps ``completed_at`` empty so
        that a later resume can set the real completion time.
        """
        if any(c.state == ExecutionState.PENDING for c in self.plan.configurations):
            self.plan.completed_at = None
            self._completed_at = None
        else:
            self.plan.completed_at = utc_now()
            self._completed_at = self.plan.completed_at
        self.evidence.persist_matrix_results(self.plan)
        self.evidence.persist_report(self.plan, self._matrix_state())
        self._persist_checkpoint()

    # ------------------------------------------------------------------
    # Locking
    # ------------------------------------------------------------------
    def _acquire_lock(self) -> None:
        """Acquire the exclusive run lock."""
        try:
            self.checkpoint.acquire_lock()
        except MatrixLockError as exc:
            raise MatrixRunnerError(str(exc)) from exc
        self._lock_held = True

    def _release_lock(self) -> None:
        """Release the exclusive run lock."""
        if self._lock_held:
            self.checkpoint.release_lock()
            self._lock_held = False


__all__ = [
    "MatrixCheckpointConflictError",
    "MatrixCheckpointError",
    "MatrixRunner",
    "MatrixRunnerError",
]
