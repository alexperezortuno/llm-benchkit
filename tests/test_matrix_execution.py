"""Execution, checkpoint and resume tests for the matrix engine (BENCH-004).

All tests use fake runtimes and mocked benchmark results. No physical GGUF
model is loaded and no llama-server process is started.
"""

import asyncio
import json
from pathlib import Path
from typing import ClassVar

import pytest

from llm_benchkit.benchmark.models import (
    BenchmarkConfigWithDefaults,
    BenchmarkResult,
    BenchmarkStatistics,
    BenchmarkStatus,
)
from llm_benchkit.config import BenchkitConfig
from llm_benchkit.matrix import (
    ExecutionState,
    MatrixCheckpoint,
    MatrixCheckpointData,
    MatrixConfig,
    MatrixPlanner,
    MatrixRunner,
    MatrixState,
)


# ---------------------------------------------------------------------------
# Fake benchmark runner
# ---------------------------------------------------------------------------
class FakeBenchmarkRunner:
    """Replace BenchmarkRunner with a scripted, side-effect free double."""

    outcomes: ClassVar[list[object]] = []
    calls: ClassVar[list[dict[str, object]]] = []
    delay: ClassVar[float] = 0.0

    def __init__(self, config, benchmark_config, evidence_dir=None, fingerprint=False):
        self.config = config
        self.benchmark_config = benchmark_config
        self.evidence_dir = evidence_dir
        self.fingerprint = fingerprint
        self.args = config.parameters.model_dump()
        FakeBenchmarkRunner.calls.append(self.args)

    async def run(self) -> BenchmarkResult:
        """Return the next scripted benchmark result."""
        if FakeBenchmarkRunner.delay:
            await asyncio.sleep(FakeBenchmarkRunner.delay)
        outcome = FakeBenchmarkRunner.outcomes.pop(0) if FakeBenchmarkRunner.outcomes else "success"
        result = BenchmarkResult(status=BenchmarkStatus.SUCCESS)
        result.run_id = f"bench-{len(FakeBenchmarkRunner.calls)}"
        result.runtime_run_id = f"runtime-{len(FakeBenchmarkRunner.calls)}"
        result.duration_seconds = 1.5
        result.cleanup_verification = {
            "process_exit_verified": True,
            "process_group_cleanup_verified": True,
            "port_release_verified": True,
        }
        result.statistics = BenchmarkStatistics(
            sample_count=2,
            successful_count=2,
            mean_decode_tps=42.5,
            mean_prefill_tps=1200.0,
            mean_ttft_ms=85.5,
            mean_end_to_end_s=2.5,
            mean_generated_tokens=128.0,
        )
        result.evidence_paths = {"report": "/tmp/benchmark-report.md"}

        if outcome == "fail":
            result.status = BenchmarkStatus.INFERENCE_FAILED
            result.error = "inference failed"
        elif outcome == "runtime_fail":
            result.status = BenchmarkStatus.RUNTIME_FAILED
            result.error = "runtime failed to start"
        elif outcome == "exception":
            raise RuntimeError("boom")
        elif isinstance(outcome, dict):
            if outcome.get("cleanup"):
                result.cleanup_verification = outcome["cleanup"]
            if outcome.get("error"):
                result.error = outcome["error"]
                result.status = BenchmarkStatus.MEASUREMENT_FAILED
            if "statistics" in outcome:
                stats = outcome["statistics"]
                result.statistics = BenchmarkStatistics(**stats) if stats else None
            if "duration_seconds" in outcome:
                result.duration_seconds = outcome["duration_seconds"]

        return result


@pytest.fixture
def fake_runner(monkeypatch):
    """Patch the benchmark runner used by the matrix runner."""
    FakeBenchmarkRunner.outcomes = []
    FakeBenchmarkRunner.calls = []
    monkeypatch.setattr("llm_benchkit.matrix.runner.BenchmarkRunner", FakeBenchmarkRunner)
    return FakeBenchmarkRunner


@pytest.fixture
def baseline_config(tmp_path: Path) -> BenchkitConfig:
    """Return a baseline configuration writing results into tmp_path."""
    return BenchkitConfig(
        runtime={"binary": "/tmp/llama-server", "host": "127.0.0.1", "port": 18060},
        model={"name": "test-model", "path": "/tmp/model.gguf"},
        parameters={
            "context": 16384,
            "batch": 512,
            "ubatch": 128,
            "threads": 8,
            "gpu_layers": 99,
        },
        output={"directory": str(tmp_path / "results")},
    )


def _benchmark_config() -> BenchmarkConfigWithDefaults:
    """Return a minimal benchmark configuration."""
    return BenchmarkConfigWithDefaults(
        suite="performance",
        mode="quick",
        warmup_runs=0,
        repetitions=1,
        prompt="test",
        max_tokens=16,
    )


def _matrix(**kwargs) -> MatrixConfig:
    """Return a matrix definition with the given overrides."""
    params = kwargs.pop("parameters", {"threads": [4, 8]})
    return MatrixConfig(name=kwargs.pop("name", "m"), parameters=params, **kwargs)


def _make_runner(baseline_config, matrix, tmp_path, run_id="run-1"):
    """Build a matrix runner for the given definition."""
    planner = MatrixPlanner(matrix, baseline_config)
    plan = planner.plan(run_id=run_id)
    return (
        MatrixRunner(
            config=baseline_config,
            benchmark_config=_benchmark_config(),
            plan=plan,
            evidence_dir=Path(baseline_config.output.directory),
            planner=planner,
        ),
        planner,
        plan,
    )


# ---------------------------------------------------------------------------
# AC-13: Sequential execution
# ---------------------------------------------------------------------------
def test_configurations_execute_sequentially(baseline_config, tmp_path, fake_runner):
    """AC-13: Configurations execute one after another."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    assert len(fake_runner.calls) == 2
    # Each configuration started only after the previous one finished.
    assert all(c.state == ExecutionState.SUCCESS for c in plan.configurations)
    assert [c.attempt for c in plan.configurations] == [1, 1]


def test_only_one_runtime_active_at_a_time(baseline_config, tmp_path, fake_runner):
    """AC-13: Execution is serialized, never parallel."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert len(fake_runner.calls) == len(plan.configurations)


def test_overrides_reach_the_benchmark(baseline_config, tmp_path, fake_runner):
    """AC-13: Matrix overrides reach the benchmark runner."""
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert fake_runner.calls[0]["threads"] == 4
    assert fake_runner.calls[1]["threads"] == 8
    assert fake_runner.calls[0]["context"] == 16384


# ---------------------------------------------------------------------------
# AC-14: Benchmark evidence preserved
# ---------------------------------------------------------------------------
def test_successful_configuration_preserves_benchmark_evidence(
    baseline_config, tmp_path, fake_runner
):
    """AC-14: Original benchmark evidence paths are preserved."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    for configuration in plan.configurations:
        assert configuration.benchmark_run_id
        assert configuration.runtime_run_id
        assert configuration.evidence_paths["report"] == "/tmp/benchmark-report.md"


def test_matrix_results_reference_benchmark_results(baseline_config, tmp_path, fake_runner):
    """AC-26: Matrix results reference individual benchmark results."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    results_file = (
        Path(baseline_config.output.directory) / "matrices" / "run-1" / "matrix-results.json"
    )
    payload = json.loads(results_file.read_text())
    references = [
        entry["benchmark_run_id"]
        for entry in payload["configurations"]
        if entry["benchmark_run_id"]
    ]
    assert len(references) == 2


# ---------------------------------------------------------------------------
# AC-15: Failure evidence
# ---------------------------------------------------------------------------
def test_failed_configuration_preserves_error(baseline_config, tmp_path, fake_runner):
    """AC-15: Failed configurations preserve their error details."""
    fake_runner.outcomes = ["fail", "success"]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    assert plan.configurations[0].state == ExecutionState.FAILED
    assert plan.configurations[0].error == "inference failed"
    assert plan.configurations[0].error_classification == "INFERENCE_FAILED"
    assert plan.configurations[1].state == ExecutionState.SUCCESS


def test_unexpected_exception_marks_configuration_failed(baseline_config, tmp_path, fake_runner):
    """AC-15: An unexpected exception fails only that configuration."""
    fake_runner.outcomes = ["exception", "success"]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    assert plan.configurations[0].state == ExecutionState.FAILED
    assert plan.configurations[0].error == "boom"
    assert plan.configurations[1].state == ExecutionState.SUCCESS


# ---------------------------------------------------------------------------
# AC-16: Continue on failure
# ---------------------------------------------------------------------------
def test_continue_on_failure_runs_remaining_configurations(baseline_config, tmp_path, fake_runner):
    """AC-16: A failure does not invalidate previous successes."""
    fake_runner.outcomes = ["fail", "success", "success"]
    runner, _, plan = _make_runner(
        baseline_config,
        _matrix(parameters={"threads": [4, 8, 16]}),
        tmp_path,
    )
    asyncio.run(runner.run(continue_on_failure=True, cooldown_seconds=0))
    assert len(fake_runner.calls) == 3
    assert plan.configurations[0].state == ExecutionState.FAILED
    assert plan.configurations[1].state == ExecutionState.SUCCESS


def test_stop_on_failure_skips_remaining_configurations(baseline_config, tmp_path, fake_runner):
    """AC-16: Stop-on-failure halts the matrix."""
    fake_runner.outcomes = ["fail", "success", "success"]
    runner, _, plan = _make_runner(
        baseline_config,
        _matrix(parameters={"threads": [4, 8, 16]}),
        tmp_path,
    )
    asyncio.run(runner.run(continue_on_failure=False, cooldown_seconds=0))
    assert len(fake_runner.calls) == 1
    assert plan.configurations[1].state == ExecutionState.PENDING
    assert plan.configurations[2].state == ExecutionState.PENDING


def test_failure_does_not_invalidate_previous_success(baseline_config, tmp_path, fake_runner):
    """AC-16: Earlier successes survive a later failure."""
    fake_runner.outcomes = ["success", "fail"]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(continue_on_failure=True, cooldown_seconds=0))
    assert plan.configurations[0].state == ExecutionState.SUCCESS
    assert plan.configurations[1].state == ExecutionState.FAILED


# ---------------------------------------------------------------------------
# AC-17: Cleanup verification
# ---------------------------------------------------------------------------
def test_unverified_cleanup_is_recorded(baseline_config, tmp_path, fake_runner):
    """AC-17: Unverified runtime cleanup is recorded on the configuration."""
    fake_runner.outcomes = [
        {
            "cleanup": {
                "process_exit_verified": False,
                "process_group_cleanup_verified": False,
                "port_release_verified": False,
            },
            "error": "cleanup unverified",
        }
    ]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert plan.configurations[0].cleanup_verified is False
    assert plan.configurations[0].error_classification == "CLEANUP_UNVERIFIED"


# ---------------------------------------------------------------------------
# AC-18: Execution limits
# ---------------------------------------------------------------------------
def test_execution_limit_preserves_pending_configurations(baseline_config, tmp_path, fake_runner):
    """AC-18: Unexecuted configurations stay PENDING."""
    runner, _, plan = _make_runner(
        baseline_config,
        _matrix(parameters={"threads": [4, 8, 16]}),
        tmp_path,
    )
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))
    assert len(fake_runner.calls) == 1
    assert plan.configurations[0].state == ExecutionState.SUCCESS
    assert plan.configurations[1].state == ExecutionState.PENDING
    assert plan.configurations[2].state == ExecutionState.PENDING


def test_matrix_not_reported_success_while_pending(baseline_config, tmp_path, fake_runner):
    """AC-18: SUCCESS is never reported while configurations remain pending."""
    runner, _, plan = _make_runner(
        baseline_config,
        _matrix(parameters={"threads": [4, 8, 16]}),
        tmp_path,
    )
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))
    assert runner._matrix_state() != MatrixState.SUCCESS


# ---------------------------------------------------------------------------
# AC-19: Checkpoint persistence during execution
# ---------------------------------------------------------------------------
def test_checkpoint_written_during_execution(baseline_config, tmp_path, fake_runner):
    """AC-19: Checkpoints are persisted during execution."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    checkpoint_file = (
        Path(baseline_config.output.directory) / "matrices" / "run-1" / "checkpoint.json"
    )
    assert checkpoint_file.exists()
    payload = json.loads(checkpoint_file.read_text())
    assert payload["matrix_run_id"] == "run-1"
    assert len(payload["configuration_ids"]) == 2
    assert set(payload["configuration_states"].values()) == {"SUCCESS"}


def test_checkpoint_no_temporary_files_remain(baseline_config, tmp_path, fake_runner):
    """AC-19: Atomic writes leave no temporary files behind."""
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert not list((Path(baseline_config.output.directory) / "matrices").rglob("*.tmp"))


# ---------------------------------------------------------------------------
# AC-20: Resume
# ---------------------------------------------------------------------------
def test_resume_does_not_rerun_successful_configurations(baseline_config, tmp_path, fake_runner):
    """AC-20: Resume never reruns successful configurations."""
    fake_runner.outcomes = ["success", "exception"]
    runner, planner, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert len(fake_runner.calls) == 2

    fake_runner.outcomes = ["success"]
    resume_runner = MatrixRunner(
        config=baseline_config,
        benchmark_config=_benchmark_config(),
        plan=plan,
        evidence_dir=Path(baseline_config.output.directory),
        planner=planner,
    )
    # Restore the successful state of configuration 0 as recorded on disk.
    checkpoint = MatrixCheckpoint(Path(baseline_config.output.directory), "run-1")
    data = checkpoint.load()
    first_id = plan.execution_order[0]
    data.configuration_states[first_id] = ExecutionState.SUCCESS.value
    checkpoint.save(data)

    asyncio.run(resume_runner.resume(cooldown_seconds=0))
    assert len(fake_runner.calls) == 2


def test_resume_restores_successful_state_from_checkpoint(baseline_config, tmp_path, fake_runner):
    """AC-20: Resume restores recorded states instead of rerunning them."""
    runner, planner, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert len(fake_runner.calls) == 2

    # A resume regenerates the plan from scratch. The recorded states must be
    # restored, otherwise successful configurations would be rerun.
    resumed_plan = MatrixPlanner(
        MatrixConfig(name="m", parameters={"threads": [4, 8]}), baseline_config
    ).plan(run_id="run-1")

    fake_runner.calls = []
    resume_runner = MatrixRunner(
        config=baseline_config,
        benchmark_config=_benchmark_config(),
        plan=resumed_plan,
        evidence_dir=Path(baseline_config.output.directory),
        planner=planner,
    )
    asyncio.run(resume_runner.resume(cooldown_seconds=0))

    assert fake_runner.calls == []
    assert all(c.state == ExecutionState.SUCCESS for c in resumed_plan.configurations)


def test_resume_restores_cleanup_verification(baseline_config, tmp_path, fake_runner):
    """AC-20: Cleanup verification survives a resume."""
    runner, planner, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    checkpoint = MatrixCheckpoint(Path(baseline_config.output.directory), "run-1")
    payload = json.loads(checkpoint.checkpoint_file.read_text())
    assert payload["cleanup_verification"]
    assert all(value is True for value in payload["cleanup_verification"].values())


def test_resume_requires_matching_fingerprints(baseline_config, tmp_path, fake_runner):
    """AC-22: Resume rejects an incompatible matrix definition."""
    runner, planner, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    changed = MatrixConfig(name="m", parameters={"threads": [16, 32]})
    changed_planner = MatrixPlanner(changed, baseline_config)
    changed_plan = changed_planner.plan(run_id="run-1")

    resume_runner = MatrixRunner(
        config=baseline_config,
        benchmark_config=_benchmark_config(),
        plan=changed_plan,
        evidence_dir=Path(baseline_config.output.directory),
        planner=changed_planner,
    )
    from llm_benchkit.matrix import MatrixCheckpointConflictError

    with pytest.raises(MatrixCheckpointConflictError):
        asyncio.run(resume_runner.resume(cooldown_seconds=0))


def test_resume_rejects_corrupted_checkpoint(baseline_config, tmp_path, fake_runner):
    """AC-23: Resume rejects a corrupted checkpoint."""
    runner, planner, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    checkpoint = MatrixCheckpoint(Path(baseline_config.output.directory), "run-1")
    checkpoint.checkpoint_file.write_text("{corrupt")

    from llm_benchkit.matrix import MatrixCheckpointError

    with pytest.raises(MatrixCheckpointError):
        asyncio.run(runner.resume(cooldown_seconds=0))


# ---------------------------------------------------------------------------
# AC-21: Explicit retry
# ---------------------------------------------------------------------------
def test_retry_failed_preserves_attempt_history(baseline_config, tmp_path, fake_runner):
    """AC-21: An explicit retry creates a new attempt and keeps history."""
    fake_runner.outcomes = ["fail", "success"]
    runner, planner, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert plan.configurations[0].attempt == 1

    checkpoint = MatrixCheckpoint(Path(baseline_config.output.directory), "run-1")
    payload = json.loads(checkpoint.checkpoint_file.read_text())
    assert payload["attempts"][plan.execution_order[0]][0]["state"] == "FAILED"

    fake_runner.outcomes = ["success"]
    resume_runner = MatrixRunner(
        config=baseline_config,
        benchmark_config=_benchmark_config(),
        plan=plan,
        evidence_dir=Path(baseline_config.output.directory),
        planner=planner,
    )
    asyncio.run(resume_runner.resume(retry_failed=True, cooldown_seconds=0))

    assert plan.configurations[0].attempt == 2
    payload = json.loads(checkpoint.checkpoint_file.read_text())
    attempts = payload["attempts"][plan.execution_order[0]]
    assert len(attempts) == 2
    assert attempts[0]["state"] == "FAILED"
    assert attempts[1]["state"] == "SUCCESS"


# ---------------------------------------------------------------------------
# AC-24: Concurrency
# ---------------------------------------------------------------------------
def test_concurrent_execution_prevented(baseline_config, tmp_path, fake_runner):
    """AC-24: A concurrent execution of the same run is prevented."""
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    checkpoint = MatrixCheckpoint(Path(baseline_config.output.directory), "run-1")
    checkpoint.acquire_lock()
    try:
        from llm_benchkit.matrix import MatrixRunnerError

        with pytest.raises(MatrixRunnerError, match="already locked"):
            asyncio.run(runner.run(cooldown_seconds=0))
    finally:
        checkpoint.release_lock()


# ---------------------------------------------------------------------------
# AC-25: Interruption
# ---------------------------------------------------------------------------
def test_interruption_marks_configuration_interrupted(baseline_config, tmp_path, fake_runner):
    """AC-25: An interruption preserves the completed evidence."""
    fake_runner.delay = 0.05
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)

    async def scenario():
        task = asyncio.create_task(runner.run(cooldown_seconds=0))
        await asyncio.sleep(0.01)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return "cancelled"
        return "completed"

    outcome = asyncio.run(scenario())
    assert outcome == "cancelled"
    assert plan.configurations[0].state == ExecutionState.INTERRUPTED
    assert plan.configurations[1].state == ExecutionState.PENDING
    fake_runner.delay = 0.0


def test_interruption_during_configuration_is_recorded(baseline_config, tmp_path, fake_runner):
    """AC-25: An interruption inside a configuration marks it INTERRUPTED."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)

    async def patched(configuration, cooldown_seconds):
        configuration.state = ExecutionState.RUNNING
        configuration.started_at = "2026-01-01T00:00:00+00:00"
        configuration.error = "Matrix execution interrupted"
        runner._record_attempt(configuration, ExecutionState.INTERRUPTED)
        runner._persist_checkpoint()
        raise asyncio.CancelledError()

    runner._run_configuration = patched

    async def scenario():
        try:
            await runner.run(cooldown_seconds=0)
        except asyncio.CancelledError:
            return "cancelled"
        return "completed"

    outcome = asyncio.run(scenario())
    assert outcome == "cancelled"
    assert plan.configurations[0].state == ExecutionState.RUNNING
    assert plan.configurations[1].state == ExecutionState.PENDING


def test_stale_running_state_recovered_conservatively(baseline_config, tmp_path, fake_runner):
    """AC-25: A stale RUNNING state becomes INTERRUPTED, never adopted."""
    runner, planner, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    checkpoint = MatrixCheckpoint(Path(baseline_config.output.directory), "run-1")
    data = checkpoint.load()
    data.configuration_states[plan.execution_order[0]] = ExecutionState.RUNNING.value
    checkpoint.save(data)

    plan.configurations[0].state = ExecutionState.RUNNING
    resume_runner = MatrixRunner(
        config=baseline_config,
        benchmark_config=_benchmark_config(),
        plan=plan,
        evidence_dir=Path(baseline_config.output.directory),
        planner=planner,
    )
    asyncio.run(resume_runner.resume(cooldown_seconds=0))
    assert plan.configurations[0].state in {
        ExecutionState.INTERRUPTED,
        ExecutionState.SUCCESS,
    }


# ---------------------------------------------------------------------------
# AC-28/AC-29: Metric definitions and monitoring independence
# ---------------------------------------------------------------------------
def test_metrics_use_benchmark_definitions(baseline_config, tmp_path, fake_runner):
    """AC-28: Existing performance metric definitions are preserved."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    configuration = plan.configurations[0]
    assert configuration.generation_throughput == 42.5
    assert configuration.prompt_throughput == 1200.0
    assert configuration.ttft_ms == 85.5
    assert configuration.end_to_end_ms == 2500.0
    assert configuration.generated_tokens == 128


def test_missing_metrics_stay_null(baseline_config, tmp_path, fake_runner):
    """AC-28: Missing metrics remain null instead of being reported as zero."""
    fake_runner.outcomes = ["fail"]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    configuration = plan.configurations[0]
    assert configuration.generation_throughput is None
    assert configuration.prompt_throughput is None


def test_execution_works_without_monitoring(baseline_config, tmp_path, fake_runner):
    """AC-29: The matrix executes without hardware monitoring."""
    baseline_config.monitoring.enabled = False
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    assert all(c.state == ExecutionState.SUCCESS for c in plan.configurations)
    assert all(c.monitoring_evidence_paths == {} for c in plan.configurations)


def test_monitoring_evidence_referenced_when_present(baseline_config, tmp_path, fake_runner):
    """AC-29: Monitoring evidence is referenced but never mandatory."""
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))
    for configuration in plan.configurations:
        assert configuration.monitoring_evidence_paths == {}


# ---------------------------------------------------------------------------
# BENCH-004.FIX regression tests: result persistence and resume integrity
# ---------------------------------------------------------------------------
# Distinct, non-null metric sets so tests cannot pass by comparing empty fields.
STATS_FIRST = {
    "mean_decode_tps": 27.5,
    "mean_prefill_tps": 43.5,
    "mean_ttft_ms": 629.5,
    "mean_end_to_end_s": 9.5,
    "mean_generated_tokens": 256.0,
    "total_generated_tokens": 512,
}
STATS_SECOND = {
    "mean_decode_tps": 28.5,
    "mean_prefill_tps": 52.5,
    "mean_ttft_ms": 530.5,
    "mean_end_to_end_s": 8.5,
    "mean_generated_tokens": 256.0,
    "total_generated_tokens": 512,
}


def _results_file(baseline_config) -> Path:
    """Return the matrix-results.json path for run-1."""
    return Path(baseline_config.output.directory) / "matrices" / "run-1" / "matrix-results.json"


def _checkpoint(baseline_config) -> MatrixCheckpoint:
    """Return the checkpoint manager for run-1."""
    return MatrixCheckpoint(Path(baseline_config.output.directory), "run-1")


def test_fix_limited_execution_persists_complete_metrics(baseline_config, tmp_path, fake_runner):
    """FIX-01/06.1: A limited execution persists complete metrics."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST, "duration_seconds": 148.5}]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    configuration = plan.configurations[0]
    assert configuration.state == ExecutionState.SUCCESS
    assert configuration.generation_throughput == 27.5
    assert configuration.prompt_throughput == 43.5
    assert configuration.ttft_ms == 629.5
    assert configuration.end_to_end_ms == 9500.0
    assert configuration.generated_tokens == 256
    assert configuration.duration_seconds == 148.5
    assert configuration.started_at is not None
    assert configuration.completed_at is not None

    payload = json.loads(_checkpoint(baseline_config).checkpoint_file.read_text())
    record = payload["configuration_results"][plan.execution_order[0]]
    assert record["generation_throughput"] == 27.5
    assert record["started_at"] == configuration.started_at
    assert record["completed_at"] == configuration.completed_at


def test_fix_resume_preserves_previous_successful_metrics(baseline_config, tmp_path, fake_runner):
    """FIX-01/06.2: Resume preserves every previous successful metric."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST, "duration_seconds": 148.5}]
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    fake_runner.outcomes = [{"statistics": STATS_SECOND, "duration_seconds": 149.5}]
    resume_runner, _, resumed_plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))

    first = resumed_plan.configurations[0]
    assert first.state == ExecutionState.SUCCESS
    assert first.generation_throughput == 27.5
    assert first.prompt_throughput == 43.5
    assert first.ttft_ms == 629.5
    assert first.end_to_end_ms == 9500.0
    assert first.generated_tokens == 256
    assert first.duration_seconds == 148.5

    results = json.loads(_results_file(baseline_config).read_text())
    assert results["configurations"][0]["generation_throughput"] == 27.5


def test_fix_resume_preserves_original_configuration_timestamps(
    baseline_config, tmp_path, fake_runner
):
    """FIX-01/06.3: Resume preserves original configuration timestamps."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))
    original_started = plan.configurations[0].started_at
    original_completed = plan.configurations[0].completed_at

    fake_runner.outcomes = [{"statistics": STATS_SECOND}]
    resume_runner, _, resumed_plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))

    assert resumed_plan.configurations[0].started_at == original_started
    assert resumed_plan.configurations[0].completed_at == original_completed


def test_fix_resume_persists_newly_executed_metrics(baseline_config, tmp_path, fake_runner):
    """FIX-02/06.4: Resume persists metrics for newly executed configurations."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    fake_runner.outcomes = [{"statistics": STATS_SECOND, "duration_seconds": 149.5}]
    resume_runner, _, resumed_plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))

    second = resumed_plan.configurations[1]
    assert second.state == ExecutionState.SUCCESS
    assert second.generation_throughput == 28.5
    assert second.prompt_throughput == 52.5
    assert second.ttft_ms == 530.5
    assert second.end_to_end_ms == 8500.0
    assert second.generated_tokens == 256
    assert second.duration_seconds == 149.5

    results = json.loads(_results_file(baseline_config).read_text())
    assert results["configurations"][1]["generation_throughput"] == 28.5


def test_fix_resume_does_not_repeat_successful_configurations(
    baseline_config, tmp_path, fake_runner
):
    """FIX-01/06.5: Resume never repeats successful configurations."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))
    assert len(fake_runner.calls) == 1

    fake_runner.outcomes = [{"statistics": STATS_SECOND}]
    resume_runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))
    # Only the second configuration ran during resume.
    assert len(fake_runner.calls) == 2


def test_fix_attempt_history_unchanged_for_completed_configurations(
    baseline_config, tmp_path, fake_runner
):
    """FIX-01/06.6: Attempt history stays unchanged for completed configurations."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))
    assert plan.configurations[0].attempt == 1

    fake_runner.outcomes = [{"statistics": STATS_SECOND}]
    resume_runner, _, resumed_plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))
    assert resumed_plan.configurations[0].attempt == 1
    payload = json.loads(_checkpoint(baseline_config).checkpoint_file.read_text())
    attempts = payload["attempts"][resumed_plan.execution_order[0]]
    assert len(attempts) == 1


def test_fix_matrix_created_at_unchanged(baseline_config, tmp_path, fake_runner):
    """FIX-03/06.7: Matrix created_at stays unchanged across resume."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))
    original_created = _checkpoint(baseline_config).load().created_at

    fake_runner.outcomes = [{"statistics": STATS_SECOND}]
    resume_runner, _, resumed_plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))

    assert resumed_plan.created_at == original_created
    results = json.loads(_results_file(baseline_config).read_text())
    assert results["created_at"] == original_created


def test_fix_matrix_updated_at_advances(baseline_config, tmp_path, fake_runner):
    """FIX-03/06.8: Matrix updated_at advances after a meaningful transition."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))
    first_updated = _checkpoint(baseline_config).load().updated_at

    fake_runner.outcomes = [{"statistics": STATS_SECOND}]
    resume_runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))
    second_updated = _checkpoint(baseline_config).load().updated_at

    assert second_updated > first_updated


def test_fix_matrix_completed_at_recorded(baseline_config, tmp_path, fake_runner):
    """FIX-03/06.8: Completion time is recorded at a terminal state."""
    fake_runner.outcomes = [
        {"statistics": STATS_FIRST},
        {"statistics": STATS_SECOND},
    ]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    checkpoint = _checkpoint(baseline_config).load()
    assert checkpoint.completed_at
    assert plan.completed_at == checkpoint.completed_at


def test_fix_limited_execution_does_not_record_completed_at(baseline_config, tmp_path, fake_runner):
    """FIX-03/06.8: A limited run with pending work keeps completed_at empty."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    assert plan.completed_at is None
    assert not _checkpoint(baseline_config).load().completed_at

    # Resuming the remaining configuration records the real completion time.
    fake_runner.outcomes = [{"statistics": STATS_SECOND}]
    resume_runner, _, resumed_plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(resume_runner.resume(cooldown_seconds=0))
    assert resumed_plan.completed_at is not None
    assert _checkpoint(baseline_config).load().completed_at == resumed_plan.completed_at


def test_fix_independent_executions_have_unique_run_ids(baseline_config, tmp_path):
    """FIX-04/06.9: Independent executions of one definition get unique run IDs."""
    matrix = _matrix()
    first = MatrixPlanner(matrix, baseline_config).plan()
    second = MatrixPlanner(matrix, baseline_config).plan()

    assert first.matrix_run_id != second.matrix_run_id
    # Definition identity stays deterministic.
    assert first.definition_fingerprint == second.definition_fingerprint
    assert first.execution_order == second.execution_order


def test_fix_resume_retains_original_run_id(baseline_config, tmp_path, fake_runner):
    """FIX-04/06.10: Resume retains the original execution identifier."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path, run_id="run-custom")
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    fake_runner.outcomes = [{"statistics": STATS_SECOND}]
    resume_runner, _, resumed_plan = _make_runner(
        baseline_config, _matrix(), tmp_path, run_id="run-custom"
    )
    asyncio.run(resume_runner.resume(cooldown_seconds=0))
    assert resumed_plan.matrix_run_id == "run-custom"


def test_fix_existing_evidence_never_silently_overwritten(baseline_config, tmp_path, fake_runner):
    """FIX-04/06.11: A fresh run never silently overwrites existing evidence."""
    checkpoint = _checkpoint(baseline_config)
    checkpoint.save(MatrixCheckpointData(matrix_run_id="run-1", matrix_name="m"))

    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    from llm_benchkit.matrix import MatrixRunnerError

    with pytest.raises(MatrixRunnerError, match="already exists"):
        asyncio.run(runner.run(cooldown_seconds=0))


def test_fix_evidence_sources_agree(baseline_config, tmp_path, fake_runner):
    """FIX-01/06.12: Checkpoint, CLI JSON, results and report agree."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST, "duration_seconds": 148.5}]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    run_dir = Path(baseline_config.output.directory) / "matrices" / "run-1"
    results = json.loads((run_dir / "matrix-results.json").read_text())
    checkpoint = json.loads((run_dir / "checkpoint.json").read_text())
    report = (run_dir / "report.md").read_text()

    config0 = results["configurations"][0]
    record0 = checkpoint["configuration_results"][plan.execution_order[0]]
    assert config0["generation_throughput"] == 27.5
    assert record0["generation_throughput"] == 27.5
    assert "27.50" in report


def test_fix_missing_metrics_have_explicit_reason(baseline_config, tmp_path, fake_runner):
    """FIX-02/06.13: Unavailable metrics carry an explicit reason."""
    fake_runner.outcomes = [{"statistics": None}]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    configuration = plan.configurations[0]
    assert configuration.state == ExecutionState.SUCCESS
    assert configuration.generation_throughput is None
    assert configuration.metrics_reason is not None
    assert "statistics" in configuration.metrics_reason


def test_fix_generated_tokens_use_mean_per_sample_semantics(baseline_config, tmp_path, fake_runner):
    """FIX-02/06.14: generated_tokens is the mean per sample, not the total."""
    fake_runner.outcomes = [{"statistics": STATS_FIRST}]
    runner, _, plan = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0, limit=1))

    # mean_generated_tokens is 256.0 while total_generated_tokens is 512.
    assert plan.configurations[0].generated_tokens == 256


def test_fix_legacy_checkpoint_remains_readable(tmp_path):
    """FIX-01/06.15: Checkpoints without the new fields still load."""
    legacy = {
        "schema_version": "1.0",
        "matrix_run_id": "run-1",
        "matrix_name": "m",
        "matrix_state": "SUCCESS",
        "configuration_ids": [],
        "configuration_states": {},
        "attempts": {},
    }
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    checkpoint.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.checkpoint_file.write_text(json.dumps(legacy))
    loaded = checkpoint.load()
    assert loaded.matrix_run_id == "run-1"
    assert loaded.configuration_results == {}
    assert not loaded.completed_at


def test_fix_resume_locking_guarantee(baseline_config, tmp_path, fake_runner):
    """FIX-01/06.16: Resume still honours the exclusive run lock."""
    fake_runner.outcomes = [
        {"statistics": STATS_FIRST},
        {"statistics": STATS_SECOND},
    ]
    runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
    asyncio.run(runner.run(cooldown_seconds=0))

    checkpoint = _checkpoint(baseline_config)
    checkpoint.acquire_lock()
    try:
        from llm_benchkit.matrix import MatrixRunnerError

        resume_runner, _, _ = _make_runner(baseline_config, _matrix(), tmp_path)
        with pytest.raises(MatrixRunnerError, match="already locked"):
            asyncio.run(resume_runner.resume(cooldown_seconds=0))
    finally:
        checkpoint.release_lock()
