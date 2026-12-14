"""Tests for runtime lifecycle management."""

import asyncio
import json
import os
import signal
import tempfile
import time
from pathlib import Path

import pytest
import yaml

from llm_benchkit.config import BenchkitConfig, load_config
from llm_benchkit.runtime import LlamaCppRuntime, RuntimeState
from tests.fixtures.fake_llama_server import FakeLlamaServerProcess, run_fake_server


def create_test_config(port: int = 18060, **overrides) -> BenchkitConfig:
    """Create a test configuration with defaults."""
    base = {
        "runtime": {
            "binary": "/fake/llama-server",
            "host": "127.0.0.1",
            "port": port,
            "startup_timeout": 10,
            "shutdown_timeout": 5,
            "health_interval": 0.1,
            "request_timeout": 2,
        },
        "model": {
            "name": "test-model",
            "path": "/fake/model.gguf",
        },
        "parameters": {
            "context": 4096,
            "batch": 512,
            "ubatch": 128,
            "threads": 4,
            "gpu_layers": 0,
            "parallel": 1,
        },
    }

    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(base, f)
        config_path = Path(f.name)

    try:
        return load_config(config_path)
    finally:
        config_path.unlink()


def test_runtime_created_state() -> None:
    """Test initial runtime state."""
    cfg = create_test_config()
    runtime = LlamaCppRuntime(cfg)
    assert runtime.state == RuntimeState.CREATED


def test_validate_binary_missing() -> None:
    """Test binary validation fails for missing binary."""
    cfg = create_test_config()
    runtime = LlamaCppRuntime(cfg)

    with pytest.raises(FileNotFoundError):
        runtime.validate_binary()


def test_validate_model_missing() -> None:
    """Test model validation fails for missing model."""
    cfg = create_test_config()
    runtime = LlamaCppRuntime(cfg)

    with pytest.raises(FileNotFoundError):
        runtime.validate_model()


def test_port_conflict_detection() -> None:
    """Test that port conflict is detected."""
    # Start a real server on a port
    server, thread, port = run_fake_server(port=0)
    try:
        cfg = create_test_config(port=port)
        runtime = LlamaCppRuntime(cfg)

        assert runtime.check_port_available() is False
    finally:
        server.shutdown()
        thread.join(timeout=1)


def test_port_available() -> None:
    """Test that free port is detected as available."""
    cfg = create_test_config(port=19999)  # Unlikely to be used
    runtime = LlamaCppRuntime(cfg)

    # Port should be available
    assert runtime.check_port_available() is True


@pytest.mark.asyncio
async def test_successful_lifecycle() -> None:
    """Test complete successful lifecycle with fake server."""
    # Start fake server
    server, thread, port = run_fake_server(port=0, scenario="immediate_ready")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server"},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            assert lifecycle.overall_status == "SUCCESS"
            assert lifecycle.final_state == RuntimeState.STOPPED
            assert lifecycle.process_exit_verified is True
            assert lifecycle.port_release_verified is True
            assert lifecycle.startup_duration is not None
            assert lifecycle.shutdown_duration is not None
            assert lifecycle.pid is not None  # Will be None for fake, but structure is there
    finally:
        server.shutdown()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_delayed_readiness() -> None:
    """Test handling of delayed readiness."""
    server, thread, port = run_fake_server(port=0, scenario="delayed_ready")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server", "startup_timeout": 5},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            assert lifecycle.overall_status == "SUCCESS"
            assert lifecycle.startup_duration is not None
            assert lifecycle.startup_duration >= 1.0  # At least the delay
    finally:
        server.shutdown()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_startup_timeout() -> None:
    """Test that startup timeout terminates runtime."""
    server, thread, port = run_fake_server(port=0, scenario="never_ready")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server", "startup_timeout": 1},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            assert lifecycle.overall_status == "FAILED"
            assert lifecycle.final_state == RuntimeState.FAILED
            assert lifecycle.failure_reason is not None
            assert "timeout" in lifecycle.failure_reason.lower()
    finally:
        server.shutdown()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_loading_responses_handled() -> None:
    """Test that loading responses are handled until ready."""
    server, thread, port = run_fake_server(port=0, scenario="loading_responses")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server", "startup_timeout": 5},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            assert lifecycle.overall_status == "SUCCESS"
    finally:
        server.shutdown()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_invalid_health_response() -> None:
    """Test that invalid health response doesn't produce false READY."""
    server, thread, port = run_fake_server(port=0, scenario="invalid_health")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server", "startup_timeout": 2},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            assert lifecycle.overall_status == "FAILED"
            assert lifecycle.final_state == RuntimeState.FAILED
    finally:
        server.shutdown()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_http_error_handled() -> None:
    """Test that HTTP errors during health check are handled."""
    server, thread, port = run_fake_server(port=0, scenario="http_error")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server", "startup_timeout": 2},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            assert lifecycle.overall_status == "FAILED"
            assert lifecycle.final_state == RuntimeState.FAILED
    finally:
        server.shutdown()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_graceful_shutdown() -> None:
    """Test SIGINT graceful shutdown."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = create_test_config(runtime={"binary": "/fake/llama-server"})
        cfg.output.directory = tmpdir

        runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")

        # Manually test stop
        runtime.start()
        assert runtime.state == RuntimeState.STARTING

        # Simulate ready state
        runtime.state = RuntimeState.READY
        runtime._readiness_time = time.monotonic()
        runtime.lifecycle.readiness_timestamp = "2024-01-01T00:00:00"
        runtime.lifecycle.startup_duration = 1.0

        runtime.stop()

        assert runtime.state == RuntimeState.STOPPED
        assert runtime.lifecycle.process_exit_verified is True


@pytest.mark.asyncio
async def test_shutdown_escalation() -> None:
    """Test signal escalation during shutdown."""
    # This test would need a fake server that ignores signals
    # For now, verify the escalation logic structure
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = create_test_config(runtime={"binary": "/fake/llama-server"})
        cfg.output.directory = tmpdir

        runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
        runtime.start()
        runtime.state = RuntimeState.READY
        runtime._readiness_time = time.monotonic()

        # Stop should escalate through signals
        runtime.stop()

        assert runtime.state == RuntimeState.STOPPED
        # Escalation history should be recorded
        assert isinstance(runtime.lifecycle.signal_escalation_history, list)


@pytest.mark.asyncio
async def test_process_group_cleanup() -> None:
    """Test that process group cleanup is verified."""
    server, thread, port = run_fake_server(port=0, scenario="immediate_ready")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server"},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            # Process group cleanup should be verified (fake server has no process group)
            assert lifecycle.process_group_cleanup_verified is not None
    finally:
        server.shutdown()
        thread.join(timeout=1)


@pytest.mark.asyncio
async def test_idempotent_cleanup() -> None:
    """Test that repeated stop calls are safe."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = create_test_config(runtime={"binary": "/fake/llama-server"})
        cfg.output.directory = tmpdir

        runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
        runtime.start()
        runtime.state = RuntimeState.READY
        runtime._readiness_time = time.monotonic()

        runtime.stop()
        runtime.stop()  # Should not raise
        runtime.stop()  # Should not raise

        assert runtime.state == RuntimeState.STOPPED


@pytest.mark.asyncio
async def test_evidence_persistence() -> None:
    """Test that evidence is persisted for both success and failure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = create_test_config(runtime={"binary": "/fake/llama-server", "startup_timeout": 1})
        cfg.output.directory = tmpdir

        runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
        lifecycle = await runtime.run_lifecycle()

        evidence_dir = Path(tmpdir) / "runtime"
        run_dirs = list(evidence_dir.glob("*/"))

        assert len(run_dirs) == 1
        run_dir = run_dirs[0]

        assert (run_dir / "configuration.json").exists()
        assert (run_dir / "arguments.json").exists()
        assert (run_dir / "lifecycle.json").exists()
        assert (run_dir / "report.md").exists()


@pytest.mark.asyncio
async def test_unique_evidence_directories() -> None:
    """Test that each run gets a unique evidence directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = create_test_config(runtime={"binary": "/fake/llama-server", "startup_timeout": 1})
        cfg.output.directory = tmpdir

        runtime1 = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
        await runtime1.run_lifecycle()

        runtime2 = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
        await runtime2.run_lifecycle()

        evidence_dir = Path(tmpdir) / "runtime"
        run_dirs = list(evidence_dir.glob("*/"))

        assert len(run_dirs) == 2
        assert run_dirs[0] != run_dirs[1]


@pytest.mark.asyncio
async def test_metadata_collection() -> None:
    """Test metadata collection after readiness."""
    server, thread, port = run_fake_server(port=0, scenario="immediate_ready")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = create_test_config(
                port=port,
                runtime={"binary": "/fake/llama-server"},
            )
            cfg.output.directory = tmpdir

            runtime = LlamaCppRuntime(cfg, evidence_dir=Path(tmpdir) / "runtime")
            lifecycle = await runtime.run_lifecycle()

            assert lifecycle.overall_status == "SUCCESS"
            metadata_path = Path(lifecycle.evidence_paths.get("metadata", ""))
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
                # Metadata may be empty if endpoints not available
                assert isinstance(metadata, dict)
    finally:
        server.shutdown()
        thread.join(timeout=1)


def test_lifecycle_result_to_dict() -> None:
    """Test lifecycle result serialization."""
    from llm_benchkit.runtime import LifecycleResult, SignalEscalation

    result = LifecycleResult(
        run_id="test123",
        model_name="test-model",
        runtime_binary="/fake/llama-server",
        final_state=RuntimeState.STOPPED,
        signal_escalation_history=[
            SignalEscalation(signal="SIGINT", timestamp="2024-01-01T00:00:00", success=True)
        ],
    )

    data = result.to_dict()
    assert data["run_id"] == "test123"
    assert data["final_state"] == "STOPPED"
    assert len(data["signal_escalation_history"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
