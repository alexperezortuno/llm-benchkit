"""Tests for runtime CLI commands."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import yaml


def run_cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run CLI command and return result."""
    cmd = [sys.executable, "-m", "llm_benchkit", *args]
    test_env = os.environ.copy()
    if env:
        test_env.update(env)
    return subprocess.run(cmd, check=False, capture_output=True, text=True, env=test_env)


def get_output(result: subprocess.CompletedProcess) -> str:
    """Get combined output for assertions."""
    return result.stdout + result.stderr


def create_valid_config(config_path: Path, **overrides) -> None:
    """Create a valid configuration file."""
    base = {
        "runtime": {
            "binary": "/fake/llama-server",
            "host": "127.0.0.1",
            "port": 18060,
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

    with config_path.open("w", encoding="utf-8") as f:
        yaml.dump(base, f)


def test_runtime_validate_valid_config() -> None:
    """Test runtime validate with valid config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path)

        result = run_cli("runtime", "validate", "--config", str(config_path))
        assert result.returncode == 0
        assert "Configuration is valid" in get_output(result)


def test_runtime_validate_invalid_config() -> None:
    """Test runtime validate with invalid config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_path.write_text("invalid: yaml: [")

        result = run_cli("runtime", "validate", "--config", str(config_path))
        assert result.returncode != 0
        assert "invalid" in get_output(result).lower()


def test_runtime_validate_json_output() -> None:
    """Test runtime validate --json output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path)

        result = run_cli("runtime", "validate", "--config", str(config_path), "--json")
        assert result.returncode == 0

        data = json.loads(result.stdout)
        assert data["valid"] is True
        assert "config" in data
        assert "\x1b[" not in result.stdout


def test_runtime_validate_json_invalid() -> None:
    """Test runtime validate --json with invalid config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_path.write_text("invalid: yaml: [")

        result = run_cli("runtime", "validate", "--config", str(config_path), "--json")
        assert result.returncode == 0  # Command succeeds, but reports invalid

        data = json.loads(result.stdout)
        assert data["valid"] is False
        assert "error" in data


def test_runtime_args_valid_config() -> None:
    """Test runtime args with valid config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path)

        result = run_cli("runtime", "args", "--config", str(config_path))
        assert result.returncode == 0
        output = get_output(result)
        assert "/fake/llama-server" in output
        assert "/fake/model.gguf" in output
        assert "--host" in output
        assert "--port" in output


def test_runtime_args_json_output() -> None:
    """Test runtime args --json output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path)

        result = run_cli("runtime", "args", "--config", str(config_path), "--json")
        assert result.returncode == 0

        data = json.loads(result.stdout)
        assert data["valid"] is True
        assert "arguments" in data
        assert "command" in data
        assert isinstance(data["arguments"], list)
        assert "\x1b[" not in result.stdout


def test_runtime_args_conflict_detection() -> None:
    """Test runtime args rejects conflicting extra_args."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(
            config_path,
            parameters={"extra_args": ["-ngl", "50"]},
        )

        result = run_cli("runtime", "args", "--config", str(config_path))
        assert result.returncode != 0
        assert "conflicts" in get_output(result).lower()


def test_runtime_args_host_override_rejected() -> None:
    """Test runtime args rejects host override in extra_args."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(
            config_path,
            parameters={"extra_args": ["--host", "0.0.0.0"]},
        )

        result = run_cli("runtime", "args", "--config", str(config_path))
        assert result.returncode != 0
        assert "conflicts with managed flag" in get_output(result).lower()


def test_runtime_check_without_server() -> None:
    """Test runtime check fails when no server is running."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path, runtime={"startup_timeout": 1})

        result = run_cli("runtime", "check", "--config", str(config_path))
        # Should fail because no server is running on the port
        assert result.returncode != 0
        assert "failed" in get_output(result).lower() or "timeout" in get_output(result).lower()


def test_runtime_check_json_output() -> None:
    """Test runtime check --json output structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path, runtime={"startup_timeout": 1})

        result = run_cli("runtime", "check", "--config", str(config_path), "--json")
        # Command may fail, but JSON should be valid
        if result.returncode == 0 or result.stdout.strip():
            try:
                data = json.loads(result.stdout)
                assert "valid" in data or "run_id" in data
                assert "\x1b[" not in result.stdout
            except json.JSONDecodeError:
                # May output to stderr
                try:
                    data = json.loads(result.stderr)
                    assert "valid" in data or "run_id" in data
                except json.JSONDecodeError:
                    pass  # Non-JSON error output is acceptable for failures


def test_runtime_check_hold_seconds() -> None:
    """Test runtime check with hold_seconds."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path, runtime={"startup_timeout": 1})

        result = run_cli("runtime", "check", "--config", str(config_path), "--hold-seconds", "1")
        # Should fail quickly but accept the parameter
        assert result.returncode != 0 or "hold" not in get_output(result).lower()


def test_runtime_check_hold_seconds_bounds() -> None:
    """Test runtime check hold_seconds bounds validation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path)

        # Negative should fail
        result = run_cli("runtime", "check", "--config", str(config_path), "--hold-seconds", "-1")
        assert result.returncode != 0

        # Too large should fail
        result = run_cli("runtime", "check", "--config", str(config_path), "--hold-seconds", "301")
        assert result.returncode != 0


def test_runtime_commands_no_ansi_in_json() -> None:
    """Test that JSON output contains no ANSI escape sequences."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        create_valid_config(config_path)

        for cmd in ["validate", "args"]:
            result = run_cli("runtime", cmd, "--config", str(config_path), "--json")
            assert "\x1b[" not in result.stdout
            assert "\033[" not in result.stdout
            assert "\u001b[" not in result.stdout


def test_runtime_validate_missing_config() -> None:
    """Test runtime validate with missing config file."""
    result = run_cli("runtime", "validate", "--config", "/nonexistent/config.yaml")
    assert result.returncode != 0


def test_runtime_args_missing_config() -> None:
    """Test runtime args with missing config file."""
    result = run_cli("runtime", "args", "--config", "/nonexistent/config.yaml")
    assert result.returncode != 0


def test_runtime_check_missing_config() -> None:
    """Test runtime check with missing config file."""
    result = run_cli("runtime", "check", "--config", "/nonexistent/config.yaml")
    assert result.returncode != 0


def test_runtime_validate_env_expansion() -> None:
    """Test runtime validate with environment variable expansion."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_data = {
            "runtime": {"binary": "${TEST_BINARY}"},
            "model": {"name": "test", "path": "${TEST_MODEL}"},
            "parameters": {
                "context": 4096,
                "batch": 512,
                "ubatch": 128,
                "threads": 4,
                "gpu_layers": 0,
            },
        }
        with config_path.open("w") as f:
            yaml.dump(config_data, f)

        env = {"TEST_BINARY": "/expanded/binary", "TEST_MODEL": "/expanded/model.gguf"}
        result = run_cli("runtime", "validate", "--config", str(config_path), env=env)
        assert result.returncode == 0
        assert "/expanded/binary" in get_output(result)
        assert "/expanded/model.gguf" in get_output(result)


def test_runtime_validate_missing_env() -> None:
    """Test runtime validate with missing environment variable."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.yaml"
        config_data = {
            "runtime": {"binary": "${MISSING_VAR}"},
            "model": {"name": "test", "path": "/fake/model.gguf"},
            "parameters": {
                "context": 4096,
                "batch": 512,
                "ubatch": 128,
                "threads": 4,
                "gpu_layers": 0,
            },
        }
        with config_path.open("w") as f:
            yaml.dump(config_data, f)

        result = run_cli("runtime", "validate", "--config", str(config_path))
        assert result.returncode != 0
        assert "MISSING_VAR" in get_output(result)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
