"""Tests for CLI commands."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def run_cli(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run CLI command and return result."""
    cmd = [sys.executable, "-m", "llm_benchkit", *args]
    test_env = os.environ.copy()
    if env:
        test_env.update(env)
    return subprocess.run(cmd, check=False, capture_output=True, text=True, env=test_env)


def get_output(result: subprocess.CompletedProcess) -> str:
    """Get combined output for assertions (help/version go to stdout, doctor to stderr)."""
    return result.stdout + result.stderr


def test_help_command() -> None:
    """Help command exits with 0 and shows description."""
    result = run_cli("--help")
    assert result.returncode == 0
    assert "Local-first benchmarking toolkit" in result.stdout
    assert "doctor" in result.stdout
    assert "--version" in result.stdout


def test_version_command() -> None:
    """Version command outputs version and exits 0."""
    result = run_cli("--version")
    assert result.returncode == 0
    assert result.stdout.strip().startswith("llm-benchkit ")


def test_module_entry_point() -> None:
    """python -m llm_benchkit --help works."""
    result = run_cli("--help")
    assert result.returncode == 0
    assert "Local-first benchmarking toolkit" in result.stdout


def test_doctor_human_readable() -> None:
    """Doctor command produces human-readable output."""
    result = run_cli("doctor")
    assert result.returncode == 0
    output = get_output(result)
    assert "llm-benchkit" in output
    assert "Environment Doctor" in output
    assert "Python" in output
    assert "Operating System" in output
    assert "CPU" in output
    assert "Tools" in output
    assert "llama-server" in output
    assert "nvidia-smi" in output
    assert "powermetrics" in output


def test_doctor_json_output() -> None:
    """Doctor --json outputs valid JSON with expected structure."""
    result = run_cli("doctor", "--json")
    assert result.returncode == 0

    data = json.loads(get_output(result))
    assert data["application"]["name"] == "llm-benchkit"
    assert "version" in data["application"]
    assert "version" in data["python"]
    assert "implementation" in data["python"]
    assert "system" in data["os"]
    assert "release" in data["os"]
    assert "architecture" in data["cpu"]
    assert "logical_count" in data["cpu"]
    assert "llama_server" in data["tools"]
    assert "nvidia_smi" in data["tools"]
    assert "powermetrics" in data["tools"]

    for tool in data["tools"].values():
        assert "name" in tool
        assert "available" in tool
        assert "path" in tool
        assert "version" in tool
        assert "error" in tool

    # No ANSI escape sequences
    assert "\x1b[" not in result.stdout
    assert "\033[" not in result.stdout


def test_doctor_explicit_runtime_binary_valid(tmp_path: Path) -> None:
    """Doctor validates an explicit runtime binary path."""
    # Create a fake executable
    fake_binary = tmp_path / "llama-server"
    fake_binary.write_text("#!/bin/sh\necho 'llama-server version 1.2.3'")
    fake_binary.chmod(0o755)

    result = run_cli("doctor", "--runtime-binary", str(fake_binary), "--json")
    assert result.returncode == 0

    data = json.loads(result.stdout)
    llama_server = data["tools"]["llama_server"]
    assert llama_server["available"] is True
    assert llama_server["path"] == str(fake_binary.absolute())
    assert "1.2.3" in llama_server["version"]


def test_doctor_explicit_runtime_binary_nonexistent() -> None:
    """Doctor reports error for nonexistent runtime binary."""
    result = run_cli("doctor", "--runtime-binary", "/nonexistent/path/llama-server", "--json")
    assert result.returncode == 0  # Doctor itself succeeds, but reports tool as unavailable

    data = json.loads(result.stdout)
    llama_server = data["tools"]["llama_server"]
    assert llama_server["available"] is False
    assert llama_server["error"] == "File does not exist"


def test_doctor_explicit_runtime_binary_not_executable(tmp_path: Path) -> None:
    """Doctor reports error for non-executable runtime binary."""
    fake_binary = tmp_path / "llama-server"
    fake_binary.write_text("not executable")
    fake_binary.chmod(0o644)  # Not executable

    result = run_cli("doctor", "--runtime-binary", str(fake_binary), "--json")
    assert result.returncode == 0

    data = json.loads(result.stdout)
    llama_server = data["tools"]["llama_server"]
    assert llama_server["available"] is False
    assert llama_server["error"] == "File exists but is not executable"


def test_doctor_no_ansi_in_json() -> None:
    """JSON output contains no ANSI escape sequences."""
    result = run_cli("doctor", "--json")
    assert "\x1b[" not in result.stdout
    assert "\033[" not in result.stdout
    assert "\u001b[" not in result.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
