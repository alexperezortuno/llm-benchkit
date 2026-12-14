"""Tests for runtime argument generation."""

import tempfile
from pathlib import Path

import pytest
import yaml

from llm_benchkit.config import BenchkitConfig, load_config
from llm_benchkit.runtime import LlamaCppRuntime


def create_test_config(**overrides) -> BenchkitConfig:
    """Create a test configuration with defaults."""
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
            "context": 16384,
            "batch": 512,
            "ubatch": 128,
            "threads": 8,
            "gpu_layers": 99,
            "parallel": 1,
            "cpu_moe": True,
            "flash_attn": "on",
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "moe_cache_mib": 1792,
            "moe_cache_cpu_share": 0.98,
            "extra_args": ["--jinja"],
        },
    }

    # Deep merge overrides
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            base[key] = {**base[key], **value}
        else:
            base[key] = value

    with tempfile.NamedTemporaryFile(encoding="utf-8", mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(base, f)
        config_path = Path(f.name)

    try:
        return load_config(config_path)
    finally:
        config_path.unlink()


def test_reference_config_args() -> None:
    """Test that reference config produces expected arguments."""
    cfg = create_test_config()
    runtime = LlamaCppRuntime(cfg)
    args = runtime.build_args()

    expected = [
        "/fake/llama-server",
        "-m",
        "/fake/model.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "18060",
        "-ngl",
        "99",
        "-cmoe",
        "-t",
        "8",
        "-c",
        "16384",
        "-b",
        "512",
        "-ub",
        "128",
        "-fa",
        "on",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-np",
        "1",
        "--moe-cache-mib",
        "1792",
        "--moe-cache-cpu-share",
        "0.98",
        "--jinja",
    ]

    assert args == expected


def test_cpu_only_config() -> None:
    """Test CPU-only configuration omits GPU flags."""
    cfg = create_test_config(
        parameters={
            "gpu_layers": 0,
            "cpu_moe": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0,
        }
    )
    runtime = LlamaCppRuntime(cfg)
    args = runtime.build_args()

    assert "-ngl" not in args
    assert "--gpu-layers" not in args
    assert "-cmoe" not in args
    assert "--cpu-moe" not in args
    assert "--moe-cache-mib" not in args
    assert "--moe-cache-cpu-share" not in args


def test_optional_flags_omitted() -> None:
    """Test that optional flags are omitted when not configured."""
    cfg = create_test_config(
        parameters={
            "parallel": 1,
            "flash_attn": "auto",
            "cpu_moe": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0,
            "extra_args": [],
        }
    )
    runtime = LlamaCppRuntime(cfg)
    args = runtime.build_args()

    # -np is always included when parallel >= 1 (per spec)
    assert "-np" in args
    assert args[args.index("-np") + 1] == "1"
    assert "--parallel" not in args
    assert "-fa" not in args
    assert "--flash-attn" not in args
    assert "-cmoe" not in args


def test_extra_args_passed_through() -> None:
    """Test that extra_args are passed through."""
    cfg = create_test_config(
        parameters={
            "extra_args": ["--custom-flag", "--another-flag=value"],
        }
    )
    runtime = LlamaCppRuntime(cfg)
    args = runtime.build_args()

    assert "--custom-flag" in args
    assert "--another-flag=value" in args


def test_extra_args_conflict_detection() -> None:
    """Test that extra_args conflicting with managed flags are rejected."""
    cfg = create_test_config(
        parameters={
            "extra_args": ["-ngl", "50"],
        }
    )
    runtime = LlamaCppRuntime(cfg)

    with pytest.raises(ValueError, match="conflicts with managed flag"):
        runtime.build_args()


def test_extra_args_host_override_rejected() -> None:
    """Test that extra_args cannot override host."""
    cfg = create_test_config(
        parameters={
            "extra_args": ["--host", "0.0.0.0"],
        }
    )
    runtime = LlamaCppRuntime(cfg)

    with pytest.raises(ValueError, match="conflicts with managed flag"):
        runtime.build_args()


def test_extra_args_port_override_rejected() -> None:
    """Test that extra_args cannot override port."""
    cfg = create_test_config(
        parameters={
            "extra_args": ["--port", "9999"],
        }
    )
    runtime = LlamaCppRuntime(cfg)

    with pytest.raises(ValueError, match="conflicts with managed flag"):
        runtime.build_args()


def test_argument_order_deterministic() -> None:
    """Test that argument order is deterministic."""
    cfg = create_test_config()
    runtime = LlamaCppRuntime(cfg)

    args1 = runtime.build_args()
    args2 = runtime.build_args()

    assert args1 == args2


def test_paths_with_spaces() -> None:
    """Test that paths containing spaces are preserved."""
    cfg = create_test_config(
        runtime={"binary": "/path with spaces/llama-server"},
        model={"path": "/model with spaces/model.gguf"},
    )
    runtime = LlamaCppRuntime(cfg)
    args = runtime.build_args()

    assert "/path with spaces/llama-server" in args
    assert "/model with spaces/model.gguf" in args


def test_gpu_layers_zero_explicit() -> None:
    """Test explicit GPU layers = 0."""
    cfg = create_test_config(parameters={"gpu_layers": 0})
    runtime = LlamaCppRuntime(cfg)
    args = runtime.build_args()

    # Should not include -ngl flag when 0
    assert "-ngl" not in args


def test_flash_attn_auto_omitted() -> None:
    """Test that flash_attn=auto omits the flag."""
    cfg = create_test_config(parameters={"flash_attn": "auto"})
    runtime = LlamaCppRuntime(cfg)
    args = runtime.build_args()

    assert "-fa" not in args
    assert "--flash-attn" not in args


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
