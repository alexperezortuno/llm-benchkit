"""Tests for benchmark configuration."""

import tempfile
from pathlib import Path

import pytest

from llm_benchkit.benchmark import (
    COMMON_DEFAULTS,
    MODE_DEFAULTS,
    BenchmarkConfig,
    BenchmarkMode,
    BenchmarkSuite,
    apply_mode_defaults,
)


def test_benchmark_config_defaults() -> None:
    """Test benchmark config with defaults."""
    config = BenchmarkConfig(
        prompt="Test prompt",
    )
    assert config.suite == BenchmarkSuite.PERFORMANCE
    assert config.mode == BenchmarkMode.STANDARD
    assert config.warmup_runs == 1
    assert config.repetitions == 3
    assert config.max_tokens == 1024
    assert config.temperature == 0.2
    assert config.top_p == 0.95
    assert config.top_k == 20
    assert config.repeat_penalty == 1.0
    assert config.seed == 42
    assert config.cache_prompt is False
    assert config.ignore_eos is True
    assert config.request_timeout == 600.0


def test_benchmark_config_custom_values() -> None:
    """Test benchmark config with custom values."""
    config = BenchmarkConfig(
        suite=BenchmarkSuite.PERFORMANCE,
        mode=BenchmarkMode.QUICK,
        warmup_runs=2,
        repetitions=5,
        prompt="Custom prompt",
        max_tokens=2048,
        temperature=0.5,
        top_p=0.9,
        top_k=40,
        repeat_penalty=1.1,
        seed=123,
        cache_prompt=True,
        ignore_eos=False,
        request_timeout=300.0,
    )
    assert config.mode == BenchmarkMode.QUICK
    assert config.warmup_runs == 2
    assert config.repetitions == 5
    assert config.max_tokens == 2048
    assert config.temperature == 0.5
    assert config.top_p == 0.9
    assert config.top_k == 40
    assert config.repeat_penalty == 1.1
    assert config.seed == 123
    assert config.cache_prompt is True
    assert config.ignore_eos is False
    assert config.request_timeout == 300.0


def test_benchmark_config_rejects_empty_prompt() -> None:
    """Test that empty prompt is rejected."""
    with pytest.raises(Exception, match="empty_prompt|String should have at least 1 character"):
        BenchmarkConfig(prompt="")


def test_benchmark_config_rejects_zero_repetitions() -> None:
    """Test that zero repetitions is rejected."""
    with pytest.raises(Exception):
        BenchmarkConfig(prompt="test", repetitions=0)


def test_benchmark_config_rejects_negative_warmup() -> None:
    """Test that negative warmup is rejected."""
    with pytest.raises(Exception):
        BenchmarkConfig(prompt="test", warmup_runs=-1)


def test_benchmark_config_rejects_invalid_temperature() -> None:
    """Test that invalid temperature is rejected."""
    with pytest.raises(Exception):
        BenchmarkConfig(prompt="test", temperature=-0.1)
    with pytest.raises(Exception):
        BenchmarkConfig(prompt="test", temperature=2.1)


def test_benchmark_config_rejects_invalid_top_p() -> None:
    """Test that invalid top_p is rejected."""
    with pytest.raises(Exception):
        BenchmarkConfig(prompt="test", top_p=0.0)
    with pytest.raises(Exception):
        BenchmarkConfig(prompt="test", top_p=1.1)


def test_benchmark_config_rejects_unknown_fields() -> None:
    """Test that unknown fields are rejected."""
    with pytest.raises(Exception):
        BenchmarkConfig(prompt="test", unknown_field="value")


def test_mode_defaults_quick() -> None:
    """Test quick mode defaults."""
    base = BenchmarkConfig(prompt="test", mode=BenchmarkMode.QUICK)
    effective = apply_mode_defaults(base)
    assert effective.warmup_runs == MODE_DEFAULTS[BenchmarkMode.QUICK]["warmup_runs"]
    assert effective.repetitions == MODE_DEFAULTS[BenchmarkMode.QUICK]["repetitions"]
    assert effective.max_tokens == MODE_DEFAULTS[BenchmarkMode.QUICK]["max_tokens"]


def test_mode_defaults_standard() -> None:
    """Test standard mode defaults."""
    base = BenchmarkConfig(prompt="test", mode=BenchmarkMode.STANDARD)
    effective = apply_mode_defaults(base)
    assert effective.warmup_runs == MODE_DEFAULTS[BenchmarkMode.STANDARD]["warmup_runs"]
    assert effective.repetitions == MODE_DEFAULTS[BenchmarkMode.STANDARD]["repetitions"]
    assert effective.max_tokens == MODE_DEFAULTS[BenchmarkMode.STANDARD]["max_tokens"]


def test_mode_defaults_full() -> None:
    """Test full mode defaults."""
    base = BenchmarkConfig(prompt="test", mode=BenchmarkMode.FULL)
    effective = apply_mode_defaults(base)
    assert effective.warmup_runs == MODE_DEFAULTS[BenchmarkMode.FULL]["warmup_runs"]
    assert effective.repetitions == MODE_DEFAULTS[BenchmarkMode.FULL]["repetitions"]
    assert effective.max_tokens == MODE_DEFAULTS[BenchmarkMode.FULL]["max_tokens"]


def test_common_defaults_applied() -> None:
    """Test that common defaults are applied."""
    base = BenchmarkConfig(prompt="test")
    effective = apply_mode_defaults(base)
    for key, value in COMMON_DEFAULTS.items():
        assert getattr(effective, key) == value, f"Mismatch for {key}"


def test_explicit_yaml_overrides_mode_defaults() -> None:
    """Test that explicit YAML values override mode defaults."""
    base = BenchmarkConfig(prompt="test", mode=BenchmarkMode.QUICK, repetitions=10)
    effective = apply_mode_defaults(base)
    # Explicit YAML value (10) should override mode default (2)
    assert effective.repetitions == 10


def test_cli_overrides_explicit_yaml() -> None:
    """Test that CLI overrides have highest precedence."""
    base = BenchmarkConfig(prompt="test", mode=BenchmarkMode.QUICK, repetitions=10)
    cli_overrides = {"repetitions": 7}
    effective = apply_mode_defaults(base, cli_overrides)
    # CLI override (7) should override YAML (10)
    assert effective.repetitions == 7


def test_cli_mode_selection_not_overridden_by_yaml() -> None:
    """Test that explicit CLI mode selection is not overridden by YAML values."""
    # YAML has mode=FULL, but CLI selects QUICK
    base = BenchmarkConfig(prompt="test", mode=BenchmarkMode.FULL, repetitions=5, max_tokens=2048)
    cli_overrides = {"mode": BenchmarkMode.QUICK}
    effective = apply_mode_defaults(base, cli_overrides)
    # CLI mode (QUICK) should be used, not YAML mode (FULL)
    assert effective.mode == BenchmarkMode.QUICK
    # But YAML explicit values for other fields should still apply
    assert effective.repetitions == 5  # From YAML
    assert effective.max_tokens == 2048  # From YAML


def test_zero_warmup_allowed() -> None:
    """Test that zero warmup runs is allowed."""
    config = BenchmarkConfig(prompt="test", warmup_runs=0)
    assert config.warmup_runs == 0


def test_benchmark_config_yaml_roundtrip() -> None:
    """Test loading benchmark config from YAML."""
    yaml_content = """
runtime:
  binary: "/fake/llama-server"
  host: "127.0.0.1"
  port: 18060
model:
  name: "test-model"
  path: "/fake/model.gguf"
parameters:
  context: 4096
  batch: 512
  ubatch: 128
  threads: 4
  gpu_layers: 0
benchmark:
  suite: performance
  mode: quick
  warmup_runs: 1
  repetitions: 2
  prompt: "Test prompt"
  max_tokens: 256
  temperature: 0.2
  top_p: 0.95
"""
    with tempfile.NamedTemporaryFile(encoding="utf-8", mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        config_path = Path(f.name)

    try:
        from llm_benchkit.config import load_config

        cfg = load_config(config_path)
        assert cfg.benchmark is not None
        assert cfg.benchmark["suite"] == "performance"
        assert cfg.benchmark["mode"] == "quick"
        assert cfg.benchmark["repetitions"] == 2
    finally:
        config_path.unlink()


def test_backward_compatible_without_benchmark_section() -> None:
    """Test that config without benchmark section still works."""
    yaml_content = """
runtime:
  binary: "/fake/llama-server"
  host: "127.0.0.1"
  port: 18060
model:
  name: "test-model"
  path: "/fake/model.gguf"
parameters:
  context: 4096
  batch: 512
  ubatch: 128
  threads: 4
  gpu_layers: 0
"""
    with tempfile.NamedTemporaryFile(encoding="utf-8", mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        config_path = Path(f.name)

    try:
        from llm_benchkit.config import load_config

        cfg = load_config(config_path)
        assert cfg.benchmark is None
    finally:
        config_path.unlink()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
