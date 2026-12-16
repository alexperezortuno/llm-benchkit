"""Tests for the configuration matrix engine (BENCH-004)."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_benchkit.cli import app
from llm_benchkit.config import load_config, load_matrix_config
from llm_benchkit.matrix import (
    ExecutionState,
    MatrixCheckpoint,
    MatrixCheckpointConflictError,
    MatrixCheckpointData,
    MatrixCheckpointError,
    MatrixConfig,
    MatrixGeneratorError,
    MatrixLockError,
    MatrixPlanner,
    MatrixStrategy,
)
from llm_benchkit.matrix.generator import CartesianGenerator, ExplicitGenerator

runner = CliRunner()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
BASELINE_YAML = """
runtime:
  binary: "/tmp/llama-server"
  host: "127.0.0.1"
  port: 18060

model:
  name: "test-model"
  path: "/tmp/model.gguf"

parameters:
  context: 16384
  batch: 512
  ubatch: 128
  threads: 8
  gpu_layers: 99
  parallel: 1
  cpu_moe: true
  flash_attn: "on"
  cache_type_k: "f16"
  cache_type_v: "f16"
  moe_cache_mib: 1792
  moe_cache_cpu_share: 0.98

output:
  directory: "{output_dir}"
"""


@pytest.fixture
def baseline_config(tmp_path: Path):
    """Return a baseline configuration writing results into tmp_path."""
    path = tmp_path / "baseline.yaml"
    path.write_text(BASELINE_YAML.format(output_dir=tmp_path / "results"))
    return load_config(path)


@pytest.fixture
def matrix_config_file(tmp_path: Path, baseline_config) -> Path:
    """Write a baseline YAML containing a matrix section and return its path."""
    path = tmp_path / "matrix.yaml"
    baseline = BASELINE_YAML.format(output_dir=tmp_path / "results")
    matrix = """
matrix:
  name: test-matrix
  strategy: cartesian
  parameters:
    threads: [4, 8]
  execution:
    max_combinations: 16
    continue_on_failure: true
    cooldown_seconds: 0
    resume: true
"""
    path.write_text(baseline + matrix)
    return path


# ---------------------------------------------------------------------------
# AC-02: Backward compatibility
# ---------------------------------------------------------------------------
def test_existing_yaml_without_matrix_still_loads(tmp_path: Path):
    """AC-02: Configurations without a matrix section remain compatible."""
    path = tmp_path / "plain.yaml"
    path.write_text(BASELINE_YAML.format(output_dir=tmp_path / "results"))
    config = load_config(path)
    assert config.matrix is None
    assert config.parameters.threads == 8


def test_matrix_section_is_optional_in_root_config(matrix_config_file: Path):
    """AC-02: A matrix section is accepted by the root configuration model."""
    config = load_config(matrix_config_file)
    assert config.matrix is not None
    assert config.matrix["name"] == "test-matrix"


def test_load_matrix_config_extracts_both_parts(matrix_config_file: Path):
    """AC-02: load_matrix_config returns baseline and matrix separately."""
    baseline, matrix = load_matrix_config(matrix_config_file)
    assert baseline.model.name == "test-model"
    assert matrix.name == "test-matrix"
    assert matrix.strategy == MatrixStrategy.CARTESIAN


# ---------------------------------------------------------------------------
# AC-03: Schema validation
# ---------------------------------------------------------------------------
def test_rejects_unknown_strategy():
    """AC-03: Unsupported strategies are rejected."""
    with pytest.raises(ValueError, match="Unsupported matrix strategy"):
        MatrixConfig(
            name="bad",
            strategy="bayesian",
            parameters={"threads": [4, 8]},
        )


def test_rejects_empty_parameter_list():
    """AC-03: Empty parameter lists are rejected."""
    with pytest.raises(ValueError, match="cannot be empty"):
        MatrixConfig(name="bad", parameters={"threads": []})


def test_rejects_unknown_parameter_name():
    """AC-03: Unknown parameter names are rejected."""
    with pytest.raises(ValueError):
        MatrixConfig(name="bad", parameters={"not_a_parameter": [1, 2]})


def test_rejects_unknown_key_in_filter_rule():
    """AC-03: Filter rules with unknown parameters are rejected."""
    with pytest.raises(ValueError, match="Unknown matrix parameter"):
        MatrixConfig(
            name="bad",
            parameters={"threads": [4, 8]},
            exclude=[{"nonsense": 1}],
        )


def test_rejects_negative_max_combinations():
    """AC-03: Invalid execution limits are rejected."""
    with pytest.raises(ValueError):
        MatrixConfig(
            name="bad",
            parameters={"threads": [4]},
            execution={"max_combinations": 0},
        )


def test_rejects_negative_cooldown():
    """AC-03: Negative cooldown values are rejected."""
    with pytest.raises(ValueError):
        MatrixConfig(
            name="bad",
            parameters={"threads": [4]},
            execution={"cooldown_seconds": -1},
        )


def test_rejects_non_finite_cooldown():
    """AC-03: Non-finite cooldown values are rejected."""
    with pytest.raises(ValueError, match="finite"):
        MatrixConfig(
            name="bad",
            parameters={"threads": [4]},
            execution={"cooldown_seconds": float("inf")},
        )


def test_rejects_cartesian_without_parameters():
    """AC-03: A Cartesian matrix needs at least one dimension."""
    with pytest.raises(ValueError, match="at least one parameter dimension"):
        MatrixConfig(name="bad", strategy="cartesian", parameters={})


def test_rejects_explicit_without_include():
    """AC-03: An explicit matrix needs at least one include entry."""
    with pytest.raises(ValueError, match="include"):
        MatrixConfig(name="bad", strategy="explicit", parameters={})


def test_rejects_mixed_strategies():
    """AC-03: Mixing parameters and include entries is ambiguous."""
    with pytest.raises(ValueError, match="only supported with"):
        MatrixConfig(
            name="bad",
            strategy="explicit",
            parameters={"threads": [4]},
            include=[{"threads": 4}],
        )


def test_rejects_split_grouped_parameters():
    """AC-03: cache_type_k and cache_type_v must not be separate dimensions."""
    with pytest.raises(ValueError, match="must be varied together"):
        MatrixConfig(
            name="bad",
            strategy="cartesian",
            parameters={"cache_type_k": ["f16"], "cache_type_v": ["q8_0"]},
        )


def test_rejects_invalid_parameter_value():
    """AC-03: Invalid parameter values are rejected by the schema."""
    with pytest.raises(ValueError):
        MatrixConfig(name="bad", parameters={"context": [0]})


def test_rejects_extra_keys_in_matrix_section():
    """AC-03: Unknown matrix keys are rejected."""
    with pytest.raises(ValueError):
        MatrixConfig(name="bad", parameters={"threads": [4]}, unexpected=1)


# ---------------------------------------------------------------------------
# AC-04: Cartesian expansion
# ---------------------------------------------------------------------------
def test_cartesian_product_size(baseline_config):
    """AC-04: The Cartesian product yields the expected combination count."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [4, 8], "context": [8192, 16384]},
        execution={"max_combinations": 32},
    )
    overrides = CartesianGenerator.generate(matrix)
    assert len(overrides) == 4
    combos = {(o.threads, o.context) for o in overrides}
    assert combos == {(4, 8192), (4, 16384), (8, 8192), (8, 16384)}


def test_cartesian_preserves_parameter_types(baseline_config):
    """AC-04: Parameter types survive expansion."""
    matrix = MatrixConfig(
        name="m",
        parameters={"moe_cache_cpu_share": [0.95, 0.98], "cpu_moe": [True, False]},
        execution={"max_combinations": 16},
    )
    overrides = CartesianGenerator.generate(matrix)
    assert all(isinstance(o.moe_cache_cpu_share, float) for o in overrides)
    assert all(isinstance(o.cpu_moe, bool) for o in overrides)


def test_cartesian_execution_order_is_deterministic(baseline_config):
    """AC-04: Execution order is stable across runs."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [8, 4], "context": [16384, 8192]},
        execution={"max_combinations": 16},
    )
    first = CartesianGenerator.generate(matrix)
    second = CartesianGenerator.generate(matrix)
    assert [(o.threads, o.context) for o in first] == [(o.threads, o.context) for o in second]


def test_cartesian_sorted_values_are_deterministic(baseline_config):
    """AC-04: Dimension values are sorted deterministically."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [16, 4, 8]},
        execution={"max_combinations": 16},
    )
    overrides = CartesianGenerator.generate(matrix)
    assert [o.threads for o in overrides] == [4, 8, 16]


# ---------------------------------------------------------------------------
# AC-05: Explicit strategy
# ---------------------------------------------------------------------------
def test_explicit_strategy_produces_requested_configurations():
    """AC-05: The explicit strategy produces exactly the listed configurations."""
    matrix = MatrixConfig(
        name="m",
        strategy="explicit",
        parameters={},
        include=[{"threads": 4}, {"threads": 8, "context": 8192}],
    )
    overrides = ExplicitGenerator.generate(matrix)
    assert len(overrides) == 2
    assert overrides[0].threads == 4
    assert overrides[1].threads == 8
    assert overrides[1].context == 8192


def test_explicit_strategy_requires_include():
    """AC-05: The explicit strategy without include entries is rejected."""
    with pytest.raises(ValueError, match="include"):
        MatrixConfig(name="m", strategy="explicit", parameters={}, include=[])


def test_explicit_generator_rejects_unknown_parameter():
    """AC-05: Unknown parameters in explicit entries are rejected."""
    matrix = MatrixConfig(
        name="m",
        strategy="explicit",
        parameters={},
        include=[{"threads": 4}],
    )
    matrix.include[0]["bogus"] = 1
    with pytest.raises(MatrixGeneratorError, match="Unknown matrix parameter"):
        ExplicitGenerator.generate(matrix)


# ---------------------------------------------------------------------------
# AC-06: Grouped overrides
# ---------------------------------------------------------------------------
def test_grouped_overrides_change_together():
    """AC-06: Grouped parameters are applied as one unit."""
    matrix = MatrixConfig(
        name="m",
        strategy="explicit",
        parameters={},
        include=[{"cache_type_k": "q8_0", "cache_type_v": "q8_0"}],
    )
    overrides = ExplicitGenerator.generate(matrix)
    assert overrides[0].cache_type_k == "q8_0"
    assert overrides[0].cache_type_v == "q8_0"


def test_grouped_parameters_rejected_as_separate_dimensions():
    """AC-06: Splitting a grouped pair is rejected."""
    with pytest.raises(ValueError, match="must be varied together"):
        MatrixConfig(
            name="m",
            parameters={"cache_type_k": ["q8_0"], "cache_type_v": ["q8_0"]},
        )


# ---------------------------------------------------------------------------
# AC-07: Include and exclude rules
# ---------------------------------------------------------------------------
def test_exclusion_rule_matches_all_specified_fields():
    """AC-07: An exclusion rule must match every field it specifies."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [4, 8], "context": [8192, 16384]},
        exclude=[{"threads": 4, "context": 16384}],
        execution={"max_combinations": 16},
    )
    planner = MatrixPlanner(matrix, _baseline())
    plan = planner.plan()
    remaining = {(c.override.threads, c.override.context) for c in plan.configurations}
    assert (4, 16384) not in remaining
    assert (4, 8192) in remaining
    assert plan.excluded == 1


def test_exclusion_of_single_field():
    """AC-07: A single-field rule excludes every matching combination."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [4, 8], "context": [8192, 16384]},
        exclude=[{"threads": 4}],
        execution={"max_combinations": 16},
    )
    plan = MatrixPlanner(matrix, _baseline()).plan()
    assert all(c.override.threads != 4 for c in plan.configurations)
    assert plan.excluded == 2


def test_exclusion_is_deterministic():
    """AC-07: Filtering yields the same result on repeated runs."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [4, 8], "context": [8192, 16384]},
        exclude=[{"context": 8192}],
        execution={"max_combinations": 16},
    )
    planner = MatrixPlanner(matrix, _baseline())
    first = planner.plan()
    second = planner.plan()
    assert first.execution_order == second.execution_order
    assert plan_ids(first) == plan_ids(second)


def test_include_adds_configuration_to_explicit_matrix():
    """AC-07: Include entries add explicit configurations."""
    matrix = MatrixConfig(
        name="m",
        strategy="explicit",
        parameters={},
        include=[{"threads": 4}, {"threads": 8}],
    )
    plan = MatrixPlanner(matrix, _baseline()).plan()
    assert len(plan.configurations) == 2


# ---------------------------------------------------------------------------
# AC-08: Deduplication
# ---------------------------------------------------------------------------
def test_duplicate_effective_configurations_removed():
    """AC-08: Duplicate effective configurations are removed."""
    matrix = MatrixConfig(
        name="m",
        strategy="explicit",
        parameters={},
        include=[
            {"threads": 4, "context": 8192},
            {"threads": 4, "context": 8192},
        ],
    )
    plan = MatrixPlanner(matrix, _baseline()).plan()
    assert len(plan.configurations) == 1
    assert plan.duplicate == 1


def test_duplicate_parameter_values_in_dimension_removed():
    """AC-08: Repeated values inside one dimension collapse."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [4, 4, 8]},
        execution={"max_combinations": 16},
    )
    overrides = CartesianGenerator.generate(matrix)
    assert len(overrides) == 2
    plan = MatrixPlanner(matrix, _baseline()).plan()
    assert len(plan.configurations) == 2
    assert plan.total_generated == 2


# ---------------------------------------------------------------------------
# AC-09: Deterministic identifiers
# ---------------------------------------------------------------------------
def test_configuration_ids_are_deterministic():
    """AC-09: Identifiers are stable across planner invocations."""
    matrix = MatrixConfig(name="m", parameters={"threads": [4, 8]})
    first = MatrixPlanner(matrix, _baseline()).plan()
    second = MatrixPlanner(matrix, _baseline()).plan()
    assert first.execution_order == second.execution_order
    assert all(len(h) == 64 for h in first.execution_order)


def test_configuration_id_changes_with_baseline():
    """AC-09: Identifiers include relevant baseline settings."""
    matrix = MatrixConfig(name="m", parameters={"threads": [4]})
    baseline_a = _baseline()
    baseline_b = _baseline()
    baseline_b.parameters.threads = 16
    id_a = MatrixPlanner(matrix, baseline_a).plan().execution_order[0]
    id_b = MatrixPlanner(matrix, baseline_b).plan().execution_order[0]
    assert id_a != id_b


def test_configuration_id_changes_with_override():
    """AC-09: Different overrides produce different identifiers."""
    matrix = MatrixConfig(name="m", parameters={"threads": [4, 8]})
    plan = MatrixPlanner(matrix, _baseline()).plan()
    assert plan.execution_order[0] != plan.execution_order[1]


def test_configuration_id_excludes_transient_metadata():
    """AC-09: Transient execution metadata is not part of the identity."""
    matrix = MatrixConfig(name="m", parameters={"threads": [4]})
    plan = MatrixPlanner(matrix, _baseline()).plan()
    identifier = plan.execution_order[0]
    plan.configurations[0].state = ExecutionState.SUCCESS
    plan.configurations[0].attempt = 3
    plan.configurations[0].benchmark_run_id = "abc123"
    assert plan.execution_order[0] == identifier


def test_identifier_uses_sha256_not_builtin_hash():
    """AC-09: Identifiers are SHA-256 hex digests."""
    matrix = MatrixConfig(name="m", parameters={"threads": [4]})
    plan = MatrixPlanner(matrix, _baseline()).plan()
    identifier = plan.execution_order[0]
    assert len(identifier) == 64
    assert all(ch in "0123456789abcdef" for ch in identifier)


# ---------------------------------------------------------------------------
# AC-10: Excessive matrix sizes
# ---------------------------------------------------------------------------
def test_oversized_cartesian_product_rejected():
    """AC-10: Excessive matrices are rejected instead of truncated."""
    matrix = MatrixConfig(
        name="m",
        parameters={
            "context": [8192, 16384, 32768],
            "threads": [4, 8, 16, 32],
            "batch": [256, 512, 1024],
        },
        execution={"max_combinations": 8},
    )
    with pytest.raises(MatrixGeneratorError, match="exceeds max_combinations"):
        MatrixPlanner(matrix, _baseline()).plan()


def test_oversized_explicit_list_rejected():
    """AC-10: Oversized explicit lists are rejected."""
    matrix = MatrixConfig(
        name="m",
        strategy="explicit",
        parameters={},
        include=[{"threads": 4}] * 10,
        execution={"max_combinations": 5},
    )
    with pytest.raises(MatrixGeneratorError, match="exceeds max_combinations"):
        MatrixPlanner(matrix, _baseline()).plan()


def test_matrix_is_not_silently_truncated():
    """AC-10: No silent truncation of the matrix definition."""
    matrix = MatrixConfig(
        name="m",
        parameters={"threads": [4, 8, 16]},
        execution={"max_combinations": 2},
    )
    with pytest.raises(MatrixGeneratorError):
        MatrixPlanner(matrix, _baseline()).plan()


# ---------------------------------------------------------------------------
# AC-11: Planning never starts a runtime
# ---------------------------------------------------------------------------
def test_planning_does_not_start_runtime(baseline_config, monkeypatch):
    """AC-11: Planning never starts a runtime process."""
    from llm_benchkit.runtime import LlamaCppRuntime

    def fail(*args, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("runtime must not start during planning")

    monkeypatch.setattr(LlamaCppRuntime, "start", fail)
    matrix = MatrixConfig(name="m", parameters={"threads": [4, 8]})
    plan = MatrixPlanner(matrix, baseline_config).plan()
    assert plan.executable == 2


def test_planning_produces_no_benchmark_results(baseline_config, tmp_path):
    """AC-11: Planning creates no runtime benchmark results."""
    matrix = MatrixConfig(name="m", parameters={"threads": [4, 8]})
    MatrixPlanner(matrix, baseline_config).plan()
    assert not (tmp_path / "results" / "benchmarks").exists()


# ---------------------------------------------------------------------------
# AC-12: Effective runtime arguments reuse lifecycle logic
# ---------------------------------------------------------------------------
def test_effective_runtime_args_use_lifecycle_builder(baseline_config):
    """AC-12: Effective arguments come from the BENCH-001 builder."""
    matrix = MatrixConfig(name="m", parameters={"threads": [4]})
    planner = MatrixPlanner(matrix, baseline_config)
    plan = planner.plan()
    args = plan.configurations[0].evidence_paths["effective_runtime_args"]
    assert "-t 4" in args
    assert "-c 16384" in args


def test_effective_configuration_applies_override(baseline_config):
    """AC-12: The effective configuration carries the override."""
    matrix = MatrixConfig(name="m", parameters={"threads": [12]})
    planner = MatrixPlanner(matrix, baseline_config)
    plan = planner.plan()
    effective = planner.effective_configuration(plan.configurations[0].override)
    assert effective.parameters.threads == 12
    assert effective.parameters.context == baseline_config.parameters.context


# ---------------------------------------------------------------------------
# AC-19/AC-23: Checkpoint persistence
# ---------------------------------------------------------------------------
def test_checkpoint_saved_atomically(tmp_path: Path):
    """AC-19: Checkpoints are written atomically."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    data = MatrixCheckpointData(matrix_run_id="run-1", matrix_name="m")
    checkpoint.save(data)
    assert checkpoint.checkpoint_file.exists()
    assert not list(tmp_path.glob("**/*.tmp"))
    loaded = checkpoint.load()
    assert loaded.matrix_run_id == "run-1"


def test_checkpoint_contains_required_fields(tmp_path: Path):
    """AC-19: The checkpoint contains every required field."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    data = MatrixCheckpointData(matrix_run_id="run-1", matrix_name="m")
    data.definition_fingerprint = "d"
    data.baseline_configuration_fingerprint = "b"
    checkpoint.save(data)
    payload = json.loads(checkpoint.checkpoint_file.read_text())
    for key in (
        "schema_version",
        "matrix_run_id",
        "matrix_definition_fingerprint",
        "baseline_configuration_fingerprint",
        "execution_plan",
        "configuration_ids",
        "configuration_states",
        "attempts",
        "benchmark_run_references",
        "runtime_evidence_references",
        "errors",
        "created_at",
        "updated_at",
    ):
        assert key in payload


def test_corrupted_checkpoint_rejected(tmp_path: Path):
    """AC-23: A corrupted checkpoint is rejected safely."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    checkpoint.run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.checkpoint_file.write_text("{not json")
    with pytest.raises(MatrixCheckpointError, match="corrupted"):
        checkpoint.load()


def test_missing_checkpoint_rejected(tmp_path: Path):
    """AC-23: A missing checkpoint is rejected safely."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-missing")
    with pytest.raises(MatrixCheckpointError, match="No checkpoint"):
        checkpoint.load()


# ---------------------------------------------------------------------------
# AC-22: Fingerprint compatibility
# ---------------------------------------------------------------------------
def test_incompatible_definition_detected(tmp_path: Path):
    """AC-22: A changed matrix definition blocks resume."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    data = MatrixCheckpointData(
        matrix_run_id="run-1",
        matrix_definition_fingerprint="old",
        baseline_configuration_fingerprint="base",
    )
    checkpoint.save(data)
    with pytest.raises(MatrixCheckpointConflictError, match="definition changed"):
        checkpoint.verify_compatible(data, "new", "base")


def test_incompatible_baseline_detected(tmp_path: Path):
    """AC-22: A changed baseline configuration blocks resume."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    data = MatrixCheckpointData(
        matrix_run_id="run-1",
        matrix_definition_fingerprint="def",
        baseline_configuration_fingerprint="old",
    )
    checkpoint.save(data)
    with pytest.raises(MatrixCheckpointConflictError, match="Baseline configuration changed"):
        checkpoint.verify_compatible(data, "def", "new")


# ---------------------------------------------------------------------------
# AC-24: Concurrency protection
# ---------------------------------------------------------------------------
def test_concurrent_lock_is_rejected(tmp_path: Path):
    """AC-24: A second execution of the same run is prevented."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    checkpoint.acquire_lock()
    try:
        other = MatrixCheckpoint(tmp_path, "run-1")
        with pytest.raises(MatrixLockError, match="already locked"):
            other.acquire_lock()
    finally:
        checkpoint.release_lock()


def test_stale_lock_is_reclaimed(tmp_path: Path):
    """AC-24: A stale lock from a dead process is reclaimed."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    checkpoint.lock_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.lock_file.write_text(json.dumps({"pid": 999999, "acquired_at": "now"}))
    checkpoint.acquire_lock()
    checkpoint.release_lock()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_matrix_validate_json(matrix_config_file: Path):
    """AC-27: JSON output is valid and machine-readable."""
    result = runner.invoke(app, ["matrix", "validate", "-c", str(matrix_config_file), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["name"] == "test-matrix"


def test_cli_matrix_validate_rejects_invalid(tmp_path: Path):
    """AC-03: The CLI rejects invalid matrix definitions."""
    path = tmp_path / "bad.yaml"
    path.write_text(
        BASELINE_YAML.format(output_dir=tmp_path / "results")
        + "matrix:\n  name: bad\n  strategy: cartesian\n  parameters:\n    threads: []\n"
    )
    result = runner.invoke(app, ["matrix", "validate", "-c", str(path), "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["valid"] is False


def test_cli_matrix_plan_json(matrix_config_file: Path):
    """AC-11/AC-27: Planning produces machine-readable output."""
    result = runner.invoke(app, ["matrix", "plan", "-c", str(matrix_config_file), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["counts"]["executable"] == 2
    assert len(payload["execution_order"]) == 2


def test_cli_matrix_plan_human_output(matrix_config_file: Path):
    """AC-11: Human-readable planning output is produced."""
    result = runner.invoke(app, ["matrix", "plan", "-c", str(matrix_config_file)])
    assert result.exit_code == 0
    assert "Matrix Execution Plan" in result.output


def test_cli_matrix_status_missing_run(tmp_path: Path):
    """AC-27: Status reports a missing checkpoint cleanly."""
    result = runner.invoke(
        app,
        ["matrix", "status", "--run-id", "nope", "--results-dir", str(tmp_path), "--json"],
    )
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["valid"] is False


def test_cli_matrix_status_reads_checkpoint(tmp_path: Path):
    """AC-27: Status reads a persisted checkpoint."""
    checkpoint = MatrixCheckpoint(tmp_path, "run-1")
    checkpoint.save(MatrixCheckpointData(matrix_run_id="run-1", matrix_name="m"))
    result = runner.invoke(
        app,
        ["matrix", "status", "--run-id", "run-1", "--results-dir", str(tmp_path), "--json"],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["matrix_run_id"] == "run-1"


def test_cli_existing_commands_preserved():
    """AC-01: Existing CLI commands remain available."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("doctor", "plan", "run", "runtime", "benchmark", "matrix"):
        assert command in result.output


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _baseline():
    """Return a baseline configuration for planner tests."""
    from llm_benchkit.config import BenchkitConfig

    return BenchkitConfig(
        runtime={
            "binary": "/tmp/llama-server",
            "host": "127.0.0.1",
            "port": 18060,
        },
        model={"name": "test-model", "path": "/tmp/model.gguf"},
        parameters={
            "context": 16384,
            "batch": 512,
            "ubatch": 128,
            "threads": 8,
            "gpu_layers": 99,
        },
        output={"directory": "/tmp/results"},
    )


def plan_ids(plan) -> list[str]:
    """Return the execution order of a plan."""
    return list(plan.execution_order)
