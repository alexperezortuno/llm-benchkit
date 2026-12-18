"""Tests for the deterministic context benchmark (BENCH-006)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_benchkit.benchmark.models import BenchmarkMode
from llm_benchkit.cli import app
from llm_benchkit.context.assembler import (
    PromptAssembler,
    estimate_tokens,
    needle_record_text,
)
from llm_benchkit.context.capacity import (
    detect_truncation,
    validate_context_capacity,
)
from llm_benchkit.context.dataset import DatasetGenerator
from llm_benchkit.context.evaluation import evaluate_retrieval, normalize_response
from llm_benchkit.context.models import (
    ContextConfig,
    ContextStatistics,
    PositionVerification,
    RetrievalMode,
    TruncationStatus,
    case_count_for,
    resolve_context_config,
)
from llm_benchkit.context.planner import ContextPlanner

runner = CliRunner()

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

IDENTIFIER_RE = re.compile(r"^[A-HJ-NP-Z2-9]{4}-[A-HJ-NP-Z2-9]{4}$")


def _word_tokenizer(text: str) -> list[int]:
    return list(range(len(text.split())))


async def _async_tokenizer(text: str) -> list[int] | None:
    return _word_tokenizer(text)


def _std_config(**overrides) -> ContextConfig:
    return resolve_context_config({}, BenchmarkMode.STANDARD, overrides)


def _quick_config(**overrides) -> ContextConfig:
    return resolve_context_config({}, BenchmarkMode.QUICK, overrides)


CONTEXT_YAML = """
runtime:
  binary: "/tmp/llama-server"
  host: "127.0.0.1"
  port: 18060

model:
  name: "test-model"
  path: "/tmp/model.gguf"

parameters:
  context: 8192
  batch: 512
  ubatch: 128
  threads: 4
  gpu_layers: 0
  parallel: 1

output:
  directory: "{output_dir}"

benchmark:
  suite: context
  mode: {mode}
  context:
    target_prompt_tokens: [1024, 2048]
    needle_positions: [0.25, 0.75]
    retrieval_modes: [single]
    repetitions: 1
    dataset_seed: 42
"""


@pytest.fixture
def context_config_file(tmp_path: Path) -> Path:
    """Write a context benchmark YAML and return its path."""
    path = tmp_path / "context.yaml"
    path.write_text(CONTEXT_YAML.format(output_dir=tmp_path / "results", mode="quick"))
    return path


# ---------------------------------------------------------------------------
# Configuration and mode defaults
# ---------------------------------------------------------------------------


def test_resolve_context_config_standard_case_count():
    """AC: standard mode produces the documented 36 logical cases."""
    config = resolve_context_config({}, BenchmarkMode.STANDARD)
    assert case_count_for(config) == 36
    assert config.target_prompt_tokens == [2048, 4096, 8192]
    assert config.needle_positions == [0.10, 0.50, 0.90]
    assert set(config.retrieval_modes) == {RetrievalMode.SINGLE, RetrievalMode.MULTI}
    assert config.repetitions == 2


def test_resolve_context_config_quick_case_count():
    """AC: quick mode produces 4 logical cases."""
    assert case_count_for(resolve_context_config({}, BenchmarkMode.QUICK)) == 4


def test_resolve_context_config_full_case_count():
    """AC: full mode produces 150 logical cases."""
    config = resolve_context_config({}, BenchmarkMode.FULL)
    assert case_count_for(config) == 150
    assert config.repetitions == 3
    assert config.max_cases == 1000


def test_explicit_yaml_overrides_mode_defaults():
    """AC: explicit values beat mode defaults."""
    config = resolve_context_config(
        {"target_prompt_tokens": [512], "repetitions": 5}, BenchmarkMode.STANDARD
    )
    assert config.target_prompt_tokens == [512]
    assert config.repetitions == 5
    assert case_count_for(config) == 5 * 3 * 2


def test_context_config_rejects_empty_targets():
    """AC: empty token targets are rejected."""
    with pytest.raises(ValueError):
        ContextConfig(target_prompt_tokens=[])


def test_context_config_rejects_out_of_range_positions():
    """AC: needle positions must be inside the open range (0, 1)."""
    with pytest.raises(ValueError):
        ContextConfig(needle_positions=[0.0])
    with pytest.raises(ValueError):
        ContextConfig(needle_positions=[1.0])


def test_context_config_requires_multi_needle_count_at_least_two():
    """AC: multi retrieval requires at least two needles."""
    with pytest.raises(ValueError):
        ContextConfig(retrieval_modes=[RetrievalMode.MULTI], multi_needle_count=1)


def test_context_config_deduplicates_targets():
    """AC: duplicate token targets are deduplicated deterministically."""
    config = ContextConfig(target_prompt_tokens=[2048, 2048, 4096])
    assert config.target_prompt_tokens == [2048, 4096]


def test_context_config_forbids_unknown_keys():
    """AC: the context section forbids unknown keys."""
    with pytest.raises(ValueError):
        ContextConfig(**{"not_a_real_field": 1})


# ---------------------------------------------------------------------------
# Dataset determinism
# ---------------------------------------------------------------------------


def test_dataset_same_seed_same_output():
    """AC: a fixed seed produces a byte-identical dataset."""
    g1 = DatasetGenerator(42)
    g2 = DatasetGenerator(42)
    assert g1.dataset_fingerprint == g2.dataset_fingerprint
    case1 = g1.make_case(2048, 0.5, RetrievalMode.SINGLE, 1, 3)
    case2 = g2.make_case(2048, 0.5, RetrievalMode.SINGLE, 1, 3)
    assert case1.case_id == case2.case_id
    assert case1.expected == case2.expected


def test_dataset_different_seed_different_fingerprint():
    """AC: distinct seeds yield distinct fingerprints."""
    assert DatasetGenerator(1).dataset_fingerprint != DatasetGenerator(2).dataset_fingerprint


def test_dataset_identifiers_match_format():
    """AC: identifiers use the XXXX-XXXX unambiguous alphabet."""
    case = DatasetGenerator(42).make_case(2048, 0.5, RetrievalMode.SINGLE, 1, 3)
    for identifier in case.expected.values():
        assert IDENTIFIER_RE.match(identifier), identifier


def test_dataset_project_names_uppercase():
    """AC: project names are uppercase and unambiguous."""
    case = DatasetGenerator(42).make_case(2048, 0.5, RetrievalMode.SINGLE, 1, 3)
    for project in case.expected:
        assert project.isupper()
        assert project.isalpha()


def test_dataset_filler_cannot_collide_with_needles():
    """AC: lowercase filler never contains a target identifier."""
    generator = DatasetGenerator(7)
    case = generator.make_case(4096, 0.5, RetrievalMode.MULTI, 1, 3)
    stream = generator.filler_words(case.case_id)
    filler = " ".join(stream.sentences(100))
    assert filler == filler.lower()
    for identifier in case.expected.values():
        assert identifier not in filler
    for project in case.expected:
        assert project not in filler


def test_dataset_multi_needle_unique_projects():
    """AC: multi-needle cases use distinct projects."""
    case = DatasetGenerator(42).make_case(4096, 0.5, RetrievalMode.MULTI, 1, 3)
    assert len(case.needles) == 3
    assert len({n.project for n in case.needles}) == 3
    assert len({n.identifier for n in case.needles}) == 3


# ---------------------------------------------------------------------------
# Prompt assembly and token budget
# ---------------------------------------------------------------------------


def test_estimate_tokens_heuristic():
    """AC: token estimation is a character heuristic."""
    assert estimate_tokens("") == 0
    assert estimate_tokens("x" * 40) == 10


def test_needle_record_text_rendering():
    """AC: needle records render deterministically."""
    assert (
        needle_record_text("ORION", "ABCD-2345")
        == "The verification identifier for project ORION is ABCD-2345."
    )


@pytest.mark.asyncio
async def test_assembler_without_tokenizer_is_not_exact():
    """AC: without a tokenizer the assembler reports provisional estimates only."""
    config = _quick_config()
    generator = DatasetGenerator(config.dataset_seed)
    case = generator.make_case(1024, 0.25, RetrievalMode.SINGLE, 1, 3)
    assembler = PromptAssembler(generator, config.token_tolerance, tokenizer=None)
    assembled = await assembler.assemble(case)
    assert assembled.tokenizer_available is False
    assert assembled.exact_tokenization is False
    assert assembled.actual_prompt_tokens is None
    assert assembled.position_verification == PositionVerification.UNAVAILABLE


@pytest.mark.asyncio
async def test_assembler_with_tokenizer_fits_target():
    """AC: with a tokenizer the prompt token count lands within tolerance."""
    config = _quick_config()
    generator = DatasetGenerator(config.dataset_seed)
    case = generator.make_case(1024, 0.25, RetrievalMode.SINGLE, 1, 3)
    assembler = PromptAssembler(generator, config.token_tolerance, tokenizer=_async_tokenizer)
    assembled = await assembler.assemble(case)
    assert assembled.tokenizer_available is True
    assert assembled.exact_tokenization is True
    assert assembled.actual_prompt_tokens is not None
    assert abs(assembled.actual_prompt_tokens - case.target_prompt_tokens) <= config.token_tolerance


@pytest.mark.asyncio
async def test_assembler_reports_needle_position():
    """AC: needle token offsets and normalized position are recorded."""
    config = _quick_config()
    generator = DatasetGenerator(config.dataset_seed)
    case = generator.make_case(1024, 0.25, RetrievalMode.SINGLE, 1, 3)
    assembler = PromptAssembler(generator, config.token_tolerance, tokenizer=_async_tokenizer)
    assembled = await assembler.assemble(case)
    assert assembled.needle_start_token is not None
    assert assembled.needle_end_token is not None
    assert assembled.needle_end_token > assembled.needle_start_token
    assert assembled.position_verification == PositionVerification.DERIVED
    assert assembled.actual_normalized_position is not None
    assert 0.0 < assembled.actual_normalized_position < 1.0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_evaluation_single_exact_match():
    """AC: exact single-identifier answers score exact_match."""
    case = DatasetGenerator(42).make_case(2048, 0.5, RetrievalMode.SINGLE, 1, 3)
    identifier = next(iter(case.expected.values()))
    result = evaluate_retrieval(case, identifier)
    assert result["complete"] is True
    assert result["exact_match"] is True
    assert result["needle_correct"] == 1


def test_evaluation_single_retrieved_in_context():
    """AC: an identifier embedded in prose is still retrieved."""
    case = DatasetGenerator(42).make_case(2048, 0.5, RetrievalMode.SINGLE, 1, 3)
    identifier = next(iter(case.expected.values()))
    result = evaluate_retrieval(case, f"The identifier is {identifier}.")
    assert result["complete"] is True
    assert result["exact_match"] is False


def test_evaluation_single_not_retrieved():
    """AC: a wrong identifier is not retrieved."""
    case = DatasetGenerator(42).make_case(2048, 0.5, RetrievalMode.SINGLE, 1, 3)
    result = evaluate_retrieval(case, "ZZZZ-9999")
    assert result["complete"] is False
    assert result["needle_correct"] == 0


def test_evaluation_multi_json_exact_match():
    """AC: a JSON object mapping every project scores complete and exact."""
    case = DatasetGenerator(42).make_case(4096, 0.5, RetrievalMode.MULTI, 1, 3)
    result = evaluate_retrieval(case, json.dumps(case.expected, sort_keys=True))
    assert result["complete"] is True
    assert result["exact_match"] is True
    assert result["needle_correct"] == len(case.expected)


def test_evaluation_multi_partial_retrieval():
    """AC: partial multi-needle retrieval reports correct counts."""
    case = DatasetGenerator(42).make_case(4096, 0.5, RetrievalMode.MULTI, 1, 3)
    one = next(iter(case.expected.values()))
    result = evaluate_retrieval(case, one)
    assert result["complete"] is False
    assert result["needle_correct"] == 1
    assert result["needle_expected"] == len(case.expected)


def test_normalize_response_strips_whitespace():
    """AC: normalization strips surrounding whitespace only."""
    assert normalize_response("  hello  ") == "hello"
    assert not normalize_response(None)


# ---------------------------------------------------------------------------
# Capacity and truncation
# ---------------------------------------------------------------------------


def test_validate_context_capacity_fits():
    """AC: a prompt plus budget within capacity fits."""
    check = validate_context_capacity(4096, 1024, 256, 64)
    assert check.fits is True
    assert check.effective_capacity == 4096


def test_validate_context_capacity_exceeds():
    """AC: an over-budget prompt does not fit."""
    check = validate_context_capacity(4096, 4000, 256, 64)
    assert check.fits is False
    assert check.required_tokens == 4320


def test_validate_context_capacity_parallel_division():
    """AC: parallel sequences divide the effective capacity."""
    check = validate_context_capacity(4096, 2000, 256, 64, parallel=2)
    assert check.effective_capacity == 2048
    assert check.fits is False
    assert check.required_tokens == 2320


def test_validate_context_capacity_unavailable():
    """AC: a missing context size is reported, never fabricated."""
    check = validate_context_capacity(None, 1024, 256, 64)
    assert check.fits is None
    assert check.reason == "context size unavailable"


def test_detect_truncation_native_wins():
    """AC: native truncation is reported first."""
    result = detect_truncation(100, 256, "stop", True, prompt_exceeds_context=False)
    assert result.status == TruncationStatus.CONTEXT_SHIFT


def test_detect_truncation_prompt_exceeds():
    """AC: prompt overflow is classified distinctly."""
    result = detect_truncation(100, 256, "stop", False, prompt_exceeds_context=True)
    assert result.status == TruncationStatus.PROMPT_EXCEEDS_CONTEXT


def test_detect_truncation_generation_limit():
    """AC: hitting n_predict reports generation limit."""
    result = detect_truncation(256, 256, "stop", False, prompt_exceeds_context=False)
    assert result.status == TruncationStatus.GENERATION_LIMIT


def test_detect_truncation_natural_stop():
    """AC: a natural stop means no truncation."""
    result = detect_truncation(100, 256, "eos", False)
    assert result.status == TruncationStatus.NONE


def test_detect_truncation_unknown():
    """AC: insufficient evidence yields unknown."""
    result = detect_truncation(None, 256, None, None)
    assert result.status == TruncationStatus.UNKNOWN


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def test_planner_generates_expected_case_count():
    """AC: the planner produces one case per logical combination."""
    config = _std_config()
    planner = ContextPlanner(config, BenchmarkMode.STANDARD)
    plan = planner.plan()
    assert plan["total_cases"] == 36
    assert plan["suite"] == "context"
    assert plan["mode"] == "standard"
    assert len(plan["cases"]) == 36


def test_planner_breakdown_is_balanced():
    """AC: the case breakdown reflects the cartesian product."""
    config = _std_config()
    planner = ContextPlanner(config, BenchmarkMode.STANDARD)
    plan = planner.plan()
    breakdown = plan["case_breakdown"]
    assert breakdown["by_target_prompt_tokens"] == {2048: 12, 4096: 12, 8192: 12}
    assert breakdown["by_retrieval_mode"] == {"single": 18, "multi": 18}


def test_planner_plan_is_deterministic():
    """AC: the plan is deterministic across runs."""
    config = _std_config()
    p1 = ContextPlanner(config, BenchmarkMode.STANDARD).plan()
    p2 = ContextPlanner(config, BenchmarkMode.STANDARD).plan()
    assert p1 == p2


def test_planner_respects_max_cases_field():
    """AC: the plan reports the configured max_cases bound."""
    config = _std_config()
    plan = ContextPlanner(config, BenchmarkMode.STANDARD).plan()
    assert plan["max_cases"] == config.max_cases


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_statistics_accuracy_properties():
    """AC: accuracy numerators/denominators are explicit."""
    stats = ContextStatistics()
    assert stats.exact_match_accuracy is None
    stats.exact_match_numerator = 2
    stats.exact_match_denominator = 4
    assert stats.exact_match_accuracy == 0.5
    stats.needle_correct = 3
    stats.needle_expected = 6
    assert stats.needle_retrieval_accuracy == 0.5


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_context_validate_cli(context_config_file: Path):
    """AC: context validate reports a valid plan without a runtime."""
    result = runner.invoke(app, ["context", "validate", "-c", str(context_config_file), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["total_cases"] == 4
    assert payload["mode"] == "quick"


def test_context_plan_cli(context_config_file: Path):
    """AC: context plan emits a machine-readable plan."""
    result = runner.invoke(app, ["context", "plan", "-c", str(context_config_file), "--json"])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["suite"] == "context"
    assert plan["total_cases"] == 4
    assert plan["dataset_seed"] == 42


def test_context_validate_rejects_invalid(tmp_path: Path):
    """AC: an invalid context section fails validation with a non-zero exit."""
    bad = CONTEXT_YAML.replace("needle_positions: [0.25, 0.75]", "needle_positions: [1.5]").format(
        output_dir=tmp_path / "results", mode="quick"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(bad)
    result = runner.invoke(app, ["context", "validate", "-c", str(path), "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["valid"] is False


def test_benchmark_plan_suite_context(context_config_file: Path):
    """AC: the benchmark plan command routes suite=context to context plan."""
    result = runner.invoke(
        app,
        ["benchmark", "plan", "--suite", "context", "-c", str(context_config_file), "--json"],
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["suite"] == "context"
