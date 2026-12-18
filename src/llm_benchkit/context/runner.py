"""Context benchmark runner.

Orchestrates the runtime lifecycle, per-case prompt assembly, capacity
validation, inference, deterministic evaluation and evidence persistence. It
reuses the BENCH-001 runtime lifecycle and the BENCH-002 inference client and
sample model; it does not reimplement them.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from pathlib import Path

from llm_benchkit.benchmark.client import CompletionRequest, InferenceResult, LlamaCppClient
from llm_benchkit.benchmark.models import (
    BenchmarkConfigWithDefaults,
    BenchmarkSample,
    SamplePhase,
    SampleStatus,
)
from llm_benchkit.config import BenchkitConfig
from llm_benchkit.context.assembler import PromptAssembler
from llm_benchkit.context.capacity import detect_truncation, validate_context_capacity
from llm_benchkit.context.dataset import DatasetGenerator
from llm_benchkit.context.evaluation import evaluate_retrieval
from llm_benchkit.context.evidence import ContextEvidenceManager
from llm_benchkit.context.models import (
    CaseState,
    ContextCase,
    ContextCaseResult,
    ContextConfig,
    ContextResult,
    ContextRunStatus,
    ContextStatistics,
)
from llm_benchkit.context.planner import ContextPlanner
from llm_benchkit.runtime import LlamaCppRuntime


class ContextRunner:
    """Orchestrates a context benchmark run."""

    def __init__(
        self,
        config: BenchkitConfig,
        context_config: ContextConfig,
        benchmark_config: BenchmarkConfigWithDefaults,
        evidence_dir: Path | None = None,
        fingerprint: bool = False,
        client: LlamaCppClient | None = None,
    ):
        self.config = config
        self.context_config = context_config
        self.benchmark_config = benchmark_config
        self.evidence_dir = evidence_dir or Path(config.output.directory)
        self.fingerprint = fingerprint
        self._injected_client = client

        self.runtime: LlamaCppRuntime | None = None
        self.client: LlamaCppClient | None = client
        self.evidence: ContextEvidenceManager | None = None
        self.result: ContextResult | None = None
        self._context_size: int | None = None
        self._parallel: int = getattr(config.parameters, "parallel", 1)

    async def run(self) -> ContextResult:
        start = time.monotonic()
        self.result = ContextResult(
            mode=self.benchmark_config.mode.value,
            model=self.config.model.name,
        )
        self.evidence = ContextEvidenceManager(self.evidence_dir, self.result.run_id)
        self.evidence.create_run_directory()

        generator = DatasetGenerator(self.context_config.dataset_seed)
        self.result.dataset = generator.manifest().to_dict()
        self.result.config = self.context_config.model_dump(mode="json")

        planner = ContextPlanner(self.context_config, self.benchmark_config.mode)
        cases = planner.generate_cases()
        plan = planner.plan()
        self.evidence.persist_plan(plan)
        self.evidence.persist_dataset_manifest(self.result.dataset)

        if not cases:
            self.result.status = ContextRunStatus.NO_CASES
            self._finalize(start, fail_on_error=True)
            return self.result

        try:
            await self._prepare_client()

            self._context_size = await self.client.get_context_size() if self.client else None
            if self._context_size is None:
                self._context_size = self.config.parameters.context

            assembler = PromptAssembler(
                generator,
                self.context_config.token_tolerance,
                tokenizer=self.client.tokenize if self.client else None,
            )

            case_results: list[ContextCaseResult] = []
            for case in cases:
                case_results.append(await self._run_case(case, assembler))

            self.result.cases = case_results
            self.result.statistics = self._aggregate(case_results)
            self.result.status = ContextRunStatus.SUCCESS
        except asyncio.CancelledError:
            self.result.status = ContextRunStatus.INTERRUPTED
            self.result.error = "interrupted"
            raise
        except Exception as exc:  # pragma: no cover - defensive
            self.result.status = ContextRunStatus.INFERENCE_FAILED
            self.result.error = str(exc)
        finally:
            await self._shutdown()

        self._finalize(start, fail_on_error=True)
        return self.result

    async def _prepare_client(self) -> None:
        if self.client is not None:
            return
        self.runtime = LlamaCppRuntime(self.config, evidence_dir=self.evidence_dir / "runtime")
        self.runtime.start()
        await self.runtime.wait_until_ready()
        await self.runtime.collect_metadata()
        if self.runtime.lifecycle:
            self.result.runtime_status = self.runtime.lifecycle.overall_status
            self.result.runtime_run_id = self.runtime.lifecycle.run_id
            self.result.runtime_version = self.runtime.lifecycle.runtime_version
            self.result.startup_seconds = self.runtime.lifecycle.startup_duration
        self.client = LlamaCppClient(
            host=self.config.runtime.host,
            port=self.config.runtime.port,
            request_timeout=self.benchmark_config.request_timeout,
        )

    async def _run_case(self, case: ContextCase, assembler: PromptAssembler) -> ContextCaseResult:
        result = ContextCaseResult(case=case, state=CaseState.ATTEMPTED)
        result.configured_context = self._context_size
        result.reserved_response_tokens = self.benchmark_config.max_tokens
        result.context_safety_margin = self.context_config.context_safety_margin

        assembled = await assembler.assemble(case)
        result.estimated_prompt_tokens = assembled.estimated_prompt_tokens
        result.actual_prompt_tokens = assembled.actual_prompt_tokens
        result.tokenizer_available = assembled.tokenizer_available
        result.exact_tokenization = assembled.exact_tokenization
        result.token_fitting_iterations = assembled.fitting_iterations
        if assembled.actual_prompt_tokens is not None:
            result.prompt_token_delta = assembled.actual_prompt_tokens - case.target_prompt_tokens
        result.actual_start_token = assembled.needle_start_token
        result.actual_end_token = assembled.needle_end_token
        result.actual_normalized_position = assembled.actual_normalized_position
        result.placement_deviation = assembled.placement_deviation
        result.position_verification = assembled.position_verification

        prompt_tokens = (
            assembled.actual_prompt_tokens
            if assembled.actual_prompt_tokens is not None
            else assembled.estimated_prompt_tokens
        )
        capacity = validate_context_capacity(
            self._context_size,
            prompt_tokens,
            self.benchmark_config.max_tokens,
            self.context_config.context_safety_margin,
            self._parallel,
        )
        result.effective_context_capacity = capacity.effective_capacity
        result.context_budget_ok = capacity.fits

        if capacity.fits is False and assembled.exact_tokenization:
            result.state = CaseState.SKIPPED
            result.skip_reason = capacity.reason
            return result

        if self.client is None:
            result.state = CaseState.ERROR
            result.error = "client not initialized"
            return result

        request = CompletionRequest(
            prompt=assembled.prompt,
            n_predict=self.benchmark_config.max_tokens,
            temperature=self.benchmark_config.temperature,
            top_p=self.benchmark_config.top_p,
            top_k=self.benchmark_config.top_k,
            repeat_penalty=self.benchmark_config.repeat_penalty,
            seed=self.benchmark_config.seed,
            cache_prompt=self.benchmark_config.cache_prompt,
            ignore_eos=self.benchmark_config.ignore_eos,
        )
        inference = await self.client.completion(request)

        result.sample = self._build_sample(inference)
        result.raw_response = inference.generated_text
        result.normalized_response = inference.generated_text.strip()

        evaluation = evaluate_retrieval(case, inference.generated_text)
        result.evaluation = evaluation

        native_truncated = None
        if inference.native_timings is not None:
            native_truncated = inference.native_timings.truncated
        result.truncation = detect_truncation(
            inference.generated_tokens,
            self.benchmark_config.max_tokens,
            inference.stop_reason,
            native_truncated,
            prompt_exceeds_context=(capacity.fits is False),
        )

        if inference.success:
            result.state = CaseState.SUCCESS
        else:
            result.state = CaseState.FAILED
            result.error = inference.error
            result.error_classification = inference.error.split(":")[0] if inference.error else None
        return result

    @staticmethod
    def _build_sample(inference: InferenceResult) -> BenchmarkSample:
        status = SampleStatus.SUCCESS if inference.success else SampleStatus.ERROR
        return BenchmarkSample(
            phase=SamplePhase.MEASURED,
            status=status,
            prompt_tokens=inference.prompt_tokens,
            generated_tokens=inference.generated_tokens,
            prefill_tps=inference.prefill_tps,
            decode_tps=inference.decode_tps,
            native_decode_tps=inference.native_decode_tps,
            ttft_ms=inference.ttft_ms,
            end_to_end_ms=inference.end_to_end_ms,
            stop_reason=inference.stop_reason,
            cache_information=inference.cache_information,
            native_timings=inference.native_timings,
            error=inference.error,
        )

    def _aggregate(self, results: list[ContextCaseResult]) -> ContextStatistics:
        stats = ContextStatistics()
        stats.planned_cases = len(results)
        for result in results:
            if result.state == CaseState.SKIPPED:
                stats.skipped_cases += 1
                if result.context_budget_ok is False:
                    stats.context_overflow_count += 1
                continue
            if result.state in {
                CaseState.SUCCESS,
                CaseState.FAILED,
                CaseState.TIMEOUT,
                CaseState.ERROR,
            }:
                stats.attempted_cases += 1
            if result.state == CaseState.SUCCESS:
                stats.success_cases += 1
            elif result.state in {CaseState.FAILED, CaseState.TIMEOUT, CaseState.ERROR}:
                stats.failed_cases += 1

            if result.evaluation is None:
                continue
            stats.evaluated_cases += 1
            stats.exact_match_denominator += 1
            if result.evaluation.get("exact_match"):
                stats.exact_match_numerator += 1
            stats.needle_correct += int(result.evaluation.get("needle_correct", 0))
            stats.needle_expected += int(result.evaluation.get("needle_expected", 0))
            stats.complete_denominator += 1
            if result.evaluation.get("complete"):
                stats.complete_correct += 1
        return stats

    async def _shutdown(self) -> None:
        if self.runtime is not None:
            self.runtime.stop()
            if self.runtime.lifecycle:
                self.result.shutdown_seconds = self.runtime.lifecycle.shutdown_duration
                self.result.cleanup_verification = {
                    "process_exit_verified": self.runtime.lifecycle.process_exit_verified,
                    "process_group_cleanup_verified": (
                        self.runtime.lifecycle.process_group_cleanup_verified
                    ),
                    "port_release_verified": self.runtime.lifecycle.port_release_verified,
                }
                # Only persist runtime evidence when the runtime actually started
                # and created an evidence directory; a runtime that failed before
                # startup has no configuration path and must not write to cwd.
                config_path = self.runtime.lifecycle.evidence_paths.get("configuration")
                if config_path:
                    try:
                        await self.runtime.persist_evidence({})
                    except Exception:
                        pass
        if self.client is not None and self._injected_client is None:
            await self.client.close()

    def _finalize(self, start: float, *, fail_on_error: bool) -> None:
        assert self.result is not None
        self.result.completed_at = datetime.now().isoformat()
        self.result.duration_seconds = time.monotonic() - start
        assert self.evidence is not None
        try:
            self.evidence.persist_cases([c.to_dict() for c in self.result.cases])
            self.evidence.persist_result(self.result)
            self.evidence.persist_report(self.result)
        except Exception as exc:  # pragma: no cover - defensive
            if fail_on_error:
                self.result.status = ContextRunStatus.EVIDENCE_FAILED
                self.result.error = str(exc)
        self.result.evidence_paths = self.evidence.get_evidence_paths()


__all__ = ["ContextRunner"]
