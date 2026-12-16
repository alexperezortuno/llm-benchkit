"""Performance benchmark suite implementation."""

import time
from dataclasses import dataclass
from datetime import UTC, datetime

from llm_benchkit.benchmark.client import CompletionRequest, InferenceResult, LlamaCppClient
from llm_benchkit.benchmark.models import (
    BenchmarkConfigWithDefaults,
    BenchmarkSample,
    BenchmarkStatistics,
    SamplePhase,
    SampleStatus,
)
from llm_benchkit.benchmark.statistics import aggregate_samples


@dataclass
class ExecutionContext:
    """Context for benchmark execution."""

    client: LlamaCppClient
    config: BenchmarkConfigWithDefaults
    prompt_tokens: int | None = None
    request_template: CompletionRequest | None = None


class PerformanceSuite:
    """Performance benchmark suite implementation."""

    def __init__(self, context: ExecutionContext):
        self.context = context

    async def validate_context_capacity(self) -> tuple[bool, str | None]:
        """Validate that prompt + generation fits in context."""
        if self.context.prompt_tokens is None:
            return False, "Prompt token count not available"

        self.context.prompt_tokens + self.context.config.max_tokens
        # We'll check against the runtime's actual context size
        # This is a placeholder - actual validation happens in runner
        return True, None

    async def execute_first_request(self) -> BenchmarkSample:
        """Execute the first-request measurement."""
        sample = BenchmarkSample(
            phase=SamplePhase.FIRST_REQUEST,
            sequence=0,
            requested_generation_tokens=self.context.config.max_tokens,
        )

        request_start_mono = time.monotonic()
        request_start_wall = datetime.now(UTC)
        sample.request_started_at = request_start_wall.isoformat(timespec="milliseconds")

        result = await self._execute_request(sample)

        request_end_mono = time.monotonic()
        request_end_wall = datetime.now(UTC)
        sample.request_completed_at = request_end_wall.isoformat(timespec="milliseconds")

        # Store monotonic times for duration calculations
        sample._request_start_mono = request_start_mono
        sample._request_end_mono = request_end_mono

        self._populate_sample(sample, result)
        return sample

    async def execute_warmup(self, count: int) -> list[BenchmarkSample]:
        """Execute warmup requests."""
        samples = []
        for i in range(count):
            sample = BenchmarkSample(
                phase=SamplePhase.WARMUP,
                sequence=i + 1,
                requested_generation_tokens=self.context.config.max_tokens,
            )

            request_start_mono = time.monotonic()
            request_start_wall = datetime.now(UTC)
            sample.request_started_at = request_start_wall.isoformat(timespec="milliseconds")

            result = await self._execute_request(sample)

            request_end_mono = time.monotonic()
            request_end_wall = datetime.now(UTC)
            sample.request_completed_at = request_end_wall.isoformat(timespec="milliseconds")

            # Store monotonic times for duration calculations
            sample._request_start_mono = request_start_mono
            sample._request_end_mono = request_end_mono

            self._populate_sample(sample, result)
            samples.append(sample)

        return samples

    async def execute_measured(self, count: int) -> list[BenchmarkSample]:
        """Execute measured repetitions."""
        samples = []
        for i in range(count):
            sample = BenchmarkSample(
                phase=SamplePhase.MEASURED,
                sequence=i + 1,
                requested_generation_tokens=self.context.config.max_tokens,
            )

            request_start_mono = time.monotonic()
            request_start_wall = datetime.now(UTC)
            sample.request_started_at = request_start_wall.isoformat(timespec="milliseconds")

            result = await self._execute_request(sample)

            request_end_mono = time.monotonic()
            request_end_wall = datetime.now(UTC)
            sample.request_completed_at = request_end_wall.isoformat(timespec="milliseconds")

            # Store monotonic times for duration calculations
            sample._request_start_mono = request_start_mono
            sample._request_end_mono = request_end_mono

            self._populate_sample(sample, result)
            samples.append(sample)

        return samples

    async def _execute_request(self, sample: BenchmarkSample) -> InferenceResult:
        """Execute a single inference request."""
        request = self._build_request()
        return await self.context.client.completion(request)

    def _build_request(self) -> CompletionRequest:
        """Build completion request from config."""
        if self.context.request_template:
            return self.context.request_template

        cfg = self.context.config
        request = CompletionRequest(
            prompt=cfg.prompt,
            n_predict=cfg.max_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            repeat_penalty=cfg.repeat_penalty,
            seed=cfg.seed,
            cache_prompt=cfg.cache_prompt,
            ignore_eos=cfg.ignore_eos,
        )
        self.context.request_template = request
        return request

    def _populate_sample(self, sample: BenchmarkSample, result: InferenceResult) -> None:
        """Populate sample from inference result."""
        sample.status = SampleStatus.SUCCESS if result.success else SampleStatus.FAILED
        sample.error = result.error

        if result.success:
            sample.prompt_tokens = result.prompt_tokens
            sample.generated_tokens = result.generated_tokens
            sample.prompt_processing_ms = result.prompt_processing_ms
            sample.generation_ms = result.generation_ms
            sample.prefill_tps = result.prefill_tps
            sample.decode_tps = result.decode_tps
            sample.native_decode_tps = result.native_decode_tps
            sample.ttft_ms = result.ttft_ms
            sample.end_to_end_ms = result.end_to_end_ms
            sample.stop_reason = result.stop_reason
            sample.cache_information = result.cache_information
            sample.native_timings = result.native_timings
            sample.raw_events = result.raw_events

            # Check for incomplete generation
            if (
                result.generated_tokens is not None
                and self.context.config.max_tokens > result.generated_tokens
                and result.stop_reason
                and result.stop_reason != "length"
            ):
                sample.status = SampleStatus.INCOMPLETE
        else:
            # Classify error type
            error_lower = (result.error or "").lower()
            if "timeout" in error_lower:
                sample.status = SampleStatus.TIMEOUT
            else:
                sample.status = SampleStatus.ERROR

    @staticmethod
    def aggregate_statistics(measured_samples: list[BenchmarkSample]) -> BenchmarkStatistics:
        """Aggregate measured sample statistics."""
        return aggregate_samples(measured_samples)
