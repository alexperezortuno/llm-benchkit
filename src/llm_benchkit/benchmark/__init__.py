"""Benchmark module for llm-benchkit."""

from llm_benchkit.benchmark.client import (
    CompletionRequest,
    InferenceResult,
    LlamaCppClient,
    SSEEvent,
    SSEParser,
)
from llm_benchkit.benchmark.models import (
    COMMON_DEFAULTS,
    MODE_DEFAULTS,
    BenchmarkConfig,
    BenchmarkConfigWithDefaults,
    BenchmarkMode,
    BenchmarkResult,
    BenchmarkSample,
    BenchmarkStatistics,
    BenchmarkStatus,
    BenchmarkSuite,
    NativeTimings,
    SamplePhase,
    SampleStatus,
    apply_mode_defaults,
    collect_reproducibility_metadata,
    fingerprint_model_shards,
    fingerprint_runtime_binary,
)
from llm_benchkit.benchmark.runner import BenchmarkRunner, create_benchmark_plan
from llm_benchkit.benchmark.statistics import (
    aggregate_samples,
    calculate_cv,
    validate_timing_consistency,
)

__all__ = [
    "COMMON_DEFAULTS",
    "MODE_DEFAULTS",
    # Models
    "BenchmarkConfig",
    "BenchmarkConfigWithDefaults",
    "BenchmarkMode",
    "BenchmarkResult",
    # Runner
    "BenchmarkRunner",
    "BenchmarkSample",
    "BenchmarkStatistics",
    "BenchmarkStatus",
    "BenchmarkSuite",
    # Client
    "CompletionRequest",
    "InferenceResult",
    "LlamaCppClient",
    "NativeTimings",
    "SSEEvent",
    "SSEParser",
    "SamplePhase",
    "SampleStatus",
    # Statistics
    "aggregate_samples",
    "apply_mode_defaults",
    "calculate_cv",
    "collect_reproducibility_metadata",
    "create_benchmark_plan",
    "fingerprint_model_shards",
    "fingerprint_runtime_binary",
    "validate_timing_consistency",
]
