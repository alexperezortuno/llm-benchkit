"""Statistical aggregation functions for benchmark results."""

import statistics

from llm_benchkit.benchmark.models import (
    BenchmarkSample,
    BenchmarkStatistics,
    SamplePhase,
    SampleStatus,
)


def aggregate_samples(samples: list[BenchmarkSample]) -> BenchmarkStatistics:
    """Aggregate valid measured samples into statistics."""
    # Filter only successful measured samples
    valid_samples = [
        s for s in samples if s.phase == SamplePhase.MEASURED and s.status == SampleStatus.SUCCESS
    ]

    stats = BenchmarkStatistics()
    stats.sample_count = len(samples)
    stats.successful_count = len(valid_samples)
    stats.failed_count = sum(
        1 for s in samples if s.status in {SampleStatus.FAILED, SampleStatus.ERROR}
    )
    stats.incomplete_count = sum(1 for s in samples if s.status == SampleStatus.INCOMPLETE)

    if not valid_samples:
        return stats

    # Decode throughput
    decode_values = [s.decode_tps for s in valid_samples if s.decode_tps is not None]
    if decode_values:
        stats.mean_decode_tps = statistics.mean(decode_values)
        stats.median_decode_tps = statistics.median(decode_values)
        stats.min_decode_tps = min(decode_values)
        stats.max_decode_tps = max(decode_values)
        if len(decode_values) >= 2:
            stats.stdev_decode_tps = statistics.stdev(decode_values)
            if stats.mean_decode_tps and stats.mean_decode_tps > 0:
                stats.cv_decode_tps = (stats.stdev_decode_tps / stats.mean_decode_tps) * 100

    # Prefill throughput
    prefill_values = [s.prefill_tps for s in valid_samples if s.prefill_tps is not None]
    if prefill_values:
        stats.mean_prefill_tps = statistics.mean(prefill_values)
        stats.median_prefill_tps = statistics.median(prefill_values)
        stats.min_prefill_tps = min(prefill_values)
        stats.max_prefill_tps = max(prefill_values)
        if len(prefill_values) >= 2:
            stats.stdev_prefill_tps = statistics.stdev(prefill_values)
            if stats.mean_prefill_tps and stats.mean_prefill_tps > 0:
                stats.cv_prefill_tps = (stats.stdev_prefill_tps / stats.mean_prefill_tps) * 100

    # TTFT
    ttft_values = [s.ttft_ms for s in valid_samples if s.ttft_ms is not None]
    if ttft_values:
        stats.mean_ttft_ms = statistics.mean(ttft_values)
        stats.median_ttft_ms = statistics.median(ttft_values)
        stats.min_ttft_ms = min(ttft_values)
        stats.max_ttft_ms = max(ttft_values)
        if len(ttft_values) >= 2:
            stats.stdev_ttft_ms = statistics.stdev(ttft_values)
            if stats.mean_ttft_ms and stats.mean_ttft_ms > 0:
                stats.cv_ttft_ms = (stats.stdev_ttft_ms / stats.mean_ttft_ms) * 100

    # End-to-end latency
    e2e_values = [s.end_to_end_ms for s in valid_samples if s.end_to_end_ms is not None]
    if e2e_values:
        stats.mean_end_to_end_s = statistics.mean(e2e_values) / 1000
        stats.median_end_to_end_s = statistics.median(e2e_values) / 1000
        stats.min_end_to_end_s = min(e2e_values) / 1000
        stats.max_end_to_end_s = max(e2e_values) / 1000
        if len(e2e_values) >= 2:
            stats.stdev_end_to_end_s = statistics.stdev(e2e_values) / 1000
            if stats.mean_end_to_end_s and stats.mean_end_to_end_s > 0:
                stats.cv_end_to_end_s = (stats.stdev_end_to_end_s / stats.mean_end_to_end_s) * 100

    # Generated tokens
    token_values = [s.generated_tokens for s in valid_samples if s.generated_tokens is not None]
    if token_values:
        stats.mean_generated_tokens = statistics.mean(token_values)
        stats.total_generated_tokens = sum(token_values)

    # Total generation duration
    gen_durations = [s.generation_ms for s in valid_samples if s.generation_ms is not None]
    if gen_durations:
        stats.total_generation_duration_s = sum(gen_durations) / 1000

    # Effective decode throughput (total tokens / total time)
    if stats.total_generated_tokens > 0 and stats.total_generation_duration_s > 0:
        stats.effective_decode_tps = (
            stats.total_generated_tokens / stats.total_generation_duration_s
        )

    return stats


def validate_timing_consistency(
    reported_tps: float | None,
    calculated_tps: float | None,
    tolerance: float = 0.05,
) -> bool:
    """Validate consistency between reported and calculated throughput.

    Returns True if both are None, or if they're within tolerance.
    """
    if reported_tps is None and calculated_tps is None:
        return True
    if reported_tps is None or calculated_tps is None:
        return False
    if reported_tps == 0 and calculated_tps == 0:
        return True
    if reported_tps == 0 or calculated_tps == 0:
        return False

    diff = abs(reported_tps - calculated_tps) / max(reported_tps, calculated_tps)
    return diff <= tolerance


def calculate_cv(values: list[float]) -> float | None:
    """Calculate coefficient of variation as percentage."""
    if len(values) < 2:
        return None
    mean_val = statistics.mean(values)
    if mean_val == 0:
        return None
    stdev_val = statistics.stdev(values)
    return (stdev_val / mean_val) * 100
