"""Statistical aggregation functions for benchmark results."""

import statistics

from llm_benchkit.benchmark.models import (
    BenchmarkSample,
    BenchmarkStatistics,
    SamplePhase,
    SampleStatus,
)

MIN_SAMPLES_FOR_STDEV = 2


def _compute_basic_stats(values: list[float]) -> dict[str, float]:
    """Compute basic statistics for a list of values."""
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _compute_extended_stats(values: list[float]) -> dict[str, float | None]:
    """Compute extended statistics including stdev and CV."""
    basic = _compute_basic_stats(values)
    result = dict(basic)
    if len(values) >= MIN_SAMPLES_FOR_STDEV:
        stdev = statistics.stdev(values)
        result["stdev"] = stdev
        if basic["mean"] and basic["mean"] > 0:
            result["cv"] = (stdev / basic["mean"]) * 100
        else:
            result["cv"] = None
    else:
        result["stdev"] = None
        result["cv"] = None
    return result


def _set_throughput_stats(
    stats: BenchmarkStatistics,
    prefix: str,
    values: list[float],
) -> None:
    """Set throughput statistics on stats object."""
    if not values:
        return
    ext = _compute_extended_stats(values)
    setattr(stats, f"mean_{prefix}_tps", ext["mean"])
    setattr(stats, f"median_{prefix}_tps", ext["median"])
    setattr(stats, f"min_{prefix}_tps", ext["min"])
    setattr(stats, f"max_{prefix}_tps", ext["max"])
    setattr(stats, f"stdev_{prefix}_tps", ext["stdev"])
    setattr(stats, f"cv_{prefix}_tps", ext["cv"])


def _set_latency_stats(
    stats: BenchmarkStatistics,
    prefix: str,
    values: list[float],
    unit_ms: bool = True,
) -> None:
    """Set latency statistics on stats object."""
    if not values:
        return
    ext = _compute_extended_stats(values)
    suffix = "_ms" if unit_ms else "_s"
    divisor = 1 if unit_ms else 1000
    setattr(stats, f"mean_{prefix}{suffix}", ext["mean"] / divisor)
    setattr(stats, f"median_{prefix}{suffix}", ext["median"] / divisor)
    setattr(stats, f"min_{prefix}{suffix}", ext["min"] / divisor)
    setattr(stats, f"max_{prefix}{suffix}", ext["max"] / divisor)
    setattr(stats, f"stdev_{prefix}{suffix}", ext["stdev"] / divisor if ext["stdev"] else None)
    setattr(stats, f"cv_{prefix}{suffix}", ext["cv"])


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

    # Decode throughput (calculated: tokens / generation_ms)
    decode_values = [s.decode_tps for s in valid_samples if s.decode_tps is not None]
    _set_throughput_stats(stats, "decode", decode_values)

    # Native decode throughput (from llama.cpp: (predicted_n - 1) / predicted_ms)
    native_decode_values = [
        s.native_decode_tps for s in valid_samples if s.native_decode_tps is not None
    ]
    _set_throughput_stats(stats, "native_decode", native_decode_values)

    # Prefill throughput
    prefill_values = [s.prefill_tps for s in valid_samples if s.prefill_tps is not None]
    _set_throughput_stats(stats, "prefill", prefill_values)

    # TTFT
    ttft_values = [s.ttft_ms for s in valid_samples if s.ttft_ms is not None]
    _set_latency_stats(stats, "ttft", ttft_values, unit_ms=True)

    # End-to-end latency
    e2e_values = [s.end_to_end_ms for s in valid_samples if s.end_to_end_ms is not None]
    _set_latency_stats(stats, "end_to_end", e2e_values, unit_ms=False)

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
    if len(values) < MIN_SAMPLES_FOR_STDEV:
        return None
    mean_val = statistics.mean(values)
    if mean_val == 0:
        return None
    stdev_val = statistics.stdev(values)
    return (stdev_val / mean_val) * 100
