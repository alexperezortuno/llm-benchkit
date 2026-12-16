"""Tests for benchmark statistics aggregation."""

import pytest

from llm_benchkit.benchmark import (
    BenchmarkSample,
    SamplePhase,
    SampleStatus,
    aggregate_samples,
    calculate_cv,
    validate_timing_consistency,
)


def create_sample(
    decode_tps: float | None = None,
    prefill_tps: float | None = None,
    ttft_ms: float | None = None,
    end_to_end_ms: float | None = None,
    generated_tokens: int | None = None,
    generation_ms: float | None = None,
    phase: SamplePhase = SamplePhase.MEASURED,
    status: SampleStatus = SampleStatus.SUCCESS,
) -> BenchmarkSample:
    """Create a test sample."""
    return BenchmarkSample(
        phase=phase,
        sequence=1,
        status=status,
        decode_tps=decode_tps,
        prefill_tps=prefill_tps,
        ttft_ms=ttft_ms,
        end_to_end_ms=end_to_end_ms,
        generated_tokens=generated_tokens,
        generation_ms=generation_ms,
    )


class TestAggregateSamples:
    """Tests for aggregate_samples function."""

    def test_empty_samples(self) -> None:
        """Test aggregation with no samples."""
        stats = aggregate_samples([])
        assert stats.sample_count == 0
        assert stats.successful_count == 0
        assert stats.failed_count == 0
        assert stats.incomplete_count == 0
        assert stats.mean_decode_tps is None

    def test_only_failed_samples(self) -> None:
        """Test aggregation with only failed samples."""
        samples = [
            create_sample(status=SampleStatus.FAILED),
            create_sample(status=SampleStatus.ERROR),
        ]
        stats = aggregate_samples(samples)
        assert stats.sample_count == 2
        assert stats.successful_count == 0
        assert stats.failed_count == 2
        assert stats.mean_decode_tps is None

    def test_single_successful_sample(self) -> None:
        """Test aggregation with single successful sample."""
        samples = [create_sample(decode_tps=40.0, prefill_tps=60.0, ttft_ms=50.0)]
        stats = aggregate_samples(samples)

        assert stats.sample_count == 1
        assert stats.successful_count == 1
        assert stats.mean_decode_tps == 40.0
        assert stats.median_decode_tps == 40.0
        assert stats.min_decode_tps == 40.0
        assert stats.max_decode_tps == 40.0
        assert stats.stdev_decode_tps is None  # Need at least 2 samples
        assert stats.cv_decode_tps is None  # Need at least 2 samples

        assert stats.mean_prefill_tps == 60.0
        assert stats.mean_ttft_ms == 50.0

    def test_multiple_samples(self) -> None:
        """Test aggregation with multiple samples."""
        samples = [
            create_sample(decode_tps=40.0, prefill_tps=60.0, ttft_ms=50.0, end_to_end_ms=1000),
            create_sample(decode_tps=42.0, prefill_tps=62.0, ttft_ms=48.0, end_to_end_ms=950),
            create_sample(decode_tps=38.0, prefill_tps=58.0, ttft_ms=52.0, end_to_end_ms=1050),
        ]
        stats = aggregate_samples(samples)

        assert stats.sample_count == 3
        assert stats.successful_count == 3
        assert stats.mean_decode_tps == pytest.approx(40.0, rel=0.01)
        assert stats.median_decode_tps == 40.0
        assert stats.min_decode_tps == 38.0
        assert stats.max_decode_tps == 42.0
        assert stats.stdev_decode_tps is not None
        assert stats.stdev_decode_tps > 0
        assert stats.cv_decode_tps is not None
        assert stats.cv_decode_tps > 0

    def test_excludes_first_request_and_warmup(self) -> None:
        """Test that first_request and warmup samples are excluded."""
        samples = [
            create_sample(decode_tps=30.0, phase=SamplePhase.FIRST_REQUEST),
            create_sample(decode_tps=35.0, phase=SamplePhase.WARMUP),
            create_sample(decode_tps=40.0, phase=SamplePhase.MEASURED),
            create_sample(decode_tps=42.0, phase=SamplePhase.MEASURED),
        ]
        stats = aggregate_samples(samples)

        assert stats.sample_count == 4
        assert stats.successful_count == 2  # Only measured phase
        assert stats.mean_decode_tps == 41.0  # Mean of 40 and 42

    def test_incomplete_samples_excluded_from_stats(self) -> None:
        """Test that incomplete samples are excluded from statistics."""
        samples = [
            create_sample(decode_tps=40.0, status=SampleStatus.SUCCESS),
            create_sample(decode_tps=42.0, status=SampleStatus.INCOMPLETE),
            create_sample(decode_tps=38.0, status=SampleStatus.SUCCESS),
        ]
        stats = aggregate_samples(samples)

        assert stats.sample_count == 3
        assert stats.successful_count == 2
        assert stats.incomplete_count == 1
        assert stats.mean_decode_tps == 39.0  # Mean of 40 and 38

    def test_failed_samples_excluded_from_stats(self) -> None:
        """Test that failed samples are excluded from statistics."""
        samples = [
            create_sample(decode_tps=40.0, status=SampleStatus.SUCCESS),
            create_sample(decode_tps=42.0, status=SampleStatus.FAILED),
            create_sample(decode_tps=38.0, status=SampleStatus.SUCCESS),
        ]
        stats = aggregate_samples(samples)

        assert stats.sample_count == 3
        assert stats.successful_count == 2
        assert stats.failed_count == 1
        assert stats.mean_decode_tps == 39.0

    def test_effective_decode_tps_calculation(self) -> None:
        """Test effective decode throughput calculation."""
        samples = [
            create_sample(generated_tokens=100, generation_ms=2000, decode_tps=50.0),
            create_sample(generated_tokens=100, generation_ms=2500, decode_tps=40.0),
            create_sample(generated_tokens=100, generation_ms=3000, decode_tps=33.33),
        ]
        stats = aggregate_samples(samples)

        # Effective = total tokens / total time = 300 / 7.5 = 40.0
        assert stats.total_generated_tokens == 300
        assert stats.total_generation_duration_s == pytest.approx(7.5, rel=0.01)
        assert stats.effective_decode_tps == pytest.approx(40.0, rel=0.01)

        # Mean of individual throughputs = (50 + 40 + 33.33) / 3 = 41.11
        assert stats.mean_decode_tps == pytest.approx(41.11, rel=0.01)

        # They should be different
        assert stats.effective_decode_tps != stats.mean_decode_tps

    def test_effective_decode_tps_zero_duration(self) -> None:
        """Test effective decode tps with zero duration."""
        samples = [
            create_sample(generated_tokens=100, generation_ms=0, decode_tps=50.0),
        ]
        stats = aggregate_samples(samples)

        assert stats.effective_decode_tps is None

    def test_effective_decode_tps_zero_tokens(self) -> None:
        """Test effective decode tps with zero tokens."""
        samples = [
            create_sample(generated_tokens=0, generation_ms=2000, decode_tps=0.0),
        ]
        stats = aggregate_samples(samples)

        assert stats.effective_decode_tps is None

    def test_prefill_statistics(self) -> None:
        """Test prefill throughput statistics."""
        samples = [
            create_sample(prefill_tps=60.0),
            create_sample(prefill_tps=62.0),
            create_sample(prefill_tps=58.0),
        ]
        stats = aggregate_samples(samples)

        assert stats.mean_prefill_tps == 60.0
        assert stats.median_prefill_tps == 60.0
        assert stats.min_prefill_tps == 58.0
        assert stats.max_prefill_tps == 62.0
        assert stats.stdev_prefill_tps is not None

    def test_ttft_statistics(self) -> None:
        """Test TTFT statistics."""
        samples = [
            create_sample(ttft_ms=50.0),
            create_sample(ttft_ms=48.0),
            create_sample(ttft_ms=52.0),
        ]
        stats = aggregate_samples(samples)

        assert stats.mean_ttft_ms == 50.0
        assert stats.median_ttft_ms == 50.0
        assert stats.min_ttft_ms == 48.0
        assert stats.max_ttft_ms == 52.0
        assert stats.stdev_ttft_ms is not None

    def test_end_to_end_statistics(self) -> None:
        """Test end-to-end latency statistics."""
        samples = [
            create_sample(end_to_end_ms=1000),
            create_sample(end_to_end_ms=950),
            create_sample(end_to_end_ms=1050),
        ]
        stats = aggregate_samples(samples)

        assert stats.mean_end_to_end_s == 1.0
        assert stats.median_end_to_end_s == 1.0  # Median of [950, 1000, 1050] is 1000
        assert stats.min_end_to_end_s == 0.95
        assert stats.max_end_to_end_s == 1.05
        assert stats.stdev_end_to_end_s is not None

    def test_generated_tokens_statistics(self) -> None:
        """Test generated tokens statistics."""
        samples = [
            create_sample(generated_tokens=100),
            create_sample(generated_tokens=100),
            create_sample(generated_tokens=95),
        ]
        stats = aggregate_samples(samples)

        assert stats.mean_generated_tokens == pytest.approx(98.33, rel=0.01)
        assert stats.total_generated_tokens == 295


class TestCalculateCV:
    """Tests for calculate_cv function."""

    def test_two_samples(self) -> None:
        """Test CV with two samples."""
        cv = calculate_cv([10.0, 20.0])
        # mean = 15, stdev = 7.07, cv = 47.14%
        assert cv == pytest.approx(47.14, rel=0.01)

    def test_single_sample(self) -> None:
        """Test CV with single sample returns None."""
        cv = calculate_cv([10.0])
        assert cv is None

    def test_empty_list(self) -> None:
        """Test CV with empty list returns None."""
        cv = calculate_cv([])
        assert cv is None

    def test_zero_mean(self) -> None:
        """Test CV with zero mean returns None."""
        cv = calculate_cv([0.0, 0.0, 0.0])
        assert cv is None

    def test_identical_values(self) -> None:
        """Test CV with identical values is 0."""
        cv = calculate_cv([10.0, 10.0, 10.0])
        assert cv == 0.0


class TestValidateTimingConsistency:
    """Tests for validate_timing_consistency function."""

    def test_both_none(self) -> None:
        """Test both values None returns True."""
        assert validate_timing_consistency(None, None) is True

    def test_one_none(self) -> None:
        """Test one value None returns False."""
        assert validate_timing_consistency(10.0, None) is False
        assert validate_timing_consistency(None, 10.0) is False

    def test_both_zero(self) -> None:
        """Test both zero returns True."""
        assert validate_timing_consistency(0.0, 0.0) is True

    def test_one_zero(self) -> None:
        """Test one zero returns False."""
        assert validate_timing_consistency(0.0, 10.0) is False
        assert validate_timing_consistency(10.0, 0.0) is False

    def test_within_tolerance(self) -> None:
        """Test values within tolerance."""
        assert validate_timing_consistency(100.0, 102.0) is True  # 2% diff
        assert validate_timing_consistency(100.0, 98.0) is True  # 2% diff

    def test_outside_tolerance(self) -> None:
        """Test values outside tolerance."""
        assert validate_timing_consistency(100.0, 110.0) is False  # 10% diff
        assert validate_timing_consistency(100.0, 90.0) is False  # 10% diff

    def test_custom_tolerance(self) -> None:
        """Test custom tolerance."""
        assert validate_timing_consistency(100.0, 110.0, tolerance=0.15) is True  # 10% < 15%
        assert validate_timing_consistency(100.0, 120.0, tolerance=0.15) is False  # 20% > 15%


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
