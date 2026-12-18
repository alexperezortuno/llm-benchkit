"""Benchmark configuration and result models."""

import platform
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError


class BenchmarkSuite(StrEnum):
    """Supported benchmark suites."""

    PERFORMANCE = "performance"
    CONTEXT = "context"


class BenchmarkMode(StrEnum):
    """Preset benchmark modes."""

    QUICK = "quick"
    STANDARD = "standard"
    FULL = "full"


class SamplePhase(StrEnum):
    """Benchmark sample phase."""

    FIRST_REQUEST = "first_request"
    WARMUP = "warmup"
    MEASURED = "measured"


class SampleStatus(StrEnum):
    """Sample execution status."""

    SUCCESS = "success"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    TIMEOUT = "timeout"
    ERROR = "error"


class BenchmarkStatus(StrEnum):
    """Overall benchmark execution status."""

    SUCCESS = "SUCCESS"
    RUNTIME_FAILED = "RUNTIME_FAILED"
    INFERENCE_FAILED = "INFERENCE_FAILED"
    MEASUREMENT_FAILED = "MEASUREMENT_FAILED"
    INTERRUPTED = "INTERRUPTED"
    EVIDENCE_FAILED = "EVIDENCE_FAILED"


class BenchmarkConfig(BaseModel):
    """Benchmark configuration section."""

    suite: BenchmarkSuite = Field(
        default=BenchmarkSuite.PERFORMANCE, description="Benchmark suite to run"
    )
    mode: BenchmarkMode = Field(default=BenchmarkMode.STANDARD, description="Preset mode")

    warmup_runs: int = Field(default=1, ge=0, description="Number of warmup runs")
    repetitions: int = Field(default=3, gt=0, description="Number of measured repetitions")

    prompt: str = Field(default="", min_length=1, description="Inference prompt")
    max_tokens: int = Field(default=1024, gt=0, description="Maximum tokens to generate")

    temperature: float = Field(default=0.2, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(default=0.95, gt=0.0, le=1.0, description="Top-p sampling")
    top_k: int = Field(default=20, ge=0, description="Top-k sampling")
    repeat_penalty: float = Field(default=1.0, ge=0.0, description="Repeat penalty")
    seed: int = Field(default=42, ge=0, description="Random seed")

    cache_prompt: bool = Field(default=False, description="Cache prompt for repeated requests")
    ignore_eos: bool = Field(default=True, description="Ignore EOS token for fixed budget")

    context: Any = Field(
        default=None,
        description="Context benchmark section (BENCH-006); optional dict",
    )

    request_timeout: float = Field(
        default=600.0, gt=0, description="Overall request deadline in seconds"
    )

    model_config = {"extra": "forbid"}

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        if not v or not v.strip():
            raise PydanticCustomError("empty_prompt", "Prompt cannot be empty", {})
        return v

    @model_validator(mode="after")
    def validate_generation_budget(self) -> "BenchmarkConfig":
        if self.max_tokens <= 0:
            raise PydanticCustomError("invalid_max_tokens", "max_tokens must be positive", {})
        return self


class BenchmarkConfigWithDefaults(BenchmarkConfig):
    """Benchmark configuration with mode-based defaults applied."""

    pass


MODE_DEFAULTS = {
    BenchmarkMode.QUICK: {
        "warmup_runs": 1,
        "repetitions": 2,
        "max_tokens": 256,
    },
    BenchmarkMode.STANDARD: {
        "warmup_runs": 1,
        "repetitions": 3,
        "max_tokens": 1024,
    },
    BenchmarkMode.FULL: {
        "warmup_runs": 1,
        "repetitions": 5,
        "max_tokens": 2048,
    },
}

COMMON_DEFAULTS = {
    "temperature": 0.2,
    "top_p": 0.95,
    "top_k": 20,
    "repeat_penalty": 1.0,
    "seed": 42,
    "cache_prompt": False,
    "ignore_eos": True,
    "request_timeout": 600.0,
}


def apply_mode_defaults(
    config: BenchmarkConfig, cli_overrides: dict[str, Any] | None = None
) -> BenchmarkConfigWithDefaults:
    """Apply mode defaults with deterministic precedence.

    Precedence (highest to lowest):
    1. CLI overrides (explicit)
    2. Explicit YAML benchmark values (non-default)
    3. Selected mode defaults
    4. Built-in common defaults
    """
    cli_overrides = cli_overrides or {}

    # Determine effective mode (CLI override takes precedence over YAML)
    effective_mode = cli_overrides.get("mode", config.mode)

    # Start with common defaults
    result = {**COMMON_DEFAULTS}

    # Apply mode defaults for effective mode
    if effective_mode in MODE_DEFAULTS:
        result.update(MODE_DEFAULTS[effective_mode])

    # Set the mode
    result["mode"] = effective_mode

    # Apply explicit YAML values (non-None AND different from Pydantic defaults)
    config_dict = config.model_dump()
    default_config = BenchmarkConfig(prompt="placeholder")  # Get Pydantic defaults
    default_dict = default_config.model_dump()
    for key, value in config_dict.items():
        if key in {"suite", "mode"}:
            continue
        if value is not None and value != default_dict.get(key):
            result[key] = value

    # Apply CLI overrides (highest precedence)
    for key, value in cli_overrides.items():
        if value is not None:
            result[key] = value

    return BenchmarkConfigWithDefaults(**result)


@dataclass
class NativeTimings:
    """Native llama.cpp timing fields."""

    prompt_n: int | None = None
    prompt_ms: float | None = None
    prompt_per_second: float | None = None
    predicted_n: int | None = None
    predicted_ms: float | None = None
    predicted_per_second: float | None = None

    # Cache-related fields
    cache_hit: bool | None = None
    cache_miss: bool | None = None

    # Additional fields
    stop_reason: str | None = None
    truncated: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class BenchmarkSample:
    """Single benchmark measurement sample."""

    sample_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    phase: SamplePhase = SamplePhase.MEASURED
    sequence: int = 0

    status: SampleStatus = SampleStatus.SUCCESS

    request_started_at: str | None = None
    request_completed_at: str | None = None

    prompt_tokens: int | None = None
    generated_tokens: int | None = None
    requested_generation_tokens: int | None = None

    prompt_processing_ms: float | None = None
    generation_ms: float | None = None

    prefill_tps: float | None = None
    decode_tps: float | None = None

    # Native decode throughput from llama.cpp (uses predicted_n - 1 intervals)
    native_decode_tps: float | None = None

    ttft_ms: float | None = None
    end_to_end_ms: float | None = None

    stop_reason: str | None = None
    cache_information: dict[str, Any] | None = None

    error: str | None = None

    request_path: str | None = None
    response_path: str | None = None

    # Native timing fields
    native_timings: NativeTimings | None = None

    # Raw SSE events for response persistence
    raw_events: list = field(default_factory=list)

    # Monotonic timestamps for duration calculations (not serialized)
    _request_start_mono: float | None = field(default=None, repr=False)
    _request_end_mono: float | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        data["status"] = self.status.value
        if self.native_timings:
            data["native_timings"] = self.native_timings.to_dict()
        # Exclude raw_events from JSON serialization (stored separately)
        data.pop("raw_events", None)
        return data


@dataclass
class BenchmarkStatistics:
    """Statistical aggregation of measured samples."""

    sample_count: int = 0
    successful_count: int = 0
    failed_count: int = 0
    incomplete_count: int = 0

    # Decode throughput (tokens/second) - calculated (tokens / generation_ms)
    mean_decode_tps: float | None = None
    median_decode_tps: float | None = None
    min_decode_tps: float | None = None
    max_decode_tps: float | None = None
    stdev_decode_tps: float | None = None
    cv_decode_tps: float | None = None
    effective_decode_tps: float | None = None

    # Native decode throughput (tokens/second) - from llama.cpp predicted_per_second
    # Note: llama.cpp uses (predicted_n - 1) / predicted_ms for native decode throughput
    mean_native_decode_tps: float | None = None
    median_native_decode_tps: float | None = None
    min_native_decode_tps: float | None = None
    max_native_decode_tps: float | None = None
    stdev_native_decode_tps: float | None = None
    cv_native_decode_tps: float | None = None

    # Prefill throughput
    mean_prefill_tps: float | None = None
    median_prefill_tps: float | None = None
    min_prefill_tps: float | None = None
    max_prefill_tps: float | None = None
    stdev_prefill_tps: float | None = None
    cv_prefill_tps: float | None = None

    # TTFT (ms)
    mean_ttft_ms: float | None = None
    median_ttft_ms: float | None = None
    min_ttft_ms: float | None = None
    max_ttft_ms: float | None = None
    stdev_ttft_ms: float | None = None
    cv_ttft_ms: float | None = None

    # End-to-end latency (seconds)
    mean_end_to_end_s: float | None = None
    median_end_to_end_s: float | None = None
    min_end_to_end_s: float | None = None
    max_end_to_end_s: float | None = None
    stdev_end_to_end_s: float | None = None
    cv_end_to_end_s: float | None = None

    # Generation tokens
    mean_generated_tokens: float | None = None
    total_generated_tokens: int = 0
    total_generation_duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return dict(asdict(self).items())


@dataclass
class BenchmarkResult:
    """Complete benchmark execution result."""

    schema_version: str = "1.0"
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    suite: BenchmarkSuite = BenchmarkSuite.PERFORMANCE
    mode: BenchmarkMode = BenchmarkMode.STANDARD

    status: BenchmarkStatus = BenchmarkStatus.SUCCESS
    runtime_status: str | None = None
    runtime_run_id: str | None = None

    model: str = ""
    runtime_version: str | None = None

    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: str | None = None
    duration_seconds: float | None = None

    startup_seconds: float | None = None
    shutdown_seconds: float | None = None

    first_request: BenchmarkSample | None = None
    warmup_samples: list[BenchmarkSample] = field(default_factory=list)
    measured_samples: list[BenchmarkSample] = field(default_factory=list)

    statistics: BenchmarkStatistics | None = None

    cleanup_verification: dict[str, Any] | None = None
    evidence_paths: dict[str, str] = field(default_factory=dict)

    error: str | None = None

    # Reproducibility metadata
    reproducibility: dict[str, Any] | None = None

    # Monitoring (BENCH-003)
    monitoring_summary: Any | None = None
    monitoring_evidence_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["suite"] = self.suite.value
        data["mode"] = self.mode.value
        data["status"] = self.status.value
        if self.first_request:
            data["first_request"] = self.first_request.to_dict()
        data["warmup_samples"] = [s.to_dict() for s in self.warmup_samples]
        data["measured_samples"] = [s.to_dict() for s in self.measured_samples]
        if self.statistics:
            data["statistics"] = self.statistics.to_dict()
        if self.monitoring_summary:
            data["monitoring_summary"] = self.monitoring_summary.to_dict()
        if self.monitoring_evidence_paths:
            data["monitoring_evidence_paths"] = self.monitoring_evidence_paths
        return data


@dataclass
class ReproducibilityInput:
    """Input for collecting reproducibility metadata."""

    config_path: Path
    benchmark_config: BenchmarkConfigWithDefaults
    runtime_config: Any
    model_config: Any
    runtime_binary: str
    model_path: str


def collect_reproducibility_metadata(
    inp: ReproducibilityInput,
) -> dict[str, Any]:
    """Collect reproducibility metadata for benchmark run."""
    import hashlib

    # Prompt SHA-256
    prompt_sha256 = hashlib.sha256(inp.benchmark_config.prompt.encode()).hexdigest()

    # Model file info
    model_file = Path(inp.model_path)
    model_stat = model_file.stat() if model_file.exists() else None

    shards = []
    if "-00001-of-" in model_file.name:
        import re

        match = re.search(r"-00001-of-(\d+)", model_file.name)
        if match:
            shard_count = int(match.group(1))
            stem = model_file.name.replace("-00001-of-", "-{shard:05d}-of-")
            for i in range(1, shard_count + 1):
                shard_name = stem.format(shard=i)
                shard_path = model_file.parent / shard_name
                if shard_path.exists():
                    stat = shard_path.stat()
                    shards.append(
                        {
                            "name": shard_name,
                            "path": str(shard_path),
                            "size_bytes": stat.st_size,
                            "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        }
                    )

    return {
        "benchmark_schema_version": "1.0",
        "benchmark_suite_version": "1.0",
        "run_id": "",  # Filled in later
        "runtime_version": "",  # Filled in later
        "runtime_binary": inp.runtime_binary,
        "runtime_binary_sha256": None,  # Optional
        "effective_runtime_args": [],  # Filled in later
        "model": {
            "name": inp.model_config.name,
            "path": inp.model_path,
            "size_bytes": model_stat.st_size if model_stat else None,
            "mtime": datetime.fromtimestamp(model_stat.st_mtime).isoformat()
            if model_stat
            else None,
            "shards": shards,
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
        },
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "benchmark_mode": inp.benchmark_config.mode.value,
        "effective_benchmark_config": inp.benchmark_config.model_dump(mode="json"),
        "prompt": inp.benchmark_config.prompt,
        "prompt_sha256": prompt_sha256,
        "sampling_parameters": {
            "temperature": inp.benchmark_config.temperature,
            "top_p": inp.benchmark_config.top_p,
            "top_k": inp.benchmark_config.top_k,
            "repeat_penalty": inp.benchmark_config.repeat_penalty,
            "seed": inp.benchmark_config.seed,
        },
        "started_at": datetime.now().isoformat(),
        "completed_at": None,
    }


def fingerprint_file(path: Path) -> str:
    """Compute SHA-256 of a file using streaming read."""
    import hashlib

    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def fingerprint_runtime_binary(binary_path: str) -> str | None:
    """Fingerprint the runtime binary."""
    try:
        return fingerprint_file(Path(binary_path))
    except Exception:
        return None


def fingerprint_model_shards(model_path: str) -> dict[str, str]:
    """Fingerprint all model shards."""
    import re

    model_file = Path(model_path)
    result = {}

    if "-00001-of-" in model_file.name:
        match = re.search(r"-00001-of-(\d+)", model_file.name)
        if match:
            shard_count = int(match.group(1))
            stem = model_file.name.replace("-00001-of-", "-{shard:05d}-of-")
            for i in range(1, shard_count + 1):
                shard_name = stem.format(shard=i)
                shard_path = model_file.parent / shard_name
                if shard_path.exists():
                    try:
                        result[shard_name] = fingerprint_file(shard_path)
                    except Exception:
                        result[shard_name] = "error"
    else:
        # Single file
        try:
            result[model_file.name] = fingerprint_file(model_file)
        except Exception:
            result[model_file.name] = "error"

    return result
