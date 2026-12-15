# Performance Benchmark Engine

## Purpose

The Performance Benchmark Engine (BENCH-002) provides a comprehensive framework for evaluating local LLM inference performance using llama.cpp server. It measures key metrics including decode throughput, prefill throughput, time-to-first-token (TTFT), and end-to-end latency with statistical aggregation across multiple repetitions.

## Architecture

### Module Structure

```
src/llm_benchkit/benchmark/
├── __init__.py          # Public exports
├── models.py            # Configuration and result data models
├── client.py            # HTTP/SSE inference client
├── runner.py            # Orchestration and lifecycle integration
├── performance.py       # Performance suite execution logic
├── statistics.py        # Statistical aggregation functions
└── evidence.py          # Evidence persistence and reporting
```

### Core Components

**BenchmarkConfig** (`models.py`)
- Pydantic v2 model for benchmark configuration
- Validation for prompt, repetitions, tokens, sampling parameters
- Mode-based defaults (quick/standard/full)

**LlamaCppClient** (`client.py`)
- Native llama.cpp `/completion` endpoint with SSE streaming
- `/tokenize` and `/props` endpoint support
- Robust error handling (timeouts, malformed JSON, connection failures)

**PerformanceSuite** (`performance.py`)
- First-request measurement (cold start)
- Warmup runs (cache population, JIT)
- Measured repetitions with statistical validity

**Statistics** (`statistics.py`)
- Mean, median, min, max, standard deviation
- Coefficient of variation (CV%)
- Effective throughput (total tokens / total time)

**BenchmarkRunner** (`runner.py`)
- Integrates with LlamaCppRuntime lifecycle
- Context capacity validation
- Evidence persistence at each phase

**BenchmarkEvidenceManager** (`evidence.py`)
- Atomic writes with temporary files
- Per-run directories with timestamps
- JSON and Markdown report generation

## Configuration

### Benchmark Section (YAML)

```yaml
benchmark:
  suite: performance          # Only supported suite
  mode: standard              # quick | standard | full
  
  warmup_runs: 1              # Number of warmup runs
  repetitions: 3              # Number of measured repetitions
  
  prompt: "Your prompt here"  # Inference prompt (required)
  max_tokens: 1024            # Maximum tokens to generate
  
  # Sampling parameters
  temperature: 0.2
  top_p: 0.95
  top_k: 20
  repeat_penalty: 1.0
  seed: 42
  
  cache_prompt: false         # Cache prompt for repeated requests
  ignore_eos: true            # Ignore EOS for fixed budget
  
  request_timeout: 600.0      # Overall request deadline (seconds)
```

### Mode Defaults

| Mode | Warmup | Repetitions | Max Tokens |
|------|--------|-------------|------------|
| quick | 1 | 2 | 256 |
| standard | 1 | 3 | 1024 |
| full | 1 | 5 | 2048 |

### Configuration Precedence

1. **CLI overrides** (highest) - `--mode`, `--repetitions`, `--warmup`, `--max-tokens`
2. **Explicit YAML values** - Non-default values in benchmark section
3. **Mode defaults** - Based on selected `--mode` or YAML `mode`
4. **Common defaults** - Built-in fallback values

Example:
```bash
# YAML has mode=standard, repetitions=3
# CLI override changes only repetitions
llm-benchkit benchmark run -c config.yaml --repetitions 5
# Result: mode=standard, repetitions=5 (from CLI)
```

## CLI Commands

### Top-Level Shortcuts

```bash
llm-benchkit plan --config CONFIG.yaml [OPTIONS]
llm-benchkit run --config CONFIG.yaml [OPTIONS]
```

Equivalent to `benchmark plan` and `benchmark run` but accessible at top level.

### benchmark plan

Display execution plan without starting runtime.

```bash
llm-benchkit benchmark plan --config CONFIG.yaml [OPTIONS]
```

Options:
- `--suite SUITE` - Benchmark suite (default: performance)
- `--mode MODE` - Preset mode: quick, standard, full
- `--repetitions N` - Measured repetitions override
- `--warmup N` - Warmup runs override
- `--max-tokens N` - Max tokens override
- `--fingerprint` - Enable binary/model fingerprinting
- `--json` - Machine-readable JSON output

### benchmark run

Execute complete benchmark lifecycle.

```bash
llm-benchkit benchmark run --config CONFIG.yaml [OPTIONS]
```

Same options as `plan`. Starts runtime, validates context, runs benchmark, persists evidence.

## Execution Flow

```
1. Load & validate configuration
2. Apply mode defaults with precedence
3. Create evidence directory (timestamped)
4. Persist initial configuration & environment
5. Start runtime (LlamaCppRuntime)
6. Wait for readiness via /health
7. Collect runtime metadata (/props, /v1/models)
8. Validate context capacity (prompt + max_tokens <= n_ctx)
9. Create LlamaCppClient
10. Execute first-request measurement
11. Execute warmup runs
12. Execute measured repetitions
13. Aggregate statistics
14. Stop runtime gracefully
15. Persist all evidence & generate reports
```

## Evidence Persistence

Each benchmark run creates a unique directory:

```
results/benchmarks/{timestamp}-{run_id}/
├── configuration.json      # Full effective configuration
├── fingerprints.json       # Binary/model SHA256 (if enabled)
├── environment.json        # Reproducibility metadata
├── runtime-reference.json  # Runtime lifecycle result
├── samples.json            # All raw samples
├── statistics.json         # Aggregated statistics
├── benchmark.json          # Complete benchmark result
├── report.md               # Human-readable report
└── requests/               # Individual request/response pairs
    ├── first_request-000.json
    ├── warmup-001.json
    └── measured-001.json
```

## Output Metrics

### Per-Sample Metrics
- **prefill_tps** - Prompt processing throughput (tokens/sec)
- **decode_tps** - Token generation throughput (tokens/sec) — calculated client-side as `generated_tokens / decode_time`
- **native_decode_tps** - Token generation throughput (tokens/sec) — native `predicted_per_second` from llama.cpp timings
- **ttft_ms** - Time to first token (milliseconds)
- **end_to_end_ms** - Total request latency (milliseconds)
- **generated_tokens** - Actual tokens generated
- **stop_reason** - length, eos, stop, etc.
- **cache_hit_rate** - Prompt cache utilization (if available)

### Native vs Calculated Decode Throughput

Two decode throughput metrics are reported:

| Metric | Source | Formula | Use Case |
|--------|--------|---------|----------|
| `decode_tps` | Client-calculated | `generated_tokens / decode_duration` | End-to-end measurement including network/client overhead |
| `native_decode_tps` | llama.cpp `predicted_per_second` | Internal llama.cpp timing | Pure model inference speed, excludes client overhead |

**Key difference**: `native_decode_tps` comes from llama.cpp's internal `predicted_per_second` field (based on `t_predicted_n` and `t_predicted_ms` in `llama_server_timings`), while `decode_tps` is calculated client-side using wall-clock time between first and last token. The native metric typically reports slightly higher values as it excludes HTTP framing, JSON parsing, and network latency.

### Aggregated Statistics (measured phase only)
- **Mean/Median/Min/Max** for each metric (including native decode)
- **Standard deviation** and **CV%** (coefficient of variation)
- **Effective decode throughput** - Total tokens / Total time (across all measured runs)
- **Sample counts** - Total, successful, failed, incomplete

## Error Handling

### Benchmark Statuses
- **SUCCESS** - All phases completed
- **RUNTIME_FAILED** - Runtime lifecycle failed
- **INFERENCE_FAILED** - Inference request failed
- **MEASUREMENT_FAILED** - Measurement/statistics error
- **INTERRUPTED** - Controller cancelled (SIGINT)
- **EVIDENCE_FAILED** - Evidence persistence failed

### Client-Side Errors
- Connection failures → `InferenceResult(success=False, error=...)`
- Read timeouts → Captured per-request
- Malformed JSON in stream → Logged, parsing continues
- Missing timing fields → `native_timings=None`, client-side fallback

## Testing

### Unit Tests
- `tests/test_benchmark_config.py` - Configuration validation, mode defaults, precedence
- `tests/test_benchmark_client.py` - SSE parsing, completion, tokenize, error scenarios
- `tests/test_benchmark_statistics.py` - Aggregation, CV, timing consistency
- `tests/test_benchmark_runner.py` - Integration with fake server (planned)
- `tests/test_benchmark_cli.py` - CLI plan/run commands (planned)

### Fake Server Scenarios
- `completion_success` - Normal streaming with timings
- `completion_error` - HTTP 500
- `completion_malformed_json` - Invalid JSON in stream
- `completion_incomplete_stream` - Dropped connection
- `completion_early_eos` - Stops before n_predict
- `completion_missing_timings` - No timing fields
- `completion_context_exceeded` - HTTP 400 context error

## Known Limitations

1. **Single-suite support** - Only `performance` suite implemented
2. **No model download** - Requires local model file
3. **No LARM integration** - Future BENCH-010
4. **Linux-focused** - Process group cleanup uses POSIX signals
5. **No GPU metrics** - Future BENCH-003 (NVML integration)

## Related Tasks

- **BENCH-000** - Project foundation (Python, CLI, docs)
- **BENCH-001** - Runtime lifecycle (LlamaCppRuntime, process groups)
- **BENCH-002** - Performance benchmark engine (this feature)
- **BENCH-003** - Hardware monitoring (CPU/GPU/power)
- **BENCH-004** - Configuration matrix (parameter sweeps)
- **BENCH-005** - Results storage & reporting (SQLite, comparisons)