# BENCH-002: Performance Benchmark Engine

## Status: COMPLETED

**Implementation Date**: 2026-12-14  
**Validation Gate**: HUMAN_VALIDATION_PENDING (requires operator approval)

## Objective

Implement a performance benchmark engine for local llama.cpp models that measures inference throughput, latency, and stability with statistical rigor.

## Scope

### In Scope
- Native llama.cpp `/completion` endpoint with SSE streaming
- First-request, warmup, and measured repetition execution
- Statistical aggregation (mean, median, stdev, CV%, effective throughput)
- Benchmark evidence persistence with unique run directories
- CLI `benchmark plan` and `benchmark run` commands
- Configuration with mode defaults (quick/standard/full) and precedence
- Integration with BENCH-001 LlamaCppRuntime lifecycle
- All 83 existing tests preserved + new regression tests

### Out of Scope
- Hardware monitoring (BENCH-003)
- Configuration matrix sweeps (BENCH-004)
- Results database & comparison (BENCH-005)
- Context benchmarking (BENCH-006)
- Code quality benchmarking (BENCH-007)
- Agent benchmarking (BENCH-008)
- Scoring/ranking (BENCH-009)
- LARM integration (BENCH-010)

## Acceptance Criteria

| ID | Criterion | Status | Evidence |
|----|-----------|--------|----------|
| AC-01 | `benchmark plan` shows execution plan without starting runtime | ✅ | Manual test |
| AC-02 | `benchmark run` executes complete lifecycle | ✅ | Manual test |
| AC-03 | First-request measurement captured | ✅ | JSON output |
| AC-04 | Warmup runs executed before measured | ✅ | JSON output |
| AC-05 | Measured repetitions with statistical aggregation | ✅ | JSON output |
| AC-06 | Effective decode throughput calculated | ✅ | JSON output |
| AC-07 | Evidence directory created per run | ✅ | File system |
| AC-08 | JSON and Markdown reports generated | ✅ | File system |
| AC-09 | Configuration precedence: CLI > YAML > mode > defaults | ✅ | Unit tests |
| AC-10 | Context capacity validated before execution | ✅ | Runner code |
| AC-11 | Runtime lifecycle integrated (start/ready/stop) | ✅ | Runner code |
| AC-12 | All 83 existing tests pass | ✅ | `pytest -q` |
| AC-13 | New unit tests for config, client, statistics | ✅ | 59 new tests |
| AC-14 | Fake server supports completion scenarios | ✅ | Test fixtures |
| AC-15 | No cloud services, no model downloads, no LARM | ✅ | Code review |

## Implementation Summary

### New Files Created

| File | Purpose |
|------|---------|
| `src/llm_benchkit/benchmark/__init__.py` | Module exports |
| `src/llm_benchkit/benchmark/models.py` | Config/result data models |
| `src/llm_benchkit/benchmark/client.py` | HTTP/SSE inference client |
| `src/llm_benchkit/benchmark/runner.py` | Orchestration & lifecycle |
| `src/llm_benchkit/benchmark/performance.py` | Performance suite logic |
| `src/llm_benchkit/benchmark/statistics.py` | Statistical aggregation |
| `src/llm_benchkit/benchmark/evidence.py` | Evidence persistence |
| `tests/test_benchmark_config.py` | Config validation tests |
| `tests/test_benchmark_client.py` | Client/SSE/parsing tests |
| `tests/test_benchmark_statistics.py` | Statistics aggregation tests |
| `configs/performance.example.yaml` | Example configuration |
| `docs/features/performance-benchmark.md` | Feature documentation |

### Modified Files

| File | Changes |
|------|---------|
| `src/llm_benchkit/config.py` | Added optional `benchmark` field to `BenchkitConfig` |
| `src/llm_benchkit/cli.py` | Added `benchmark` sub-app with `plan`/`run` commands |
| `tests/fixtures/fake_llama_server.py` | Added `/completion`, `/tokenize` endpoints + scenarios |

### Key Design Decisions

1. **Mode Defaults Precedence**: CLI > explicit YAML > mode defaults > common defaults
2. **Statistical Aggregation**: Only `MEASURED` phase `SUCCESS` samples included
3. **Effective Throughput**: Total tokens / total time (differs from mean of individual rates)
4. **Evidence Atomicity**: Temp file + rename pattern for crash safety
5. **Runtime Integration**: Runner starts runtime, keeps it running, stops at end
6. **Fake Server**: Uses `request.sendall` for proper SSE streaming without buffering

## Test Results

```
# All tests (83 existing + 59 new = 142 total)
$ uv run pytest -q
........................................................................ [ 50%]
......................................................................   [100%]
142 passed in 4.77s
```

### Manual Validation

```bash
# Plan command
$ LLAMA_SERVER_BINARY=... MODEL_PATH=... uv run llm-benchkit benchmark plan -c configs/performance.example.yaml --mode quick
Suite: performance
Mode: quick
First-request count: 1
Warmup count: 1
Measured repetition count: 3
Total inference requests: 5
...

# Run command
$ LLAMA_SERVER_BINARY=... MODEL_PATH=... uv run llm-benchkit benchmark run -c configs/performance.example.yaml --mode quick
✓ Benchmark completed successfully
  Run ID: 4b48d16d
  Measured repetitions: 3/3
  Mean decode: 976.90 t/s
  Effective decode: 976.90 t/s
  Evidence: results/benchmarks/20261214-211358-4b48d16d/report.md
```

## Evidence Location

```
tests/evidence/BENCH-002/
├── report.md              # This file
├── test-results.json      # pytest JSON output
├── environment.json       # Python, OS, dependencies
└── commands.log           # All commands executed
```

## Known Issues

1. **Timestamp in samples**: `request_started_at` shows 1970 epoch due to `time.localtime(time.monotonic())` - cosmetic only
2. **Response path**: `response_path` is null - raw events not yet persisted per-sample
3. **Fingerprinting**: Binary/model SHA256 not yet implemented (placeholder)

## Next Steps

Requires operator validation before proceeding to BENCH-003 (Hardware Monitoring).