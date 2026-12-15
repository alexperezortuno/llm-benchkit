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
- Top-level `plan` and `run` shortcut commands
- Optional SHA-256 fingerprinting of runtime binary and model
- Native vs calculated decode throughput metrics
- stop_reason and cache_information extraction from SSE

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
| AC-12 | All 157 tests pass (83 existing + 59 new + 15 CLI) | ✅ | `pytest -q` |
| AC-13 | New unit tests for config, client, statistics | ✅ | 59 new tests |
| AC-14 | Fake server supports completion scenarios | ✅ | Test fixtures |
| AC-15 | No cloud services, no model downloads, no LARM | ✅ | Code review |

## FIX Items Resolved (Post-Physical Validation)

| ID | Issue | Resolution |
|----|-------|------------|
| FIX-01 | Timestamp used monotonic clock incorrectly | Wall-clock via `datetime.now(UTC)` for audit, monotonic for durations |
| FIX-02 | Effective runtime args empty | Captured from `LlamaCppRuntime.build_args()` in runner |
| FIX-03 | Fingerprinting not integrated | Added to runner when `fingerprint=True` |
| FIX-04 | Missing native_decode_tps field | Added to `BenchmarkSample`, `InferenceResult`, `BenchmarkStatistics` |
| FIX-05 | Native vs calculated decode not documented | Added to feature documentation |
| FIX-06 | Ruff complexity warnings | Refactored `client.py`, `statistics.py`, `evidence.py`, `cli.py` |
| FIX-07 | `configs/bench-002-physical.yaml` not ignored | Verified in `.gitignore` (configs/*.yaml) |
| FIX-08 | Missing top-level `plan`/`run` commands | Added to `cli.py` as shortcuts |
| FIX-09 | Missing stop_reason/cache_info from SSE | Extracted in `client.py` from raw events |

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
| `tests/test_benchmark_cli.py` | CLI plan/run integration tests |
| `configs/performance.example.yaml` | Example configuration |
| `docs/features/performance-benchmark.md` | Feature documentation |

### Modified Files

| File | Changes |
|------|---------|
| `src/llm_benchkit/config.py` | Added optional `benchmark` field to `BenchkitConfig` |
| `src/llm_benchkit/cli.py` | Added `benchmark` sub-app + top-level `plan`/`run` shortcuts |
| `tests/fixtures/fake_llama_server.py` | Added `/completion`, `/tokenize` endpoints + scenarios |

### Key Design Decisions

1. **Mode Defaults Precedence**: CLI > explicit YAML > mode defaults > common defaults
2. **Statistical Aggregation**: Only `MEASURED` phase `SUCCESS` samples included
3. **Effective Throughput**: Total tokens / total time (differs from mean of individual rates)
4. **Evidence Atomicity**: Temp file + rename pattern for crash safety
5. **Runtime Integration**: Runner starts runtime, keeps it running, stops at end
6. **Fake Server**: Uses `request.sendall` for proper SSE streaming without buffering
7. **Timestamp Strategy**: Wall-clock (timezone-aware) for audit, monotonic for durations
8. **Native vs Calculated Decode**: Both reported; native from `predicted_per_second`, calculated from wall-clock

## Test Results

```
# All tests (83 existing + 59 new + 15 CLI = 157 total)
$ uv run pytest -q
........................................................................ [ 45%]
........................................................................ [ 91%]
.............                                                            [100%]
157 passed in 53.84s
```

### Manual Validation

```bash
# Plan command (top-level shortcut)
$ uv run llm-benchkit plan -c configs/performance.example.yaml --mode quick

# Run command (top-level shortcut)
$ uv run llm-benchkit run -c configs/performance.example.yaml --mode quick
```

## Evidence Location

```
tests/evidence/BENCH-002/
├── report.md              # Acceptance verification report
├── test-results.json      # pytest JSON output
├── environment.json       # Python, OS, dependencies
├── commands.log           # All commands executed
└── acceptance-results.json # Structured acceptance results
```

## Known Issues

None — all post-validation FIX items resolved.

## Next Steps

Requires operator validation before proceeding to BENCH-003 (Hardware Monitoring).