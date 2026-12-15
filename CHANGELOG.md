# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Runtime lifecycle management (BENCH-001)
- LlamaCppRuntime: deterministic process lifecycle manager
- POSIX process groups with signal escalation (SIGINT → SIGTERM → SIGKILL)
- Health endpoint polling for readiness detection
- Metadata collection from /props and /v1/models endpoints
- Cleanup verification: process exit, process group, port release
- Per-run evidence persistence (JSON + Markdown)
- CLI commands: `runtime validate`, `runtime args`, `runtime check`
- Custom exception hierarchy for precise error handling
- Runtime configuration system (Pydantic v2, YAML, env expansion)
- GGUF shard validation for split models
- Managed flag conflict detection for extra_args
- 76 automated tests covering all lifecycle scenarios
- Feature documentation: runtime-configuration.md, runtime-lifecycle.md
- Task documentation: BENCH-001.md
- Ruff compliance: 0 violations

### Fixed (BENCH-001.FIX-01)
- Evidence persistence now triggers automatically when run directory is created (not gated by optional `evidence_dir` parameter)
- CLI human output displays actual evidence path instead of "N/A"
- JSON output includes evidence directory paths
- New `EVIDENCE_FAILED` status separates evidence persistence failure from runtime lifecycle failure
- Overall command success requires both lifecycle success AND mandatory evidence persistence
- Added `EvidencePersistenceError` exception for structured error handling
- 6 focused regression tests added (FIX-TEST-01 through FIX-TEST-06)

### Fixed (BENCH-001.CLOSE-01 through CLOSE-04)
- **CLOSE-01**: Runtime version now collected from binary `--version` flag (bounded timeout, no model server start) with fallback to `/props` endpoint; explicit "unknown" recorded if unavailable
- **CLOSE-02**: All 7 mandatory evidence files now referenced in `lifecycle.json`, `report.md`, and CLI output; evidence paths pre-populated before writing lifecycle.json
- **CLOSE-03**: 7 permanent regression tests added covering: CLI evidence persistence without explicit evidence_dir, complete JSON evidence paths, persistence failure with nonzero exit, metadata endpoint failure handling, runtime failure evidence persistence, invalid run directory handling, controller interruption evidence persistence
- **CLOSE-04**: Incomplete execution 5e169e3a documented as controller interruption (likely SIGINT); `run_lifecycle()` now handles `CancelledError`/`KeyboardInterrupt` by persisting evidence before re-raising; `_finalize_stop()` preserves failure status
- Automated test count increased from 76 to 83
- Physical validation 592cacb9 confirmed SUCCESS with all 7 evidence artifacts

### Added (BENCH-002: Performance Benchmark Engine)
- Performance benchmark engine with native llama.cpp `/completion` SSE streaming
- First-request, warmup, and measured repetition execution phases
- Statistical aggregation: mean, median, min, max, stdev, CV%, effective throughput
- Native decode throughput (`predicted_per_second`) and client-calculated decode throughput
- Per-sample metrics: prefill_tps, decode_tps, native_decode_tps, ttft_ms, end_to_end_ms, stop_reason, cache_information
- Benchmark evidence persistence with unique timestamped directories
- CLI commands: `benchmark plan`, `benchmark run` + top-level `plan`, `run` shortcuts
- Configuration with mode defaults (quick/standard/full) and CLI > YAML > mode > defaults precedence
- Context capacity validation before execution
- Integration with BENCH-001 LlamaCppRuntime lifecycle
- Optional SHA-256 fingerprinting of runtime binary and model shards
- Fake server with 7 completion scenarios for testing
- 59 new unit tests (config, client, statistics) + 15 CLI integration tests
- Feature documentation: docs/features/performance-benchmark.md
- Task documentation: docs/tasks/BENCH-002.md
- Physical validation: CUDA-enabled llama-server with Qwen4-35B-A3B (run fb29aa64, 27.68 t/s effective)

### Fixed (BENCH-002: FIX-01 through FIX-11)
- **FIX-01**: Timestamp strategy — wall-clock (UTC) for audit, monotonic for durations
- **FIX-02**: Effective runtime args captured from `LlamaCppRuntime.build_args()` in runner
- **FIX-03**: Fingerprinting integrated in runner when `fingerprint=True`
- **FIX-04**: `native_decode_tps` field added to `BenchmarkSample`, `InferenceResult`, `BenchmarkStatistics`
- **FIX-05**: Native vs calculated decode throughput documented in feature docs
- **FIX-06**: Ruff complexity warnings resolved via refactoring (client.py, statistics.py, evidence.py, cli.py)
- **FIX-07**: `configs/*.yaml` ignore rule verified in `.gitignore`
- **FIX-08**: Top-level `plan`/`run` shortcut commands added to `cli.py`
- **FIX-09**: `stop_reason` and `cache_information` extracted from SSE in `client.py`
- **FIX-10**: Process exit verification confirmed in physical validation
- **FIX-11**: Process group cleanup and port release confirmed in physical validation

## [0.1.0] - 2024-12-14

### Added
- Project initialization (BENCH-000)
- Python package with uv, src layout
- Typer-based CLI entry point
- Version management via importlib.metadata
- MIT license