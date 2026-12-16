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

### Added (BENCH-004: Configuration Matrix)
- Configuration matrix engine with deterministic, resumable sequential execution
- Optional `matrix` YAML section; existing configurations stay compatible
- Cartesian strategy over declared parameter dimensions, deterministic order
- Explicit strategy for hand-picked configurations
- Include and exclude rules with defined matching semantics
- Grouped KV cache overrides (`cache_type_k` + `cache_type_v`)
- Configuration deduplication and stable SHA-256 configuration identifiers
- Execution planning that never starts a runtime or executes inference
- Sequential execution reusing the BENCH-002 benchmark runner and metrics
- Failure handling, cleanup verification and execution limits (`--limit`)
- Atomic checkpoint persistence with attempt history
- Resume support with fingerprint compatibility checks and explicit retry
- Exclusive per-run lock preventing concurrent execution or resume
- Matrix evidence directory and Markdown report under `results/matrices/<run-id>/`
- CLI commands: `matrix validate`, `matrix plan`, `matrix run`, `matrix resume`,
  `matrix status`
- 85 new automated tests (matrix schema, generation, execution, resume)
- Feature documentation: docs/features/configuration-matrix.md
- Task documentation: docs/tasks/BENCH-004.md

### Changed (BENCH-004)
- Hardware monitoring is now an optional dependency: the benchmark engine and
  the matrix engine stay operational when the monitoring modules are absent
- Added hardware capability detection (`monitoring/capabilities.py`) backing
  the `hardware inspect` command
- BENCH-003 recorded as CLOSED_WITH_LIMITATIONS in the roadmap; the pending
  BENCH-003 acceptance criteria are not claimed as passed

### Fixed (BENCH-004.FIX-01 through FIX-07)
- **FIX-01**: Per-configuration execution results (metrics, timestamps,
  duration, error classification) are now persisted in the checkpoint and
  restored on resume; previously completed configurations kept their state
  but lost their measured results.
- **FIX-02**: Resume now persists results for newly executed configurations
  and records an explicit `metrics_reason` when statistics are unavailable
  instead of silently leaving metrics null.
- **FIX-03**: Matrix `created_at` is preserved across resume, and a
  `completed_at` timestamp is recorded at a terminal state.
- **FIX-04**: Matrix run identifiers now include a short random execution
  token, so independent executions of the same definition get distinct run
  directories; resume preserves the original identifier and a fresh run never
  silently overwrites existing evidence.
- **FIX-05**: Read-only physical evidence reconciliation recovered the matrix
  metrics, timestamps and references from the original benchmark artifacts
  without modifying them (see `physical-reconciliation.json`).
- **FIX-06**: 18 focused regression tests added covering persistence, resume
  integrity, timestamp preservation, run-ID separation and evidence agreement.
- **FIX-07**: Documentation and acceptance records updated to describe the
  corrected behaviour.

### Changed (BENCH-004.CLOSE)
- Operator physical revalidation passed: matrix run
  `bench-004-physical-1be5bcfe2885-69e29d65` (Qwen4-35B-A3B, quick mode) with
  both configurations SUCCESS (threads=4 and threads=8), one attempt each,
  cleanup verified and no residual runtime.
- AC-32 (operator physical validation) moved from `HUMAN_VALIDATION_PENDING`
  to `PASS`; all 33 BENCH-004 acceptance criteria now PASS.
- BENCH-004 recorded as ACCEPTED across the roadmap, task index and feature
  documentation; BENCH-003 stays CLOSED_WITH_LIMITATIONS.
- Final acceptance report added at
  `tests/evidence/BENCH-004/final-acceptance-report.md`.

## [0.1.0] - 2024-12-14

### Added
- Project initialization (BENCH-000)
- Python package with uv, src layout
- Typer-based CLI entry point
- Version management via importlib.metadata
- MIT license