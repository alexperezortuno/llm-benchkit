# Roadmap

This document outlines the planned task sequence for llm-benchkit development.

## Task Overview

| Task ID | Title | Scope | MVP Phase |
|---------|-------|-------|-----------|
| BENCH-000 | Project Initialization | Project setup, CLI, documentation | ✅ ACCEPTED |
| BENCH-001 | Runtime Lifecycle | Process management, health checks | ✅ ACCEPTED |
| BENCH-002 | Performance Benchmark | TTFT, throughput, statistical aggregation | ✅ ACCEPTED_WITH_DOCUMENTED_LIMITATIONS |
| BENCH-003 | Hardware Monitoring | psutil, NVML, powermetrics integration | ⚠️ CLOSED_WITH_LIMITATIONS |
| BENCH-004 | Configuration Matrix | YAML-based parameter sweeps | ✅ ACCEPTED |
| BENCH-005 | Results and Reporting | SQLite storage, export formats | ✅ ACCEPTED |
| BENCH-006 | Context Benchmark | Deterministic needle retrieval, capacity analysis | ⏳ PENDING_VALIDATION |
| BENCH-007 | Code Quality Benchmark | Compilation, tests, validation | Pending |
| BENCH-008 | Agent Benchmark | Tool calling, RAG accuracy | Pending |
| BENCH-009 | Scoring and Ranking | Multi-objective optimization | Pending |
| BENCH-010 | LARM Integration | Configuration export interface | Pending |
| BENCH-011 | Cross-platform Validation | Linux, macOS, CPU-only testing | Pending |

## MVP Scope

**MVP Status**: MVP_CLOSED_WITH_DOCUMENTED_LIMITATIONS — 6/6 MVP phases closed;
5/12 overall phases accepted (BENCH-002 accepted with documented limitations).

The minimum viable product consists of **BENCH-000 through BENCH-005**:

1. ✅ **Project Initialization** — Foundation before any benchmarking
2. ✅ **Runtime Lifecycle** — Process management for llama.cpp server
3. ✅ **Performance Benchmark** — Core latency and throughput measurement (accepted with documented limitations)
4. ⚠️ **Hardware Monitoring** — Resource metrics during inference (closed with limitations)
5. ✅ **Configuration Matrix** — Parameter sweep framework
6. ✅ **Results and Reporting** — Persistent storage and CSV/Markdown export

MVP provides:
- Automated configuration execution
- Measured performance metrics (TTFT, TPS, latency)
- Resource utilization tracking (RAM, GPU, CPU)
- Reproducible benchmark runs with full metadata
- Comparative reports across configurations

## Detailed Task Sequences

### BENCH-000 ✅ (Project Initialization)

**Status**: Complete

**Acceptance Criteria**:
- TEST-01 through TEST-15: All mandatory acceptance criteria satisfied
- Project structure created
- CLI: `--help`, `--version`, `doctor` (human + JSON)
- Environment detection implemented
- Test suite passes
- Documentation builds successfully
- No future functionality implemented

### BENCH-001 (Runtime Lifecycle) — ✅ Complete

**Completed Work**:
- Process spawn and management for `llama-server` with POSIX process groups
- Health check endpoint verification (`/health` polling)
- Graceful startup/shutdown with signal escalation (SIGINT → SIGTERM → SIGKILL)
- Stdout/stderr capture to files
- Process ownership tracking (PID, PGID)
- Resource reclamation verification (process exit, process group cleanup, port release)
- Runtime version collection from binary `--version` flag
- Complete evidence persistence (7 mandatory files per run)
- CLI commands: `runtime validate`, `runtime args`, `runtime check`
- Custom exception hierarchy for precise error handling
- 83 automated tests covering all lifecycle scenarios and regressions
- Physical validation: CUDA-enabled llama-server with Qwen4-35B-A3B model (run ID 592cacb9)

**Acceptance Criteria**: All 25 criteria satisfied (TEST-01 through TEST-25)

### BENCH-002 (Performance Benchmark) — ✅ ACCEPTED_WITH_DOCUMENTED_LIMITATIONS

**Completed Work**:
- Native llama.cpp `/completion` endpoint with SSE streaming
- First-request, warmup, and measured repetition execution
- Statistical aggregation (mean, median, stdev, CV%, effective throughput)
- Benchmark evidence persistence with unique run directories
- CLI `benchmark plan` and `benchmark run` commands + top-level shortcuts
- Configuration with mode defaults (quick/standard/full) and precedence
- Integration with BENCH-001 LlamaCppRuntime lifecycle
- All 160 tests passing (83 existing + 59 new + 15 CLI + 3 BENCH-001 FIX)
- Optional SHA-256 fingerprinting of runtime binary and model
- Native vs calculated decode throughput metrics (`native_decode_tps`, `decode_tps`)
- stop_reason and cache_information extraction from SSE
- Physical validation: CUDA-enabled llama-server with Qwen4-35B-A3B model (run ID fb29aa64)

**Acceptance Criteria**: All 15 criteria satisfied (AC-01 through AC-15)

**Physical Validation**: CUDA — COMPLETE (fb29aa64, e98b60ba)

**Documented Limitations**: single-suite support (only `performance`), no
model download, no LARM integration, Linux-focused (POSIX signal cleanup), no
GPU metrics. Accepted with these limitations documented in
`docs/features/performance-benchmark.md`.

### BENCH-003 (Hardware Monitoring) — ⚠️ CLOSED_WITH_LIMITATIONS

**Closed by**: operator, after the recovery investigation was explicitly
terminated.

**Delivered**:
- Monitoring configuration surface (`MonitoringConfig` in `config.py`) with
  provider modes and failure policy
- CLI `hardware inspect` command with human and JSON output
- Hardware capability detection (`monitoring/capabilities.py`) covering OS,
  CPU, memory, swap, GPUs and provider availability
- Graceful degradation: monitoring is an optional dependency and the
  benchmark engine stays operational when it is unavailable
- Benchmark result fields for monitoring summary and evidence paths

**Limitations**:
- The full telemetry providers (SystemProvider, NvidiaProvider,
  AppleProvider), the `HardwareMonitor` lifecycle and the monitoring evidence
  writers are not present in the working tree.
- The pending BENCH-003 acceptance criteria are **not** claimed as passed.
- Physical validation on operator NVIDIA hardware was not completed.

**Consequence for BENCH-004**: hardware monitoring is never a mandatory
matrix dependency. Matrix results reference monitoring evidence only when it
exists.

### BENCH-004 (Configuration Matrix) — ✅ Complete

**Completed Work**:
- Optional `matrix` YAML section with Pydantic validation
- Deterministic Cartesian and explicit candidate generation
- Include and exclude rules with defined matching semantics
- Configuration deduplication and stable SHA-256 identifiers
- Execution planning that never starts a runtime
- Sequential execution reusing the BENCH-002 benchmark runner
- Failure handling, cleanup verification and execution limits
- Atomic checkpoints, resume and explicit retry
- Matrix evidence directory and Markdown report
- CLI commands: `matrix validate`, `matrix plan`, `matrix run`,
  `matrix resume`, `matrix status`
- 85 new automated tests (matrix schema, generation, execution, resume)
- BENCH-004.FIX-01 through FIX-07: result persistence, resume integrity,
  run-ID separation and lifecycle timestamps (18 focused regression tests)

**Acceptance Criteria**: All 33 criteria satisfied (AC-01 through AC-33).

**Physical Validation**: COMPLETE — operator revalidation run
`bench-004-physical-1be5bcfe2885-69e29d65` (Qwen4-35B-A3B, quick mode). Both
configurations SUCCESS (threads=4 and threads=8), cleanup verified, no
residual runtime. See `tests/evidence/BENCH-004/final-acceptance-report.md`.

### BENCH-005 (Results and Reporting) — ✅ ACCEPTED

**Completed Work**:
- Standalone `src/llm_benchkit/results/` package (Python standard library only)
- Versioned SQLite schema (version 1) with idempotent initialization
- Import of runtime, benchmark and matrix evidence with null preservation
- Idempotent re-import and path-independent source identity
- Historical metric reconciliation with per-metric provenance
- Query (list/show), comparison, JSON/CSV/Markdown export, offline SVG charts
- Standalone HTML and Markdown reports, database reconstruction
- CLI commands: `results init`, `results import`, `results list`, `results show`,
  `results compare`, `results export`, `results report`, `results chart`
- 397 automated tests (314 baseline + 83 fix regression tests)

**Acceptance Criteria**: All 45 criteria satisfied (AC-01 through AC-45),
including AC-44 (operator validation).

**Physical Validation**: Not required — the subsystem operates purely on
pre-existing evidence files; no model loaded and no llama-server started.

### BENCH-006 (Context Benchmark) — ⏳ PENDING_VALIDATION

**Status**: IMPLEMENTED / AUTOMATED_VALIDATION_PASS / HUMAN_VALIDATION_PENDING

**Completed Work**:
- Deterministic single- and multi-needle retrieval benchmark (no external judge)
- Synthetic dataset generation from an explicit seed (no process-randomized hash)
- Token-budget planning with a bounded fitting loop and derived needle offsets
- Context-capacity validation and truncation classification
- `quick`/`standard`/`full` modes with exact case counts (4/36/150)
- `benchmark.context` YAML section, backward compatible with existing configs
- CLI `context validate|plan|run` + `benchmark plan|run --suite context`
- Results import/query integration via schema v2 migration (additive)
- 448 automated tests (397 baseline + 51 new)

**Acceptance Criteria**: 49 of 50 derived criteria PASS; AC-49 (physical
validation against a real model) is HUMAN_VALIDATION_PENDING.

**Physical Validation**: Pending operator execution — see
`tests/evidence/BENCH-006/physical-validation-procedure.md`.

### BENCH-007 (Code Quality Benchmark)

**Planned Work**:
- Structured output validation (JSON, schema)
- Code compilation testing (per-language)
- Unit test execution (pytest, cargo test, etc.)
- Static analysis checks
- Tool calling validation (function calling schemas)

**Acceptance Criteria**:
- Schema validation for structured outputs
- Per-language compilation checker
- Test result aggregation
- Failed code rejection flagging

### BENCH-008 (Agent Benchmark)

**Planned Work**:
- Tool calling validation (function calling formats)
- RAG accuracy metrics (needle-in-haystack)
- Multi-step chain-of-thought evaluation
- Reagent or agent orchestration testing
- Instruction following benchmarks

**Acceptance Criteria**:
- Tool calling parameter validation
- RAG accuracy scoring
- Chain-of-thought validation
- Multi-step task evaluation

### BENCH-009 (Scoring and Ranking)

**Planned Work**:
- Multi-objective scoring (performance, quality, efficiency)
- Pareto frontier generation
- Ranking algorithms (weighted sum, TOPSIS, etc.)
- Configuration recommendations
- Historical comparison tracking

**Acceptance Criteria**:
- Multi-metric aggregation
- Configurable weight schema
- Pareto frontier identification
- Historical trend tracking

### BENCH-010 (LARM Integration)

**Planned Work**:
- Configuration export interface (JSON/YAML)
- LARM specific schema compatibility
- Import into LARM runtime
- Parameter translation layer

**Acceptance Criteria**:
- Configuration export to LARM format
- No LARM dependency on llm-benchkit
- Bidirectional compatibility (not required)

### BENCH-011 (Cross-platform Validation)

**Planned Work**:
- Test suite execution on Linux, macOS
- CPU-only path validation
- Metal-specific validation (macOS)
- NVIDIA-specific validation (Linux)
- Platform-specific feature detection
- Validation report generation

**Acceptance Criteria**:
- Platform detection implemented
- Feature detection for CUDA, Metal, CPU
- Each platform validated separately
- Platform-specific limitations documented

## Milestones

| Milestone | Tasks | Target |
|-----------|-------|--------|
| **M0: Foundation** | BENCH-000 | ✅ Complete |
| **M1: Core Benchmarking** | BENCH-001, BENCH-002, BENCH-003 | ✅ Complete |
| **M2: Automation** | BENCH-004, BENCH-005, BENCH-006 | MVP Phase |
| **M3: Quality Metrics** | BENCH-007, BENCH-008, BENCH-009 | Advanced Features |
| **M4: Production** | BENCH-010, BENCH-011 | Production Ready |

## Roadmap Progress

- MVP phases closed: 6/6 (BENCH-000 through BENCH-005).
- Overall phases implemented: 7/12 — BENCH-006 implemented, pending operator
  validation (AC-49); BENCH-007 through BENCH-011 pending.
- Overall phases accepted: 5/12 — BENCH-000, BENCH-001, BENCH-004 and
  BENCH-005 accepted, plus BENCH-002 accepted with documented limitations.
  BENCH-003 is closed with limitations and is not claimed as accepted or
  recovered.

## Development Guidelines

### Task Independence

- Each task has independent acceptance criteria
- Tasks can be worked on in parallel by different agents
- Tasks must not depend on unimplemented features

### Operator Authorization

- No task may be implemented without explicit operator authorization
- Authorization provided via task file review
- Operator may request clarifications before proceeding

### Evidence Preservation

- Every task must create evidence in `tests/evidence/BENCH-XXX/`
- Evidence must contain actual observed results
- Allowed test statuses: `PASS`, `FAIL`, `BLOCKED`, `NOT_APPLICABLE`, `NOT_EXECUTED`

### Documentation Requirements

- Each implemented feature must have persistent documentation
- Documentation must be concise and actionable for local agents
- Related task IDs referenced in feature docs
- Troubleshooting sections for common issues

### Security Constraints (Always Active)

- No automatic model downloads
- No automatic runtime downloads
- No automatic modification of LARM
- No execution of generated code on host
- No mandatory cloud services
- No hidden external API dependencies

## Related Files

- `docs/architecture.md` — System design
- `docs/benchmarking-methodology.md` — Metrics and methodology
- `AGENTS.md` — Agent instructions
- `tests/evidence/` — Task evidence storage