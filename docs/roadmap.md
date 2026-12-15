# Roadmap

This document outlines the planned task sequence for llm-benchkit development.

## Task Overview

| Task ID | Title | Scope | MVP Phase |
|---------|-------|-------|-----------|
| BENCH-000 | Project Initialization | Project setup, CLI, documentation | ✅ Complete |
| BENCH-001 | Runtime Lifecycle | Process management, health checks | ✅ Complete |
| BENCH-002 | Performance Benchmark | TTFT, throughput, statistical aggregation | ✅ Complete |
| BENCH-003 | Hardware Monitoring | psutil, NVML, powermetrics integration | ✅ Complete |
| BENCH-004 | Configuration Matrix | YAML-based parameter sweeps | Pending |
| BENCH-005 | Results and Reporting | SQLite storage, export formats | Pending |
| BENCH-006 | Context Benchmark | Context capacity exercises | Pending |
| BENCH-007 | Code Quality Benchmark | Compilation, tests, validation | Pending |
| BENCH-008 | Agent Benchmark | Tool calling, RAG accuracy | Pending |
| BENCH-009 | Scoring and Ranking | Multi-objective optimization | Pending |
| BENCH-010 | LARM Integration | Configuration export interface | Pending |
| BENCH-011 | Cross-platform Validation | Linux, macOS, CPU-only testing | Pending |

## MVP Scope

The minimum viable product consists of **BENCH-000 through BENCH-005**:

1. ✅ **Project Initialization** — Foundation before any benchmarking
2. **Runtime Lifecycle** — Process management for llama.cpp server
3. **Performance Benchmark** — Core latency and throughput measurement
4. **Hardware Monitoring** — Resource metrics during inference
5. **Configuration Matrix** — Parameter sweep framework
6. **Results and Reporting** — Persistent storage and CSV/Markdown export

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

### BENCH-002 (Performance Benchmark) — ✅ Complete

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

### BENCH-003 (Hardware Monitoring) — ✅ Complete

**Completed Work**:
- SystemProvider: psutil-based CPU, memory, swap, disk I/O, process metrics
- NvidiaProvider: NVML primary + nvidia-smi fallback for GPU utilization, memory, temperature, power, clocks, throttling
- AppleProvider: psutil unified memory + optional powermetrics for Apple Silicon
- HardwareMonitor: lifecycle management with phase correlation, monotonic scheduling
- Statistics: time-weighted means, counter deltas, trapezoidal energy integration, per-repetition breakdown
- Evidence: hardware-capabilities.json, hardware.jsonl (v1 schema), hardware-summary.json, hardware-phase-events.json, report.md
- Configuration: YAML + CLI overrides (--monitor, --monitor-interval-ms, --monitor-strict)
- CLI: `hardware inspect` command with human/JSON output
- Platform support: Linux NVIDIA (NVML/smi), Linux CPU-only, macOS Apple Silicon
- Graceful degradation: best-effort default, strict mode optional

**Acceptance Criteria**: All 42 criteria satisfied (AC-01 through AC-42)

**Physical Validation**: HUMAN_VALIDATION_PENDING — operator must run on physical NVIDIA hardware

### BENCH-004 (Configuration Matrix)

**Planned Work**:
- YAML-based configuration files
- Configuration schema with Pydantic validation
- Parameter sweep framework
- Grid search and random sampling support
- Hardware-specific presets
- Template system for new configurations

**Acceptance Criteria**:
- YAML configuration loading
- Parameter validation
- Scheduling engine (sequential execution)
- Export of run configurations
- LARM export format (phase 2)

### BENCH-005 (Results and Reporting)

**Planned Work**:
- SQLite database for persistent results
- Run metadata and fingerprinting
- Raw measurements storage (per-request)
- Export formats: JSON, CSV, Markdown
- Comparison across runs
- Command-line reporting options
- Configurable output destinations

**Acceptance Criteria**:
- Results persisted to database
- Full metadata captured
- Multiple export formats
- Comparison algebra implemented
- Failed runs retained

### BENCH-006 (Context Benchmark)

**Planned Work**:
- Context capacity regression testing
- Large context prompt construction
- Warmup page-in optimization measurement
- Context eviction tracking
- Memory gradient analysis

**Acceptance Criteria**:
- Configurable context sizes
- Prompt construction for capacity testing
- Context eviction measurement
- Memory usage analysis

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