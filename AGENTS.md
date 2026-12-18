# Agent Instructions

## Project Purpose

Local-first benchmarking toolkit for evaluating and optimizing local LLM inference configurations. Determines optimal balance between inference performance, prompt processing, context capacity, memory consumption, hardware utilization, code generation quality, tool calling reliability, runtime stability, and resource efficiency.

## Architecture Summary

- **Language**: Python 3.12+
- **Package layout**: `src/llm_benchkit/`
- **CLI framework**: Typer with Rich output
- **Configuration**: Pydantic v2, YAML
- **Runtime communication**: HTTPX to llama.cpp server
- **Monitoring**: psutil, NVML (future)
- **Storage**: SQLite (results database)
- **Documentation**: MkDocs Material

## Feature Documentation

- **Runtime Configuration**: `docs/features/runtime-configuration.md`
- **Runtime Lifecycle**: `docs/features/runtime-lifecycle.md`
- **Performance Benchmark**: `docs/features/performance-benchmark.md`
- **Configuration Matrix**: `docs/features/configuration-matrix.md`

## Repository Structure

```
llm-benchkit/
├── AGENTS.md
├── README.md
├── CHANGELOG.md
├── LICENSE
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── mkdocs.yml
├── configs/
│   ├── README.md
│   └── bench-004-physical.yaml
├── src/
│   └── llm_benchkit/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── config.py
│       ├── runtime/
│       │   ├── __init__.py
│       │   ├── llamacpp.py
│       │   └── exceptions.py
│       ├── benchmark/
│       │   ├── __init__.py
│       │   ├── client.py
│       │   ├── evidence.py
│       │   ├── models.py
│       │   ├── performance.py
│       │   ├── runner.py
│       │   └── statistics.py
│       ├── monitoring/
│       │   ├── __init__.py
│       │   └── capabilities.py
│       └── matrix/
│           ├── __init__.py
│           ├── checkpoint.py
│           ├── evidence.py
│           ├── generator.py
│           ├── models.py
│           ├── planner.py
│           └── runner.py
├── tests/
│   ├── test_benchmark_cli.py
│   ├── test_benchmark_client.py
│   ├── test_benchmark_config.py
│   ├── test_benchmark_statistics.py
│   ├── test_cli.py
│   ├── test_config.py
│   ├── test_matrix.py
│   ├── test_matrix_execution.py
│   ├── test_runtime_args.py
│   ├── test_runtime_cli.py
│   ├── test_runtime_lifecycle.py
│   ├── test_version.py
│   ├── test_version_consistency.py
│   └── evidence/
│       ├── BENCH-000/
│       ├── BENCH-001/
│       ├── BENCH-002/
│       ├── BENCH-003/
│       └── BENCH-004/
└── docs/
    ├── index.md
    ├── getting-started.md
    ├── architecture.md
    ├── roadmap.md
    ├── benchmarking-methodology.md
    ├── features/
    │   ├── runtime-configuration.md
    │   ├── runtime-lifecycle.md
    │   ├── performance-benchmark.md
    │   └── configuration-matrix.md
    ├── development/
    │   ├── agent-workflow.md
    │   └── testing.md
    └── tasks/
        ├── index.md
        ├── BENCH-000.md
        ├── BENCH-001.md
        ├── BENCH-002.md
        └── BENCH-004.md
```

## Development Commands

```bash
# Sync dependencies (reproducible)
uv sync --locked

# Run CLI
uv run llm-benchkit --help
uv run llm-benchkit --version
uv run llm-benchkit doctor
uv run llm-benchkit doctor --json

# Run module directly
uv run python -m llm_benchkit --help

# Run tests
uv run pytest -q

# Lint and format
uv run ruff check .
uv run ruff format --check .
uv run ruff format .

# Build documentation
uv run mkdocs build --strict
uv run mkdocs serve
```

## Testing Commands

```bash
# All tests
uv run pytest -q

# Specific test file
uv run pytest tests/test_cli.py -v
uv run pytest tests/test_version.py -v

# With coverage (future)
# uv run pytest --cov=llm_benchkit
```

## Documentation Commands

```bash
# Build
uv run mkdocs build --strict

# Serve locally
uv run mkdocs serve

# Check links (future)
# uv run mkdocs build --strict && linkchecker site/
```

## Project-Local Skill Policy

- **Use project-local skills only**. Do not install global skills.
- **Ponytail skill must remain active** throughout every task. If already active, do not load twice.
- Apply KISS, YAGNI, DRY principles.
- Use English for all source code, documentation, comments, tests, technical reports.
- Do not introduce unrelated features.
- Do not modify external projects (llama.cpp, LARM, etc.).
- Do not create Git commits unless explicitly authorized.
- Do not proceed to next task without explicit operator authorization.

## Task Scope Restrictions

Each task (BENCH-XXX) has:
- Independent acceptance criteria
- Automated tests
- Documentation
- Operator validation gate

**Current task**: BENCH-006 (Context Benchmark) — **IMPLEMENTED / PENDING_VALIDATION**
**Next task**: BENCH-007 (Code Quality Benchmark) — **requires explicit authorization**

## Human Validation Gates

1. **Pre-task**: Operator confirms task scope and environment
2. **Mid-task**: Operator reviews architectural decisions if requested
3. **Post-task**: Operator validates acceptance tests before next task

No task advances without explicit operator approval.

## Evidence Preservation

Every task must create evidence in `tests/evidence/BENCH-XXX/`:

- `report.md` — Structured completion report
- `test-results.json` — Machine-readable test results
- `environment.json` — Execution environment snapshot
- `commands.log` — All commands executed with exit codes

Evidence must contain **actual observed results**, not invented output.

Allowed test statuses: `PASS`, `FAIL`, `BLOCKED`, `NOT_APPLICABLE`, `NOT_EXECUTED`

## Documentation Update Requirements

Every new feature must have persistent documentation covering:

- Purpose
- Relevant implementation files
- Public interfaces
- Configuration
- Usage examples
- Expected behavior
- Error handling
- Tests
- Known limitations
- Troubleshooting
- Related task IDs

Documentation must remain concise and useful for local LLM agents. Do not duplicate source code unnecessarily.

Future agents should consult existing feature documentation before broad repository exploration.

## Security Constraints

- No automatic model downloads
- No automatic runtime downloads
- No automatic modification of LARM
- No execution of generated code on host
- No mandatory cloud services
- No mandatory authentication for local CLI operations
- No hidden external API dependencies
- No privileged operations without explicit operator consent
- Do not store credentials, API keys, or private environment values
- Treat generated code as untrusted

## Prohibited Actions

- Creating Git commits without authorization
- Advancing to next task without authorization
- Installing global skills
- Modifying external projects
- Introducing unrelated features
- Silent discarding of failed configurations
- Reporting unavailable metrics as zero
- Fabricating missing measurements
- Claiming physical validation on untested platforms

## Current Implementation Status (BENCH-006)

### Implemented (BENCH-000 through BENCH-006)
- Python package with uv, src layout, version 0.1.0
- CLI: `--help`, `--version`, `doctor` (human + JSON)
- Environment detection: Python, OS, CPU, llama-server, nvidia-smi, powermetrics
- Explicit runtime binary validation
- MkDocs Material documentation structure
- Test suite: CLI, version, doctor (human/JSON), binary validation
- Ruff linting/formatting
- MIT license
- Benchmarking methodology documentation (docs/benchmarking-methodology.md)
- Roadmap documentation (docs/roadmap.md)
- AGENTS.md (this file)
- **Runtime configuration system** (Pydantic v2, YAML, env expansion, shard validation)
- **Runtime lifecycle manager** (LlamaCppRuntime: state machine, process groups, signal escalation)
- **CLI commands**: `runtime validate`, `runtime args`, `runtime check`
- **Custom exception hierarchy** for precise error handling
- **Evidence persistence** (per-run artifacts, JSON + Markdown reports)
- **Performance benchmark engine** (BENCH-002): native `/completion` SSE streaming,
  first-request/warmup/measured phases, statistical aggregation, optional
  SHA-256 fingerprinting
- **CLI commands**: `benchmark plan`, `benchmark run` + top-level `plan`, `run`
- **Hardware capability detection** (`hardware inspect`); monitoring telemetry
  providers are absent, so monitoring is an optional dependency
- **Configuration matrix engine** (BENCH-004): optional `matrix` YAML section,
  Cartesian and explicit strategies, include/exclude rules, deduplication,
  stable SHA-256 configuration IDs, planning without runtime startup,
  sequential execution, failure handling, atomic checkpoints, resume with
  explicit retry, execution limits, matrix evidence
- **CLI commands**: `matrix validate`, `matrix plan`, `matrix run`,
  `matrix resume`, `matrix status`
- **Results and reporting subsystem** (BENCH-005): standalone stdlib-only
  `results/` package, versioned SQLite schema, runtime/benchmark/matrix
  evidence import with null preservation, idempotent re-import, path-independent
  source identity, historical metric reconciliation with per-metric provenance,
  dry-run import, query (list/show), comparison (COMPARABLE/NOT_COMPARABLE),
  JSON/CSV/Markdown export, offline SVG charts, standalone HTML/Markdown
  reports, database reconstruction
- **CLI commands**: `results init`, `results import`, `results list`,
  `results show`, `results compare`, `results export`, `results report`,
  `results chart`
- **397 automated tests** covering all scenarios
- **Context benchmark** (BENCH-006): deterministic single/multi-needle retrieval
  with seeded synthetic datasets, token-budget planning, context-capacity
  validation, truncation classification, `quick`/`standard`/`full` modes,
  `benchmark.context` YAML section, schema v2 results import/query
- **CLI commands**: `context validate`, `context plan`, `context run` +
  `benchmark plan|run --suite context`
- **448 automated tests** (397 baseline + 51 new)
- **Feature documentation**: runtime-configuration.md, runtime-lifecycle.md,
  performance-benchmark.md, configuration-matrix.md, context-benchmark.md,
  results-and-reporting.md, results-database.md
- **Task documentation**: BENCH-000.md, BENCH-001.md, BENCH-002.md,
  BENCH-004.md, BENCH-005.md, BENCH-006.md

### Not Implemented (Future Tasks)
- Code quality benchmark (BENCH-007)
- Agent benchmark (BENCH-008)
- Scoring and ranking (BENCH-009)
- LARM integration (BENCH-010)
- Cross-platform validation (BENCH-011)

### Closed With Limitations
- Hardware monitoring telemetry providers (BENCH-003) — the configuration
  surface and capability detection exist, the telemetry providers do not.
  Monitoring is an optional dependency; the benchmark and matrix engines
  operate without it.
