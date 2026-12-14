# Agent Instructions

## Project Purpose

Local-first benchmarking toolkit for evaluating and optimizing local LLM inference configurations. Determines optimal balance between inference performance, prompt processing, context capacity, memory consumption, hardware utilization, code generation quality, tool calling reliability, runtime stability, and resource efficiency.

## Architecture Summary

- **Language**: Python 3.12+
- **Package layout**: `src/llm_benchkit/`
- **CLI framework**: Typer with Rich output
- **Configuration**: Pydantic (future), YAML (future)
- **Runtime communication**: HTTPX (future) to llama.cpp server
- **Monitoring**: psutil, NVML (future)
- **Storage**: SQLite (future)
- **Documentation**: MkDocs Material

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
│   └── README.md
├── src/
│   └── llm_benchkit/
│       ├── __init__.py
│       ├── __main__.py
│       └── cli.py
├── tests/
│   ├── test_cli.py
│   ├── test_version.py
│   └── evidence/
│       └── BENCH-000/
└── docs/
    ├── index.md
    ├── getting-started.md
    ├── architecture.md
    ├── roadmap.md
    ├── benchmarking-methodology.md
    ├── development/
    │   ├── agent-workflow.md
    │   └── testing.md
    └── tasks/
        ├── index.md
        └── BENCH-000.md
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

**Current task**: BENCH-000 (Project Initialization)
**Next task**: BENCH-001 (Runtime Lifecycle) — **requires explicit authorization**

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

## Current Implementation Status (BENCH-000)

### Implemented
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

### Not Implemented (Future Tasks)
- Runtime lifecycle management (BENCH-001)
- Performance benchmark engine (BENCH-002)
- Hardware monitoring (BENCH-003)
- Configuration matrix (BENCH-004)
- Results storage and reporting (BENCH-005)
- Context benchmark (BENCH-006)
- Code quality benchmark (BENCH-007)
- Agent benchmark (BENCH-008)
- Scoring and ranking (BENCH-009)
- LARM integration (BENCH-010)
- Cross-platform validation (BENCH-011)