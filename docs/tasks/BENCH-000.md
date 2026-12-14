# BENCH-000: Project Initialization

## Task Overview

**Purpose**: Establish the foundational project structure, tooling, documentation, and initial CLI for llm-benchkit.

**Scope**: Project scaffolding, Python packaging, CLI framework, basic `doctor` command, documentation framework, test suite, linting/formatting.

**Dependencies**: None (first task)

**Status**: ✅ Complete

## Acceptance Criteria

| Test ID | Description | Status |
|---------|-------------|--------|
| TEST-01 | Environment preflight | ✅ PASS |
| TEST-02 | Project structure | ✅ PASS |
| TEST-03 | Dependency reproducibility | ✅ PASS |
| TEST-04 | CLI help | ✅ PASS |
| TEST-05 | CLI version | ✅ PASS |
| TEST-06 | Module entry point | ✅ PASS |
| TEST-07 | Doctor human-readable output | ✅ PASS |
| TEST-08 | Doctor JSON output | ✅ PASS |
| TEST-09 | Runtime binary validation | ✅ PASS |
| TEST-10 | Cross-platform behavior | ✅ PASS |
| TEST-11 | Automated tests | ✅ PASS |
| TEST-12 | Linting and formatting | ✅ PASS |
| TEST-13 | Documentation | ✅ PASS |
| TEST-14 | Git integrity | ✅ PASS |
| TEST-15 | Scope verification | ✅ PASS |

## Implementation Summary

### Files Created

#### Project Configuration
- `pyproject.toml` — Project metadata, dependencies, tool config (Ruff, pytest, MkDocs)
- `.python-version` — Python 3.12
- `.gitignore` — Excludes venv, caches, models, logs, local config
- `LICENSE` — MIT License
- `README.md` — Project overview, quick start
- `CHANGELOG.md` — Version history
- `AGENTS.md` — Agent instructions

#### Source Code
- `src/llm_benchkit/__init__.py` — Package init, version from importlib.metadata
- `src/llm_benchkit/__main__.py` — Module entry point
- `src/llm_benchkit/cli.py` — Typer CLI with `doctor`, `--version`, `--help`

#### Tests
- `tests/test_version.py` — Version consistency tests
- `tests/test_cli.py` — CLI and doctor command tests

#### Documentation (MkDocs Material)
- `mkdocs.yml` — MkDocs configuration
- `docs/index.md` — Home page
- `docs/getting-started.md` — Installation and basic usage
- `docs/architecture.md` — System design
- `docs/benchmarking-methodology.md` — Metrics, reproducibility, isolation, quality
- `docs/roadmap.md` — Task sequence and milestones
- `docs/development/agent-workflow.md` — How agents work on this project
- `docs/development/testing.md` — Test conventions and commands
- `docs/tasks/index.md` — Task index
- `docs/tasks/BENCH-000.md` — This file

#### Configurations
- `configs/README.md` — Configuration directory placeholder

### Key Implementation Details

#### CLI Implementation (`src/llm_benchkit/cli.py`)

**Commands**:
- `--version` / `-v`: Outputs `llm-benchkit 0.1.0`
- `--help`: Shows application description and available commands
- `doctor`: Environment inspection with human-readable and JSON output

**Doctor Output Fields**:
- Application: name, version
- Python: version, implementation
- OS: system, release, version
- CPU: architecture, logical count, physical count (if psutil)
- Tools: llama_server, nvidia_smi, powermetrics (each: name, available, path, version, error)

**Runtime Binary Validation**:
- `--runtime-binary /path/to/llama-server` validates explicit path
- Reports: available, path, version, or error (not found, not executable)

#### Version Management

Single source of truth: `pyproject.toml` `[project.version] = "0.1.0"`

Accessed via:
- `importlib.metadata.version("llm-benchkit")` in `__init__.py`
- Package metadata at install time

#### Documentation Build

```bash
uv run mkdocs build --strict
```

Generates `site/` with Material theme, navigation per `mkdocs.yml`.

## Architecture Decisions

| Decision | Rationale |
|----------|-----------|
| Python 3.12+ | Modern stdlib, performance, typing improvements |
| uv for packaging | Fast, reproducible, lockfile, no global installs |
| src/ layout | Standard, avoids import issues, editable installs |
| Typer + Rich | Type-safe CLI, beautiful terminal output |
| importlib.metadata for version | Single source, no duplication, works at runtime |
| MkDocs Material | Professional docs, search, versioning, no custom JS |
| Ruff for lint/format | Fast, comprehensive, replaces flake8+black+isort |
| MIT License | Permissive, widely compatible, matches spec |

## Deviations from Specification

None. All requested structure and functionality implemented as specified.

## Known Limitations

1. **No psutil in base deps** — Physical CPU count shows `None` if psutil not installed (added in dev extras)
2. **No GPU metrics in doctor** — Only binary availability checked, no NVML/powermetrics queries
3. **No benchmark commands** — `run`, `plan`, `resume`, `rank`, `compare`, `export` not implemented (future tasks)
4. **No configuration system** — YAML/Pydantic config not implemented (BENCH-004)
5. **No results storage** — SQLite not implemented (BENCH-005)
6. **No runtime lifecycle** — Process management not implemented (BENCH-001)

## Remaining Blockers

None for BENCH-000. All acceptance criteria satisfied.

## Operator Validation Commands

```bash
# 1. Dependency reproducibility
uv sync --locked

# 2. CLI help
uv run llm-benchkit --help

# 3. CLI version
uv run llm-benchkit --version

# 4. Module entry point
uv run python -m llm_benchkit --help

# 5. Doctor human-readable
uv run llm-benchkit doctor

# 6. Doctor JSON
uv run llm-benchkit doctor --json

# 7. Runtime binary validation (if binary exists)
uv run llm-benchkit doctor --runtime-binary /media/titan/Workspace/Projects/AI/llama.cpp/build-cuda/bin/llama-server

# 8. Run tests
uv run pytest -q

# 9. Lint and format check
uv run ruff check .
uv run ruff format --check .

# 10. Documentation build
uv run mkdocs build --strict

# 11. Git status
git status --short
git diff --check
```

## Evidence

Located in `tests/evidence/BENCH-000/`:
- `report.md` — This completion report
- `test-results.json` — Pytest JSON output
- `environment.json` — `doctor --json` output
- `commands.log` — Command execution log

## Next Task

**BENCH-001: Runtime Lifecycle** — Requires explicit operator authorization.

Planned scope: Process management for llama-server, health checks, startup/shutdown protocols, stdout/stderr capture, resource reclamation verification.