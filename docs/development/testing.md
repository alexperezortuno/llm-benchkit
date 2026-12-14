# Testing

This document describes the testing conventions and commands for llm-benchkit.

## Test Organization

```
tests/
├── test_cli.py           # CLI command tests
├── test_version.py       # Version consistency tests
├── test_*.py             # Feature-specific tests (future)
├── conftest.py           # Pytest fixtures (future)
└── evidence/
    └── BENCH-XXX/        # Task evidence (per task)
```

## Test Categories

| Category | Marker | Description |
|----------|--------|-------------|
| Unit | `unit` | Single function/class tests |
| Integration | `integration` | Multi-component tests |
| CLI | `cli` | Command-line interface tests |
| Slow | `slow` | Tests > 5 seconds |

## Running Tests

```bash
# All tests (fast)
uv run pytest -q

# Verbose output
uv run pytest -v

# Specific test file
uv run pytest tests/test_cli.py -v

# With markers (future)
uv run pytest -m "unit and not slow"
uv run pytest -m "integration"

# Coverage (future)
uv run pytest --cov=llm_benchkit --cov-report=term-missing
```

## Test Conventions

### Naming

- Test files: `test_<module>.py`
- Test classes: `Test<ClassName>`
- Test functions: `test_<behavior>`

### Structure

```python
def test_<what>_<expected_behavior>() -> None:
    """Brief description of what is tested."""
    # Arrange
    # Act
    # Assert
```

### Assertions

- Use plain `assert` with descriptive messages
- Test one behavior per function
- Prefer `pytest.raises` for exception testing

### Fixtures

- Define in `conftest.py` for shared fixtures
- Use function scope by default
- Session scope for expensive resources

## Current Test Suite (BENCH-000)

### test_version.py

| Test | Purpose |
|------|---------|
| `test_version_format` | Version follows semver (major.minor.patch) |
| `test_version_matches_package_metadata` | `__version__` matches `importlib.metadata` |
| `test_cli_version_output` | `--version` CLI output correct |
| `test_cli_short_version_output` | `-v` CLI output correct |

### test_cli.py

| Test | Purpose |
|------|---------|
| `test_help_command` | `--help` exits 0, shows description and commands |
| `test_version_command` | `--version` outputs version and exits 0 |
| `test_module_entry_point` | `python -m llm_benchkit --help` works |
| `test_doctor_human_readable` | `doctor` produces expected sections |
| `test_doctor_json_output` | `doctor --json` valid JSON, expected structure |
| `test_doctor_explicit_runtime_binary_valid` | Valid binary path accepted |
| `test_doctor_explicit_runtime_binary_nonexistent` | Missing binary reported unavailable |
| `test_doctor_explicit_runtime_binary_not_executable` | Non-executable binary reported correctly |
| `test_doctor_no_ansi_in_json` | JSON output contains no escape sequences |

## Mocking Strategy

- **External commands**: Mock `subprocess.run` for tool detection
- **File system**: Use `tmp_path` fixture for temporary files
- **Environment**: Use `monkeypatch` for env vars
- **Time**: Mock `time.time()` for timing tests (future)

## Cross-Platform Testing

| Platform | Method |
|----------|--------|
| Linux | Native execution in CI |
| macOS | Native execution in CI (future) |
| Windows | Not supported (POSIX assumptions) |

- Clearly distinguish mocked tests from physical hardware validation
- Do not claim physical macOS validation unless actually executed on macOS

## Test Data

- Use `tmp_path` for temporary files
- Create test fixtures inline (no external test data files)
- Model files: never download in tests

## Evidence Generation

Each task must produce evidence in `tests/evidence/BENCH-XXX/`:

```bash
# Run tests with JSON output for evidence
uv run pytest --json-report --json-report-file=tests/evidence/BENCH-XXX/test-results.json -q

# Capture environment
uv run llm-benchkit doctor --json > tests/evidence/BENCH-XXX/environment.json

# Log commands (manual or via wrapper)
```

## Acceptance Test Checklist (BENCH-000)

| Test ID | Description | Command |
|---------|-------------|---------|
| TEST-01 | Environment preflight | Manual verification |
| TEST-02 | Project structure | `ls` verification |
| TEST-03 | Dependency reproducibility | `uv sync --locked` |
| TEST-04 | CLI help | `uv run llm-benchkit --help` |
| TEST-05 | CLI version | `uv run llm-benchkit --version` |
| TEST-06 | Module entry point | `uv run python -m llm_benchkit --help` |
| TEST-07 | Doctor human-readable | `uv run llm-benchkit doctor` |
| TEST-08 | Doctor JSON | `uv run llm-benchkit doctor --json` |
| TEST-09 | Runtime binary validation | `uv run llm-benchkit doctor --runtime-binary ...` |
| TEST-10 | Cross-platform behavior | Mocked tests in test_cli.py |
| TEST-11 | Automated tests | `uv run pytest -q` |
| TEST-12 | Linting/formatting | `uv run ruff check . && uv run ruff format --check .` |
| TEST-13 | Documentation | `uv run mkdocs build --strict` |
| TEST-14 | Git integrity | `git status --short && git diff --check` |
| TEST-15 | Scope verification | Manual verification |

## Continuous Integration (Future)

```yaml
# .github/workflows/test.yml (future)
name: Test
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv sync --locked
      - run: uv run pytest -q
      - run: uv run ruff check .
      - run: uv run ruff format --check .
      - run: uv run mkdocs build --strict
```

## Troubleshooting

### Common Issues

| Issue | Fix |
|-------|-----|
| Import errors | `uv sync --locked` to ensure deps |
| Version mismatch | Check `pyproject.toml` vs `__init__.py` |
| Ruff failures | Run `uv run ruff format .` |
| MkDocs build fails | Check markdown syntax, nav paths |
| Tests hang | Check for infinite loops, missing mocks |

### Debug Commands

```bash
# Verbose test output
uv run pytest -v -s

# Single test with full traceback
uv run pytest tests/test_cli.py::test_doctor_json_output -v --tb=long

# Ruff with details
uv run ruff check . --show-source

# MkDocs with verbose
uv run mkdocs build -v
```