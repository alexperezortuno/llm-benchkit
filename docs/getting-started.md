# Getting Started

## Installation

### Prerequisites

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for dependency management
- Git

### Setup

```bash
# Clone the repository
git clone https://github.com/llm-benchkit/llm-benchkit.git
cd llm-benchkit

# Sync dependencies (creates .venv and uv.lock)
uv sync --locked

# Verify installation
uv run llm-benchkit --help
uv run llm-benchkit --version
```

## Basic Usage

### Environment Inspection

The `doctor` command inspects your execution environment and reports available tools:

```bash
# Human-readable output
uv run llm-benchkit doctor

# Machine-readable JSON output
uv run llm-benchkit doctor --json
```

### Explicit Runtime Binary Validation

Validate a specific llama-server binary:

```bash
uv run llm-benchkit doctor --runtime-binary /path/to/llama-server
uv run llm-benchkit doctor --runtime-binary /path/to/llama-server --json
```

## Development Setup

```bash
# Install development dependencies
uv sync --locked --extra dev

# Run tests
uv run pytest -q

# Lint and format check
uv run ruff check .
uv run ruff format --check .

# Format code
uv run ruff format .

# Build documentation
uv run mkdocs build --strict

# Serve documentation locally
uv run mkdocs serve
```

## Project Structure

```
llm-benchkit/
├── src/llm_benchkit/     # Main package
├── tests/                # Test suite
├── docs/                 # Documentation
├── configs/              # Configuration templates (future)
├── pyproject.toml        # Project configuration
└── uv.lock               # Locked dependencies
```

## Next Steps

- Read the [Architecture](architecture.md) document
- Review the [Benchmarking Methodology](benchmarking-methodology.md)
- Check the [Roadmap](roadmap.md) for planned features