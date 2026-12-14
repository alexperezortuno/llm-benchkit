# llm-benchkit

Local-first benchmarking toolkit for evaluating and optimizing local Large Language Model inference configurations.

## Purpose

Determine which runtime configuration provides the best balance between:

- Inference performance
- Prompt processing performance
- Context capacity
- Memory consumption
- Hardware utilization
- Code generation quality
- Tool calling reliability
- Runtime stability
- Resource efficiency

## Features

- **Local-first execution** — No cloud dependencies, no mandatory authentication
- **Reproducible benchmarks** — Full configuration capture, persistent results
- **Hardware-independent core** — Runs on Linux CUDA, macOS Metal, and CPU-only environments
- **Explicit configuration** — All parameters declared, no hidden defaults
- **Sequential execution** — One configuration at a time by default
- **Auditable evidence** — Raw measurements preserved, failed configurations never silently discarded

## Installation

```bash
# Using uv (recommended)
uv sync --locked
uv run llm-benchkit --help

# Or install in development mode
uv pip install -e ".[dev]"
```

## Quick Start

```bash
# Check environment and available tools
uv run llm-benchkit doctor

# Check version
uv run llm-benchkit --version

# JSON output for automation
uv run llm-benchkit doctor --json
```

## Commands

| Command | Description |
|---------|-------------|
| `doctor` | Inspect execution environment and report available tools |
| `--version` | Show version and exit |
| `--help` | Show help message |

## Documentation

Build and serve documentation locally:

```bash
uv run mkdocs build --strict
uv run mkdocs serve
```

## Development

```bash
# Run tests
uv run pytest -q

# Lint and format check
uv run ruff check .
uv run ruff format --check .

# Format code
uv run ruff format .
```

## License

MIT License — see [LICENSE](LICENSE) for details.

## Project Status

Early alpha. See [Roadmap](docs/roadmap.md) for planned tasks.

## Contributing

See [Agent Workflow](docs/development/agent-workflow.md) and [Testing](docs/development/testing.md) documentation.