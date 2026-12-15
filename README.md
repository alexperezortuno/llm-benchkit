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
| `runtime validate` | Validate configuration file and referenced paths |
| `runtime args` | Display effective llama-server argument vector |
| `runtime check` | Execute complete lifecycle: start, wait ready, collect metadata, stop, verify |
| `plan` | Show benchmark execution plan (shortcut for `benchmark plan`) |
| `run` | Execute benchmark run (shortcut for `benchmark run`) |
| `benchmark plan` | Show benchmark execution plan without starting runtime |
| `benchmark run` | Execute complete benchmark lifecycle with evidence persistence |
| `--version` | Show version and exit |
| `--help` | Show help message |

## Runtime Lifecycle Quick Start

```bash
# Create a configuration file (see docs/features/runtime-configuration.md)
cat > config.yaml << 'EOF'
runtime:
  binary: "/path/to/llama-server"
  port: 18060
model:
  name: "test-model"
  path: "/path/to/model.gguf"
parameters:
  context: 4096
  batch: 512
  ubatch: 128
  threads: 4
  gpu_layers: 0
EOF

# Validate configuration
uv run llm-benchkit runtime validate --config config.yaml

# Show effective arguments
uv run llm-benchkit runtime args --config config.yaml

# Run complete lifecycle check
uv run llm-benchkit runtime check --config config.yaml --hold-seconds 5
```

## Benchmark Quick Start

```bash
# Use example configuration (see configs/performance.example.yaml)
# Show execution plan without starting runtime
uv run llm-benchkit plan -c configs/performance.example.yaml --mode quick

# Run benchmark with quick mode (1 warmup + 2 measured, 256 tokens)
uv run llm-benchkit run -c configs/performance.example.yaml --mode quick

# Run full benchmark (1 warmup + 5 measured, 2048 tokens)
uv run llm-benchkit run -c configs/performance.example.yaml --mode full

# Override repetitions from CLI
uv run llm-benchkit run -c configs/performance.example.yaml --repetitions 10

# Enable fingerprinting (SHA256 of binary and model)
uv run llm-benchkit run -c configs/performance.example.yaml --fingerprint
```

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