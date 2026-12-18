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
- **Queryable results** — SQLite-backed results store with offline comparison, export, charts and reports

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
| `matrix validate` | Validate a configuration matrix definition |
| `matrix plan` | Show the matrix execution plan without starting a runtime |
| `matrix run` | Execute matrix configurations sequentially |
| `matrix resume` | Resume an interrupted matrix run from its checkpoint |
| `matrix status` | Show the persisted checkpoint state of a matrix run |
| `results init` | Initialize the SQLite results database |
| `results import` | Import runtime, benchmark and matrix evidence into the database |
| `results list` | List normalized records of a kind |
| `results show` | Show a single normalized record |
| `results compare` | Compare two records and classify comparability |
| `results export` | Export query results to JSON, CSV or Markdown |
| `results report` | Generate a standalone HTML or Markdown report |
| `results chart` | Generate an offline SVG chart |
| `context validate` | Validate the context benchmark section (never starts a runtime) |
| `context plan` | Print the deterministic context benchmark plan |
| `context run` | Execute the context benchmark lifecycle |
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

## Configuration Matrix Quick Start

The matrix engine runs several configurations of the same benchmark, one at a
time, with checkpoints so an interrupted run can be resumed.

```bash
# Add a matrix section to a normal configuration file
cat > matrix.yaml << 'EOF'
runtime:
  binary: "/path/to/llama-server"
  port: 18060
model:
  name: "test-model"
  path: "/path/to/model.gguf"
parameters:
  context: 16384
  batch: 512
  ubatch: 128
  threads: 8
  gpu_layers: 99
output:
  directory: "./results"
benchmark:
  mode: "quick"
  prompt: "Summarize the CAP theorem."
matrix:
  name: thread-sweep
  strategy: cartesian
  parameters:
    threads: [4, 8, 16]
  execution:
    max_combinations: 3
    continue_on_failure: true
    cooldown_seconds: 5
    resume: true
EOF

# Validate the definition
uv run llm-benchkit matrix validate -c matrix.yaml

# Show the execution plan without starting a runtime
uv run llm-benchkit matrix plan -c matrix.yaml

# Execute the matrix sequentially
uv run llm-benchkit matrix run -c matrix.yaml

# Execute only the first configuration, then resume the rest
uv run llm-benchkit matrix run -c matrix.yaml --limit 1
uv run llm-benchkit matrix resume --run-id RUN_ID -c matrix.yaml

# Inspect the persisted checkpoint
uv run llm-benchkit matrix status --run-id RUN_ID
```

Exit codes for the matrix commands: `0` success, `1` failure, `2` partial
execution, `130` interruption. See
[Configuration Matrix](docs/features/configuration-matrix.md) for the full
schema, filtering semantics, state machine and resume behavior.

## Results and Reporting Quick Start

Import the evidence produced by earlier tasks into a queryable SQLite database
and compare, export or report on it — no runtime or model is started.

```bash
# Preview what an import would do (never creates the database)
uv run llm-benchkit results import --source results --dry-run --json

# Initialize and import
uv run llm-benchkit results init --db results/benchkit.sqlite3
uv run llm-benchkit results import --source results --db results/benchkit.sqlite3

# List benchmark runs
uv run llm-benchkit results list benchmark --db results/benchkit.sqlite3

# Compare two benchmark runs
uv run llm-benchkit results compare --left 967e005a --right 6a960a91 --kind benchmark --json

# Export and report
uv run llm-benchkit results export benchmark --format csv --db results/benchkit.sqlite3
uv run llm-benchkit results chart --metric generation_throughput -o chart.svg
uv run llm-benchkit results report --format html -o report.html
```

See [Results and Reporting](docs/features/results-and-reporting.md) and
[Results Database](docs/features/results-database.md) for the full command
surface, schema and reconciliation semantics.

## Context Benchmark Quick Start

The context benchmark (BENCH-006) plants one or more target records in a large,
deterministic filler context and scores retrieval with plain string matching —
no external model or LLM judge.

```bash
# Use example configuration (see configs/context.example.yaml)
# Validate the context section and print the plan (never starts a runtime)
uv run llm-benchkit context validate -c configs/context.example.yaml
uv run llm-benchkit context plan -c configs/context.example.yaml --json

# Execute the benchmark lifecycle (starts llama-server)
uv run llm-benchkit context run -c configs/context.example.yaml

# Equivalent via the shared benchmark group
uv run llm-benchkit benchmark plan --suite context -c configs/context.example.yaml
uv run llm-benchkit benchmark run --suite context -c configs/context.example.yaml
```

Modes and case counts: `quick` 4, `standard` 36, `full` 150. See
[Context Benchmark](docs/features/context-benchmark.md) for the full schema,
determinism guarantees and truncation semantics.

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

MVP closed with documented limitations (MVP_CLOSED_WITH_DOCUMENTED_LIMITATIONS).
All six MVP phases (BENCH-000 through BENCH-005) are closed:

- BENCH-000 Project Initialization — ACCEPTED
- BENCH-001 Runtime Lifecycle — ACCEPTED
- BENCH-002 Performance Benchmark — ACCEPTED_WITH_DOCUMENTED_LIMITATIONS
- BENCH-003 Hardware Monitoring — CLOSED_WITH_LIMITATIONS
- BENCH-004 Configuration Matrix — ACCEPTED
- BENCH-005 Results and Reporting — ACCEPTED

BENCH-006 Context Benchmark is IMPLEMENTED and pending operator validation
(AC-49 physical validation against a real model); BENCH-007 through BENCH-011
are pending. See [Roadmap](docs/roadmap.md).

## Contributing

See [Agent Workflow](docs/development/agent-workflow.md) and [Testing](docs/development/testing.md) documentation.