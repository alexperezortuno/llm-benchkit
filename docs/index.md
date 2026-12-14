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

## Quick Start

```bash
# Check environment
uv run llm-benchkit doctor

# Check version
uv run llm-benchkit --version

# JSON output for automation
uv run llm-benchkit doctor --json
```

## Documentation

| Section | Description |
|---------|-------------|
| [Getting Started](getting-started.md) | Installation and basic usage |
| [Architecture](architecture.md) | System design and components |
| [Benchmarking Methodology](benchmarking-methodology.md) | Metrics, reproducibility, isolation, comparability |
| [Roadmap](roadmap.md) | Planned tasks and milestones |

## Development

| Section | Description |
|---------|-------------|
| [Agent Workflow](development/agent-workflow.md) | How agents should work on this project |
| [Testing](development/testing.md) | Test conventions and commands |

## Tasks

| Task | Title | Status |
|------|-------|--------|
| BENCH-000 | Project Initialization | ✅ Complete |
| BENCH-001 | Runtime Lifecycle | 🔄 Planned |
| BENCH-002 | Performance Benchmark | 🔄 Planned |
| BENCH-003 | Hardware Monitoring | 🔄 Planned |
| BENCH-004 | Configuration Matrix | 🔄 Planned |
| BENCH-005 | Results and Reporting | 🔄 Planned |
| BENCH-006 | Context Benchmark | 🔄 Planned |
| BENCH-007 | Code Quality Benchmark | 🔄 Planned |
| BENCH-008 | Agent Benchmark | 🔄 Planned |
| BENCH-009 | Scoring and Ranking | 🔄 Planned |
| BENCH-010 | LARM Integration | 🔄 Planned |
| BENCH-011 | Cross-platform Validation | 🔄 Planned |

## License

MIT License — see [LICENSE](https://github.com/llm-benchkit/llm-benchkit/blob/main/LICENSE) for details.