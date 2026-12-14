# Architecture

## Overview

llm-benchkit follows a local-first, hardware-independent architecture designed for reproducible LLM inference benchmarking.

```
┌─────────────────────────────────────────────────────────────┐
│                      llm-benchkit CLI                        │
├─────────────────────────────────────────────────────────────┤
│  Commands: doctor, run, plan, resume, rank, compare, export  │
└─────────────────────────────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  Configuration  │ │   Benchmark     │ │   Results       │
│   Matrix        │ │   Engine        │ │   Storage       │
│  (BENCH-004)    │ │  (BENCH-002)    │ │  (BENCH-005)    │
└─────────────────┘ └────────┬────────┘ └─────────────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
       ┌───────────┐ ┌───────────┐ ┌───────────┐
       │  Runtime  │ │ Hardware  │ │  Quality  │
       │ Lifecycle │ │ Monitor   │ │ Benchmark │
       │(BENCH-001)│ │(BENCH-003)│ │(BENCH-007)│
       └───────────┘ └───────────┘ └───────────┘
```

## Core Principles

1. **Local-first execution** — No cloud dependencies
2. **Reproducible benchmarks** — Full configuration capture
3. **Explicit configuration** — All parameters declared
4. **Hardware-independent core** — Runs on CUDA, Metal, CPU
5. **Sequential execution** — One configuration at a time
6. **No hidden external API dependencies**
7. **No mandatory authentication**
8. **Auditable evidence** — Raw measurements preserved

## Components

### CLI Layer (`src/llm_benchkit/cli.py`)

- Typer-based command interface
- Rich terminal output for humans
- JSON output for automation
- Global options: `--version`, `--help`, `--json`

### Configuration Matrix (BENCH-004)

- YAML-defined benchmark configurations
- Parameter sweeps and grids
- Hardware-specific presets
- LARM export format

### Benchmark Engine (BENCH-002)

- Sequential configuration execution
- Warmup and measurement phases
- Streaming TTFT measurement
- Effective throughput calculation
- Timeout and resource bounds

### Runtime Lifecycle (BENCH-001)

- Process management for llama-server
- Health checks and readiness verification
- Graceful startup/shutdown
- Stdout/stderr capture
- Resource reclamation verification

### Hardware Monitoring (BENCH-003)

- psutil for CPU/RAM
- NVML for NVIDIA GPU metrics
- powermetrics for Apple Silicon
- Sampling during inference
- Peak and average tracking

### Results Storage (BENCH-005)

- SQLite for persistent results
- Run metadata and fingerprints
- Raw measurements preserved
- Failed configurations retained
- Export to JSON/CSV/Markdown

### Quality Benchmarks (BENCH-007/008)

- Code compilation/execution tests
- Tool calling validation
- JSON schema compliance
- Instruction following metrics
- Isolated execution sandbox

## Data Flow

```
Configuration Matrix
        │
        ▼
┌───────────────┐
│  For each     │
│  configuration│
└───────┬───────┘
        │
        ▼
┌───────────────┐     ┌──────────────────┐
│  Start        │────▶│  Warmup requests │
│  Runtime      │     │  (discard)       │
└───────┬───────┘     └──────────────────┘
        │
        ▼
┌───────────────┐     ┌──────────────────┐
│  Execute      │────▶│  Measure:        │
│  Benchmark    │     │  - TTFT          │
│  Requests     │     │  - Prompt TPS    │
│               │     │  - Gen TPS       │
│               │     │  - Latency       │
│               │     │  - Resources     │
└───────┬───────┘     └──────────────────┘
        │
        ▼
┌───────────────┐     ┌──────────────────┐
│  Stop         │────▶│  Verify          │
│  Runtime      │     │  Resource        │
│               │     │  Reclamation     │
└───────┬───────┘     └──────────────────┘
        │
        ▼
┌───────────────┐
│  Persist      │
│  Results      │
└───────────────┘
```

## Target Environments

| Environment | OS | GPU | Runtime |
|-------------|-----|-----|---------|
| Linux CUDA | Pop!_OS 24.04 | NVIDIA RTX 3060 (6GB VRAM) | llama.cpp CUDA |
| macOS Metal | macOS on M4 Pro | Unified 48GB | llama.cpp Metal |
| CPU | Linux/macOS | None | llama.cpp CPU |

## Future Extensions

- **BENCH-006**: Context capacity benchmarking
- **BENCH-009**: Scoring and ranking algorithms
- **BENCH-010**: LARM configuration export
- **BENCH-011**: Cross-platform validation suite

## Related Files

- `src/llm_benchkit/cli.py` — CLI entry point
- `docs/benchmarking-methodology.md` — Metrics and methodology
- `docs/roadmap.md` — Task sequence and milestones