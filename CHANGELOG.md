# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Runtime lifecycle management (BENCH-001)
- LlamaCppRuntime: deterministic process lifecycle manager
- POSIX process groups with signal escalation (SIGINT → SIGTERM → SIGKILL)
- Health endpoint polling for readiness detection
- Metadata collection from /props and /v1/models endpoints
- Cleanup verification: process exit, process group, port release
- Per-run evidence persistence (JSON + Markdown)
- CLI commands: `runtime validate`, `runtime args`, `runtime check`
- Custom exception hierarchy for precise error handling
- Runtime configuration system (Pydantic v2, YAML, env expansion)
- GGUF shard validation for split models
- Managed flag conflict detection for extra_args
- 76 automated tests covering all lifecycle scenarios
- Feature documentation: runtime-configuration.md, runtime-lifecycle.md
- Task documentation: BENCH-001.md
- Ruff compliance: 0 violations

## [0.1.0] - 2024-12-14

### Added
- Project initialization (BENCH-000)
- Python package with uv, src layout
- Typer-based CLI entry point
- Version management via importlib.metadata
- MIT license