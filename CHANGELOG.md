# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project structure and configuration
- CLI with `doctor`, `--version`, `--help` commands
- Human-readable and JSON output for `doctor`
- Environment detection (Python, OS, CPU, tools)
- Explicit runtime binary validation
- MkDocs documentation with Material theme
- Test suite with pytest
- Ruff linting and formatting configuration
- Benchmarking methodology documentation
- Project roadmap documentation
- AGENTS.md for agent instructions

## [0.1.0] - 2024-12-14

### Added
- Project initialization (BENCH-000)
- Python package with uv, src layout
- Typer-based CLI entry point
- Version management via importlib.metadata
- MIT license