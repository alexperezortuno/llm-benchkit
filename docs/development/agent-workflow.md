# Agent Workflow

This document describes how agents should work on the llm-benchkit project.

## General Principles

1. **Read AGENTS.md first** — It contains the authoritative project instructions
2. **Use project-local skills only** — Do not install global skills
3. **Ponytail skill must remain active** — Do not load twice if already active
4. **Apply KISS, YAGNI, DRY** — Simplest solution that works
5. **English for everything** — Source code, docs, comments, tests, reports

## Task Execution Flow

### 1. Pre-Task Checklist

Before starting any task:

- [ ] Read the task specification (e.g., `docs/tasks/BENCH-XXX.md`)
- [ ] Read AGENTS.md for current policies
- [ ] Check existing implementation files
- [ ] Verify environment: `uv run llm-benchkit doctor --json`
- [ ] Confirm task scope with operator if ambiguous

### 2. During Task

- **Implement only what the task specifies** — No speculative features
- **Write tests alongside implementation** — Test-first when possible
- **Run tests frequently** — `uv run pytest -q`
- **Lint as you go** — `uv run ruff check . && uv run ruff format --check .`
- **Update documentation** — Every new feature needs docs
- **Preserve evidence** — Save results to `tests/evidence/BENCH-XXX/`

### 3. Post-Task Validation

Before declaring a task complete:

- [ ] All acceptance tests pass (TEST-XX)
- [ ] Automated test suite passes
- [ ] Ruff validation passes
- [ ] Documentation builds: `uv run mkdocs build --strict`
- [ ] Evidence directory populated with actual results
- [ ] Completion report generated

## Development Commands

```bash
# Environment
uv sync --locked                    # Reproducible deps
uv run llm-benchkit doctor --json   # Environment snapshot

# Testing
uv run pytest -q                    # All tests
uv run pytest tests/test_xxx.py -v  # Specific test

# Code Quality
uv run ruff check .                 # Lint
uv run ruff format --check .        # Format check
uv run ruff format .                # Auto-format

# Documentation
uv run mkdocs build --strict        # Build check
uv run mkdocs serve                 # Local preview
```

## Skill Usage

### Available Project Skills

| Skill | Purpose | When to Use |
|-------|---------|-------------|
| cavecrew-investigator | Locate code, map codebase | "Where is X defined?", "What calls Y?" |
| cavecrew-builder | 1-2 file surgical edits | Typo fixes, single function changes |
| cavecrew-reviewer | Review diffs, audit files | "Review this PR", "Audit this file" |

### Skill Invocation

```bash
# In agent prompt
skill("cavecrew-investigator")  # Load skill
# Then use subagent
subagent("cavecrew-investigator", "find X", "locate X definition")
```

### Skill Restrictions

- **Do not install global skills**
- **Use project-local skills only**
- **Refuse work outside skill scope** (e.g., builder refuses 3+ files)

## Prohibited Actions

- ❌ Creating Git commits without authorization
- ❌ Advancing to next task without authorization
- ❌ Installing global skills
- ❌ Modifying external projects (llama.cpp, LARM)
- ❌ Introducing unrelated features
- ❌ Silent discarding of failed configurations
- ❌ Reporting unavailable metrics as zero
- ❌ Fabricating missing measurements
- ❌ Claiming physical validation on untested platforms

## Documentation Standards

Every new feature must document:

1. **Purpose** — Why this feature exists
2. **Implementation files** — Relevant source files
3. **Public interfaces** — CLI commands, APIs, config options
4. **Configuration** — YAML/JSON schema, env vars
5. **Usage examples** — Copy-pasteable commands
6. **Expected behavior** — Normal operation
7. **Error handling** — Failure modes, exit codes
8. **Tests** — Test file locations, what they verify
9. **Known limitations** — What doesn't work yet
10. **Troubleshooting** — Common issues, fixes
11. **Related task IDs** — BENCH-XXX references

## Communication Style

Follow the caveman communication protocol (defined in AGENTS.md):

- Answer first, then reason, then next step
- Kill ceremony: no greetings, hedging, pleasantries
- Short words: "fix" not "implement a solution for"
- One idea per sentence, 20 words max
- Payload verbatim: code, commands, paths, errors exact
- No text between routine tool calls

## Evidence Format

Each task creates `tests/evidence/BENCH-XXX/`:

```
report.md           # Structured completion report
test-results.json   # Machine-readable test results
environment.json    # Execution environment snapshot
commands.log        # All commands with exit codes
```

Test result statuses: `PASS`, `FAIL`, `BLOCKED`, `NOT_APPLICABLE`, `NOT_EXECUTED`

## Getting Help

- Check existing feature documentation first
- Use `cavecrew-investigator` for code location questions
- Ask operator for scope clarifications
- Do not assume — verify against AGENTS.md