# BENCH-006: Context Benchmark

## Status: IMPLEMENTED / AUTOMATED_VALIDATION_PASS / HUMAN_VALIDATION_PENDING

**Implementation Date**: 2026-12-16
**Automated Validation**: AUTOMATED_VALIDATION_PASS — 448 automated tests
passed (397 baseline + 51 new); 49 of 50 criteria verified.
**Human Validation**: HUMAN_VALIDATION_PENDING — AC-49 (physical validation
against a real model) requires operator execution on target hardware.
**Final State**: Pending operator validation.

> Derivation note: the acceptance criteria below are **derived** from the task
> summary requirements, not copied verbatim from an operator-authored
> specification. The original 50-criteria list existed only in the summarized
> prompt; the criteria reconstructed here cover the same required behaviors.

## Objective

Implement a deterministic single- and multi-needle retrieval benchmark for
local llama.cpp models. The benchmark plants one or more target records in a
large, deterministic filler context, asks the model to retrieve them, and
scores retrieval with plain string matching. It provides token-budget planning,
context-capacity validation and truncation detection, and integrates with the
BENCH-004 matrix configuration surface and the BENCH-005 results database.

## Scope

### In Scope

- Deterministic synthetic dataset generation from an explicit seed
- Single- and multi-needle retrieval evaluation (no external LLM judge)
- Token-budget planning with bounded fitting
- Context-capacity validation and truncation classification
- `quick` / `standard` / `full` modes with documented case counts
- `benchmark.context` YAML section, backward compatible
- CLI `context validate|plan|run` + `benchmark plan|run --suite context`
- Results import/query integration (schema v2)
- Automated tests, documentation, task evidence

### Out of Scope

- Physical model execution (separate operator step, AC-49)
- Code-quality, agent and scoring benchmarks (BENCH-007/008/009)
- Scheduling the context suite inside a matrix run (future extension)
- LARM integration (BENCH-010)
- Cross-platform validation (BENCH-011)
- Git commits (prohibited without explicit authorization)

## Architecture

```
src/llm_benchkit/context/
    __init__.py      Public exports
    models.py        ContextConfig, mode defaults, result models
    dataset.py       Deterministic dataset generator
    assembler.py     Prompt assembly, token-budget fitting, needle offsets
    capacity.py      Context-capacity validation, truncation classification
    evaluation.py    Deterministic string-match scoring
    planner.py       Plan generation without a runtime
    runner.py        Runtime lifecycle + per-case orchestration
    evidence.py      Evidence directory persistence
    cli.py           Typer sub-application (context_app)
```

### Architectural Decisions

| Decision | Rationale |
|----------|-----------|
| Dataset generated from an explicit seed with a dedicated `random.Random` | Byte-identical across runs; never mutates global state |
| `stable_fingerprint` uses `sort_keys` JSON + SHA-256 | No reliance on process-randomized hash |
| Filler prose is lowercase-only | Uppercase project names and `XXXX-XXXX` identifiers can never collide with filler |
| Identifier alphabet excludes `0 O 1 I l` | Unambiguous visual retrieval |
| Token counts from a tokenizer; character heuristic only for estimates | Estimates never reported as exact; missing counts stay `null` |
| Needle offsets always `derived`, never `exact` | Prefix tokenized whole; boundary tokens are ambiguous |
| Over-budget cases skipped, never executed truncated | No silent truncation; skip reason recorded |
| Scoring is local string matching | Deterministic; no external judge or network |
| Results use schema v2 migration (additive) | v1 databases upgrade in place; nothing rewritten |

## Acceptance Criteria

| ID | Criterion |
|----|-----------|
| AC-01 | Existing 397 regression tests still pass |
| AC-02 | No new lint findings (53) and no new unformatted files (2) |
| AC-03 | `uv sync --locked`, `mkdocs build --strict`, `git diff --check` pass |
| AC-04 | No Git commit is created; only BENCH-006 files change |
| AC-05 | Existing YAML without `benchmark.context` still loads |
| AC-06 | `benchmark.context` validates and rejects unknown keys |
| AC-07 | Quick/standard/full produce exactly 4/36/150 logical cases |
| AC-08 | Mode precedence is CLI > YAML > mode defaults > common defaults |
| AC-09 | Empty targets, out-of-range positions, multi-needle < 2 rejected |
| AC-10 | Sampling parameters are shared with the parent benchmark section |
| AC-11 | A fixed seed and generator version yield an identical dataset |
| AC-12 | Distinct seeds yield distinct dataset fingerprints |
| AC-13 | Needle identifiers match the `XXXX-XXXX` unambiguous alphabet |
| AC-14 | Filler prose is lowercase-only and cannot contain a needle |
| AC-15 | Multi-needle cases use distinct projects and identifiers |
| AC-16 | Dataset generation never uses a process-randomized hash |
| AC-17 | Dataset generation uses a dedicated RNG, not global random state |
| AC-18 | The dataset manifest records generator version and seed |
| AC-19 | Without a tokenizer, token counts are estimates, never exact |
| AC-20 | With a tokenizer, the prompt fits within the token tolerance |
| AC-21 | The fitting loop is bounded by `MAX_FITTING_ITERATIONS` |
| AC-22 | Needle offsets are recorded as `derived`, never `exact` |
| AC-23 | Fixed-sections-exceeding-target is reported as a fitting error |
| AC-24 | Capacity check reports fit/overflow and unavailable context distinctly |
| AC-25 | Parallel sequences divide the effective capacity |
| AC-26 | Truncation precedence: native > prompt > limit > natural > unknown |
| AC-27 | Over-budget cases are skipped with a reason, never run truncated |
| AC-28 | Single-needle exact-match answers score `exact_match` |
| AC-29 | Single-needle identifiers embedded in prose still count correct |
| AC-30 | Multi-needle JSON-object answers score complete and exact |
| AC-31 | Partial multi-needle retrieval reports per-needle counts |
| AC-32 | Normalization is whitespace-strip only (documented policy) |
| AC-33 | Evaluation is deterministic and uses no external judge |
| AC-34 | `context validate` and `context plan` never start a runtime |
| AC-35 | The plan breakdown matches the cartesian product exactly |
| AC-36 | `benchmark plan|run --suite context` route to the context runner |
| AC-37 | `context run` reuses `LlamaCppRuntime` and `LlamaCppClient` |
| AC-38 | Evidence writes plan, dataset-manifest, cases, context.json, report.md |
| AC-39 | Schema v2 migration adds context tables; v1 upgrades in place |
| AC-40 | Context evidence imports; re-import is idempotent |
| AC-41 | Context runs and cases are queryable via `results list|show` |
| AC-42 | Missing metrics are preserved as `NULL`, never reported as zero |
| AC-43 | Import preserves nulls and distinguishes unavailable from zero |
| AC-44 | `docs/features/context-benchmark.md` covers the required sections |
| AC-45 | `docs/tasks/BENCH-006.md` and the task index are updated |
| AC-46 | AGENTS.md, README.md, CHANGELOG.md, roadmap.md, mkdocs.yml updated |
| AC-47 | `tests/evidence/BENCH-006/` contains the required evidence files |
| AC-48 | Evidence reflects actual observed results |
| AC-49 | Physical validation against a real model (operator step) |
| AC-50 | Final report lists implementation, ACs, files, gates, commands |

## Implementation Plan

See `docs/features/context-benchmark.md` for file-level details.

## Testing Strategy

- `tests/test_context.py` — models, dataset determinism, assembly, evaluation,
  capacity/truncation, planning, CLI.
- `tests/test_context_results.py` — schema v2, repository, importer, query.
- Full regression suite must keep passing (397 baseline + 51 new = 448).

## Evidence

`tests/evidence/BENCH-006/` — see `report.md` for the completion report and
`physical-validation-procedure.md` for the operator validation steps.

## Related Files

- [Context Benchmark feature doc](../features/context-benchmark.md)
- [Task Index](index.md)
- [Roadmap](../roadmap.md)
- `src/llm_benchkit/context/` — implementation
- `src/llm_benchkit/results/` — schema v2 and importer integration
- `src/llm_benchkit/benchmark/models.py` — `context` field and `CONTEXT` suite
- `src/llm_benchkit/cli.py` — `context` group and suite routing
