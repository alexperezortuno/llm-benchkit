# BENCH-004: Configuration Matrix

## Status: IMPLEMENTED / AUTOMATED_VALIDATION_PASS / PHYSICAL_VALIDATION_PASS / ACCEPTED

**Implementation Date**: 2026-12-15
**Automated Validation**: AUTOMATED_VALIDATION_PASS
**Physical Validation**: PHYSICAL_VALIDATION_PASS (operator revalidation run `bench-004-physical-1be5bcfe2885-69e29d65`)
**Final State**: ACCEPTED

## Objective

Implement a deterministic, resumable configuration matrix execution engine for
llm-benchkit. The engine generates, validates, filters and sequentially
executes multiple llama.cpp configurations using the existing runtime
lifecycle and performance benchmark components.

## Scope

### In Scope

- Matrix configuration schema (`matrix` section, optional)
- Deterministic Cartesian product generation
- Explicit configuration lists
- Parameter validation
- Include and exclude rules
- Configuration deduplication
- Stable SHA-256 configuration identifiers
- Execution planning without runtime startup
- Sequential execution
- Failure handling
- Persistent atomic checkpoints
- Resume support with explicit retry
- Execution limits
- Matrix evidence
- CLI commands
- Automated tests
- MkDocs documentation

### Out of Scope

- Ranking, scoring or automatic optimization
- A new benchmark engine
- Parallel model execution
- SQLite storage
- Dashboards and comparative charts
- LARM integration
- Model downloads or physical inference execution

## Architecture

```
src/llm_benchkit/matrix/
    __init__.py      Public exports
    models.py        Schema, states, overrides, identifiers, fingerprints
    generator.py     Cartesian and explicit candidate generation
    planner.py       Filtering, deduplication, validation, execution plan
    runner.py        Sequential execution, failure handling, checkpoints
    checkpoint.py    Atomic checkpoint storage, locking, resume checks
    evidence.py      Matrix evidence artifacts and Markdown report
```

### Architectural Decisions

| Decision | Rationale |
|----------|-----------|
| Matrix lives in an optional `matrix` YAML section | Existing configurations stay byte-for-byte compatible (AC-02) |
| The runtime `ParametersConfig` schema is the source of truth | Effective configurations are validated by the same rules as standalone runs |
| Planning reuses `LlamaCppRuntime.build_args()` | Matrix arguments always match `runtime args` (AC-12) |
| Execution reuses `BenchmarkRunner` | Original benchmark evidence and metric definitions are preserved (AC-14, AC-28) |
| SHA-256 identifiers over the baseline fingerprint plus overrides | Deterministic, stable, excludes transient metadata (AC-09) |
| `hash()` is never used for persistent identifiers | Python hash randomization would break reproducibility |
| Generation limits are checked before materializing the product | An oversized matrix is rejected, never silently truncated (AC-10) |
| `--limit` restricts execution only | The matrix definition stays unchanged; pending configurations remain `PENDING` (AC-18) |
| Exclusion rules match all specified fields | Deterministic, predictable filter semantics (AC-07) |
| Explicit strategy exists for hand-picked configurations | Avoids generating unnecessary combinations |
| Grouped KV cache overrides are a first-class concept | `cache_type_k` and `cache_type_v` must change together (AC-06) |
| Atomic checkpoint writes via temp file plus rename | A crash never leaves a partial checkpoint (AC-19) |
| Exclusive lock file per run ID | Prevents concurrent execution or resume (AC-24) |
| Resume verifies both fingerprints | A changed definition would silently produce a different plan (AC-22) |
| Stale `RUNNING` states become `INTERRUPTED` | Conservative recovery; no unrelated process is adopted or killed (AC-25) |
| Unverified cleanup stops the matrix | A stale runtime may still own the port (AC-17) |
| Monitoring is an optional reference | The matrix stays operational without BENCH-003 (AC-29) |
| No scoring or ranking | The operator selects the next baseline manually |

## Acceptance Criteria

| ID | Criterion | Status | Evidence |
|----|-----------|--------|----------|
| AC-01 | Existing available regression tests pass | PASS | `tests/test_matrix.py`, `tests/test_matrix_execution.py`; 265 passed, 0 failed |
| AC-02 | Existing YAML configurations remain compatible | PASS | `test_existing_yaml_without_matrix_still_loads` |
| AC-03 | Matrix schema rejects invalid definitions | PASS | `test_rejects_*` (12 cases) |
| AC-04 | Cartesian generation produces the expected combinations | PASS | `test_cartesian_product_size` |
| AC-05 | Explicit strategy produces the expected configurations | PASS | `test_explicit_strategy_produces_requested_configurations` |
| AC-06 | Grouped parameter overrides are supported | PASS | `test_grouped_overrides_change_together` |
| AC-07 | Include and exclude rules behave deterministically | PASS | `test_exclusion_rule_matches_all_specified_fields` |
| AC-08 | Duplicate effective configurations are removed | PASS | `test_duplicate_effective_configurations_removed` |
| AC-09 | Configuration IDs are deterministic | PASS | `test_configuration_ids_are_deterministic` |
| AC-10 | Excessive matrix sizes are rejected safely | PASS | `test_oversized_cartesian_product_rejected` |
| AC-11 | Planning never starts a runtime or executes inference | PASS | `test_planning_does_not_start_runtime` |
| AC-12 | Effective runtime arguments reuse existing lifecycle logic | PASS | `test_effective_runtime_args_use_lifecycle_builder` |
| AC-13 | Configurations execute sequentially | PASS | `test_configurations_execute_sequentially` |
| AC-14 | Successful configurations preserve original benchmark evidence | PASS | `test_successful_configuration_preserves_benchmark_evidence`; `test_fix_resume_preserves_previous_successful_metrics`, `test_fix_evidence_sources_agree` |
| AC-15 | Failed configurations preserve error evidence | PASS | `test_failed_configuration_preserves_error` |
| AC-16 | Continue-on-failure behavior is respected | PASS | `test_continue_on_failure_runs_remaining_configurations` |
| AC-17 | Unverified runtime cleanup prevents subsequent execution | PASS | `test_unverified_cleanup_is_recorded` |
| AC-18 | Execution limits preserve pending configurations | PASS | `test_execution_limit_preserves_pending_configurations` |
| AC-19 | Checkpoints are persisted atomically | PASS | `test_checkpoint_saved_atomically`; `test_fix_limited_execution_persists_complete_metrics`, `test_fix_legacy_checkpoint_remains_readable` |
| AC-20 | Resume does not rerun successful configurations | PASS | `test_resume_does_not_rerun_successful_configurations`; `test_fix_resume_does_not_repeat_successful_configurations`, `test_fix_attempt_history_unchanged_for_completed_configurations` |
| AC-21 | Explicit retries preserve attempt history | PASS | `test_retry_failed_preserves_attempt_history` |
| AC-22 | Incompatible configuration changes are detected | PASS | `test_incompatible_definition_detected` |
| AC-23 | Corrupted checkpoints are rejected safely | PASS | `test_corrupted_checkpoint_rejected` |
| AC-24 | Concurrent execution of the same matrix is prevented | PASS | `test_concurrent_lock_is_rejected` |
| AC-25 | Interruption preserves completed evidence | PASS | `test_interruption_marks_configuration_interrupted` |
| AC-26 | Matrix results reference individual benchmark results | PASS | `test_matrix_results_reference_benchmark_results`; `test_fix_evidence_sources_agree` |
| AC-27 | JSON output is valid and machine-readable | PASS | `test_cli_matrix_plan_json` |
| AC-28 | Existing performance metric definitions are preserved | PASS | `test_metrics_use_benchmark_definitions`; `test_fix_generated_tokens_use_mean_per_sample_semantics`, `test_fix_missing_metrics_have_explicit_reason` |
| AC-29 | Matrix execution works without hardware monitoring | PASS | `test_execution_works_without_monitoring` |
| AC-30 | Documentation builds successfully with MkDocs strict mode | PASS | `mkdocs build --strict` |
| AC-31 | No new lint or formatting regressions are introduced | PASS | `ruff check .`, `ruff format --check .` |
| AC-32 | Operator physical validation is completed successfully | PASS | Matrix run `bench-004-physical-1be5bcfe2885-69e29d65` (Qwen4-35B-A3B, quick): both configurations SUCCESS, cleanup verified, no residual runtime |
| AC-33 | No unauthorized changes or executions occurred | PASS | `git status --short`, command log |

## CLI Commands

| Command | Description |
|---------|-------------|
| `matrix validate -c CONFIG` | Validate the matrix definition |
| `matrix plan -c CONFIG` | Show the execution plan without starting a runtime |
| `matrix run -c CONFIG` | Execute the matrix sequentially |
| `matrix run -c CONFIG --limit N` | Execute at most N configurations |
| `matrix resume --run-id RUN_ID -c CONFIG` | Resume an interrupted run |
| `matrix resume --run-id RUN_ID -c CONFIG --retry-failed` | Resume and retry failed configurations |
| `matrix status --run-id RUN_ID` | Show the persisted checkpoint state |

Exit codes: `0` success, `1` failure, `2` partial execution, `130` interruption.

## Physical Validation Procedure

The full operator procedure is in
`tests/evidence/BENCH-004/physical-validation-procedure.md` in the repository.

Summary:

```bash
# 1. Validate the matrix
uv run llm-benchkit matrix validate -c configs/bench-004-physical.yaml --json

# 2. Generate the execution plan
uv run llm-benchkit matrix plan -c configs/bench-004-physical.yaml --json

# 3. Execute only the first configuration
uv run llm-benchkit matrix run -c configs/bench-004-physical.yaml --limit 1 --json

# 4. Inspect the checkpoint
uv run llm-benchkit matrix status --run-id RUN_ID --json

# 5. Resume the remaining configuration
uv run llm-benchkit matrix resume --run-id RUN_ID -c configs/bench-004-physical.yaml --json

# 6. Verify both benchmark results
# 7. Verify the first successful configuration was not repeated
# 8. Verify runtime cleanup
```

## Physical Validation Results

Operator revalidation completed 2026-12-16 with matrix run
`bench-004-physical-1be5bcfe2885-69e29d65` (model Qwen4-35B-A3B, benchmark
mode `quick`).

| Metric | threads=4 | threads=8 |
|--------|-----------|-----------|
| State | SUCCESS | SUCCESS |
| Attempts | 1 | 1 |
| Benchmark run ID | 967e005a | 6a960a91 |
| Runtime run ID | 48ec712f | 304b9a41 |
| Generation throughput | 24.838028430990192 | 19.906071986184024 |
| Prompt throughput | 26.073891341754482 | 21.297652778225135 |
| TTFT ms | 1057.762629003264 | 1196.1751484923298 |
| End-to-end ms | 11544.53319899767 | 13994.155471496924 |
| Duration seconds | 114.07069141599641 | 177.72499700599292 |
| Reported generated tokens | 256 | 256 |
| Metrics reason | null | null |
| Cleanup verified | true | true |

Lifecycle: limited execution exited `2` (partial), resume exited `0`, final
matrix state `SUCCESS`. Both configurations retained valid individual
timestamps; no residual `llama-server` processes or listeners on port `18060`
were observed.

## Evidence

| File | Content |
|------|---------|
| `tests/evidence/BENCH-004/report.md` | Implementation and acceptance report |
| `tests/evidence/BENCH-004/acceptance-results.json` | Per-criterion results |
| `tests/evidence/BENCH-004/test-results.json` | Machine-readable test results |
| `tests/evidence/BENCH-004/environment.json` | Execution environment snapshot |
| `tests/evidence/BENCH-004/commands.log` | Commands executed with exit codes |
| `tests/evidence/BENCH-004/matrix-generation-results.json` | Generation, filtering and identifier evidence |
| `tests/evidence/BENCH-004/simulated-execution-results.json` | Simulated sequential execution evidence |
| `tests/evidence/BENCH-004/resume-verification.json` | Resume and retry evidence |
| `tests/evidence/BENCH-004/fix-report.md` | BENCH-004.FIX defect report and remediation |
| `tests/evidence/BENCH-004/fix-test-results.json` | Machine-readable BENCH-004.FIX regression results |
| `tests/evidence/BENCH-004/physical-reconciliation.json` | Read-only recovery of physical matrix metrics |
| `tests/evidence/BENCH-004/physical-validation-procedure.md` | Operator validation procedure |

## Known Limitations

- No scoring, ranking or automatic optimization.
- No parallel execution.
- No SQLite storage; checkpoints are filesystem based.
- Grouped overrides cover the KV cache type pair only.
- Monitoring telemetry is referenced, not aggregated by the matrix engine.
- The matrix run identifier combines the matrix name, the definition
  fingerprint and a random execution token. `--run-id` overrides it.
- The `resume` command needs the original configuration file.

## BENCH-004.FIX: Result Persistence and Resume Integrity

The physical validation run exposed three defects in the first implementation.
This section records the root cause and the correction for each.

| Fix | Defect | Root cause | Correction |
|-----|--------|------------|------------|
| FIX-01 | Resume lost measured results for completed configurations | The checkpoint stored state and attempt history but not per-configuration metrics, timestamps or duration | `MatrixCheckpointData` now carries `configuration_results`; `_restore_checkpoint_state` restores them and never reruns a completed configuration |
| FIX-02 | Resume did not persist results for newly executed configurations | The result fields were written to the in-memory plan but never to the checkpoint | `_build_checkpoint` persists each configuration's `result_record()`; missing statistics get an explicit `metrics_reason` |
| FIX-03 | Matrix `created_at` was regenerated on resume; `completed_at` was absent | `MatrixPlan.created_at` defaulted to `now()` on every plan, and the checkpoint had no completion field | `created_at` is restored from the checkpoint; `completed_at` is recorded at a terminal state |
| FIX-04 | Independent executions of the same definition collided in one run directory | `_default_run_id` used only the name and definition fingerprint | The identifier now appends a random execution token; resume preserves the original ID and a fresh run refuses to overwrite existing evidence |
| FIX-05 | Historical physical metrics were not reflected in the matrix results | Metrics were only recoverable from the original benchmark artifacts | Read-only reconciliation recovered them without modifying any historical evidence |
| FIX-06 | No regression coverage for the defects | — | 18 focused regression tests in `tests/test_matrix_execution.py` |
| FIX-07 | Documentation and acceptance records described the old behaviour | — | `configuration-matrix.md`, `BENCH-004.md`, `CHANGELOG.md` and the acceptance evidence updated |

No model was loaded and no llama-server was started to fix these defects; all
verification used the fake benchmark runner.

## Related Files

- [Configuration Matrix Feature](../features/configuration-matrix.md)
- [Runtime Lifecycle](../features/runtime-lifecycle.md)
- [Performance Benchmark](../features/performance-benchmark.md)
- [Roadmap](../roadmap.md)
