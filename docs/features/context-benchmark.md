# Context Benchmark

## Purpose

The context benchmark (BENCH-006) evaluates how reliably a local llama.cpp
model retrieves a small number of planted facts ("needles") from a large,
deterministic filler context. It measures retrieval accuracy as the requested
prompt grows, and it classifies truncation and context-overflow conditions.

It exists to answer one question: *at which context size does this model stop
reliably retrieving a single fact or a set of facts?* It is a local,
deterministic, offline workload: the dataset is generated from an explicit
seed, scoring is plain string matching, and no external model, service or LLM
judge is involved.

The benchmark deliberately does **not** measure code-generation quality
(BENCH-007), tool-calling reliability (BENCH-008) or produce a final score or
ranking (BENCH-009).

## Relevant Implementation Files

| File | Responsibility |
|------|----------------|
| `src/llm_benchkit/context/models.py` | `ContextConfig`, mode defaults, case/result/statistics models |
| `src/llm_benchkit/context/dataset.py` | Deterministic synthetic dataset generator |
| `src/llm_benchkit/context/assembler.py` | Prompt assembly, token-budget fitting, needle offsets |
| `src/llm_benchkit/context/capacity.py` | Context-capacity validation, truncation classification |
| `src/llm_benchkit/context/evaluation.py` | Deterministic string-match scoring |
| `src/llm_benchkit/context/planner.py` | Plan generation without a runtime |
| `src/llm_benchkit/context/runner.py` | Runtime lifecycle + per-case orchestration |
| `src/llm_benchkit/context/evidence.py` | Evidence directory persistence |
| `src/llm_benchkit/context/cli.py` | Typer sub-application (`context_app`) |

## Public Interfaces

The package exports a small, stable API from `llm_benchkit.context`:

| Name | Kind | Purpose |
|------|------|---------|
| `ContextConfig` | model | Validated context workload shape |
| `resolve_context_config` | function | Mode-default + YAML + CLI precedence |
| `case_count_for` | function | Logical case count for a resolved config |
| `DatasetGenerator` | class | Deterministic case/needle/filler generation |
| `PromptAssembler` | class | Token-budget fitting and needle placement |
| `validate_context_capacity` | function | Prompt-plus-budget fit check |
| `detect_truncation` | function | Truncation classification |
| `evaluate_retrieval` | function | Deterministic per-case scoring |
| `ContextPlanner` | class | Plan generation without a runtime |
| `ContextRunner` | class | Full benchmark orchestration |
| `ContextResult` / `ContextStatistics` | models | Result and aggregate statistics |
| `RetrievalMode` / `TruncationStatus` / `PositionVerification` | enums | Status vocabulary |

## Configuration

The context benchmark is configured under the shared `benchmark` section. The
`suite` selects the context runner; the nested `context` block carries the
deterministic workload shape:

```yaml
benchmark:
  suite: context
  mode: standard
  max_tokens: 128
  context:
    target_prompt_tokens: [2048, 4096, 8192]
    needle_positions: [0.10, 0.50, 0.90]
    retrieval_modes: [single, multi]
    multi_needle_count: 3
    repetitions: 2
    dataset_seed: 42
    token_tolerance: 32
    context_safety_margin: 64
    max_cases: 100
```

Sampling parameters (`max_tokens`, `temperature`, `top_p`, `top_k`,
`repeat_penalty`, `seed`, `cache_prompt`, `ignore_eos`, `request_timeout`) live
in the parent `benchmark` section and are shared with the performance
benchmark. The `context` block is optional; when absent, mode defaults apply.

The `context` block uses `extra: forbid`: unknown keys are rejected.

### Mode defaults

| Mode | Prompt targets | Positions | Modes | Repetitions | Logical cases |
|------|---------------|-----------|-------|-------------|---------------|
| `quick` | 2048, 4096 | 0.10, 0.90 | single | 1 | 4 |
| `standard` | 2048, 4096, 8192 | 0.10, 0.50, 0.90 | single, multi | 2 | 36 |
| `full` | 2048, 4096, 8192, 16384, 32768 | 0.05, 0.25, 0.50, 0.75, 0.95 | single, multi | 3 | 150 |

Precedence (highest to lowest): CLI overrides, explicit YAML `context` values,
selected mode defaults, built-in common defaults.

## Usage

```bash
# Validate the context section (never starts a runtime)
uv run llm-benchkit context validate -c configs/context.example.yaml

# Print the deterministic plan
uv run llm-benchkit context plan -c configs/context.example.yaml --json

# Execute the benchmark lifecycle
uv run llm-benchkit context run -c configs/context.example.yaml

# Equivalent via the shared benchmark group
uv run llm-benchkit benchmark plan --suite context -c configs/context.example.yaml
uv run llm-benchkit benchmark run --suite context -c configs/context.example.yaml
```

`validate` and `plan` never start a runtime. `run` reuses the BENCH-001 runtime
lifecycle and the BENCH-002 inference client; it starts `llama-server` only for
the actual `run` command.

### Import results

```bash
uv run llm-benchkit results import --source results --db results/benchkit.sqlite3
uv run llm-benchkit results list context --db results/benchkit.sqlite3
uv run llm-benchkit results list context_case --db results/benchkit.sqlite3
```

## Expected Behavior

- The dataset is byte-identical for a given seed and generator version.
- Needle identifiers use the `XXXX-XXXX` unambiguous alphabet; filler prose is
  lowercase-only, so identifiers can never collide with filler content.
- With a tokenizer available, the assembled prompt token count lands within
  `token_tolerance` of the requested target; without one, token counts are
  reported as estimates and never fabricated as exact.
- Needle token offsets are recorded as `derived` (boundary uncertainty), never
  `exact`.
- A case whose prompt plus response budget exceeds the effective context is
  skipped with a reason, not executed against a truncated prompt.
- Truncation is classified as `context_shift`, `prompt_exceeds_context`,
  `generation_limit`, `none`, or `unknown`, in that precedence order.

## Error Handling

| Condition | Behavior |
|-----------|----------|
| Missing/empty `target_prompt_tokens` | Validation error |
| `needle_positions` outside `(0, 1)` | Validation error |
| `multi_needle_count < 2` with multi mode | Validation error |
| Unknown `context` keys | Validation error (`extra: forbid`) |
| Runtime start failure | `ContextResult.status = RUNTIME_FAILED`, evidence still written |
| Inference failure per case | Case `failed`/`error` with `error_classification` |
| Evidence write failure | `ContextResult.status = EVIDENCE_FAILED` |

Missing measurements stay `null` and are never reported as zero.

## Tests

- `tests/test_context.py` — models, dataset determinism, assembly, evaluation,
  capacity/truncation, planning, CLI (35 tests)
- `tests/test_context_results.py` — schema v2, repository, importer, query
  integration (16 tests)
- Full regression: `tests/test_results.py`, `tests/test_matrix.py`, and all
  pre-existing suites must keep passing.

## Known Limitations

- Needle token offsets are `derived`, not `exact`, because the prefix is
  tokenized as a whole and the needle block separately.
- The matrix engine (BENCH-004) still schedules the `performance` suite only;
  scheduling the `context` suite inside a matrix is a future extension.
- Physical validation (running against a real model) is a separate operator
  step; the automated suite uses a fake tokenizer and no real runtime.
- Multi-needle cases require a JSON-object answer and are scored by string
  matching, not by a semantic judge.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `Prompt cannot be empty` on `context validate` | `benchmark.prompt` omitted | Not required for context; the runner injects a placeholder |
| `fixed prompt sections exceed the token target` | `target_prompt_tokens` smaller than the fixed instructions + question + needles | Raise the target |
| Cases skipped with `context size unavailable` | Runtime did not expose `n_ctx` | Verify `parameters.context` in the config |
| `tokenizer unavailable` in results | Client `tokenize()` returned `None` | The estimate path is expected; token counts stay estimates |

## Related Task IDs

- BENCH-001 — runtime lifecycle (reused by the runner)
- BENCH-002 — inference client and sample model (reused)
- BENCH-004 — configuration matrix (compatible; does not yet schedule context)
- BENCH-005 — results database (schema v2, import and query for context)
- BENCH-007/008 — future quality and agent benchmarks
