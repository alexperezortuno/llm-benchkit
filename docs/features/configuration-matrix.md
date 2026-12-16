# Configuration Matrix

## Purpose

The configuration matrix engine generates, validates, filters and sequentially
executes multiple llama.cpp configurations using the existing runtime lifecycle
(BENCH-001) and performance benchmark (BENCH-002) components.

It exists to support **progressive experimentation**: the operator runs small
independent matrices, inspects the results, selects a configuration manually
and uses that configuration as the baseline for the next matrix.

The engine deliberately does **not** score, rank or automatically optimize
configurations. The operator stays responsible for selecting the next baseline.

## Relevant Implementation Files

| File | Responsibility |
|------|----------------|
| `src/llm_benchkit/matrix/models.py` | Schema, states, overrides, identifiers, fingerprints |
| `src/llm_benchkit/matrix/generator.py` | Cartesian and explicit candidate generation |
| `src/llm_benchkit/matrix/planner.py` | Filtering, deduplication, validation, execution plan |
| `src/llm_benchkit/matrix/runner.py` | Sequential execution, failure handling, checkpoints |
| `src/llm_benchkit/matrix/checkpoint.py` | Atomic checkpoint storage, locking, resume checks |
| `src/llm_benchkit/matrix/evidence.py` | Matrix evidence artifacts and Markdown report |
| `src/llm_benchkit/matrix/__init__.py` | Public exports |
| `src/llm_benchkit/cli.py` | `matrix validate`, `matrix plan`, `matrix run`, `matrix resume`, `matrix status` |
| `src/llm_benchkit/config.py` | `load_matrix_config()` helper, optional `matrix` section |

## Public Interfaces

```python
from llm_benchkit.config import load_matrix_config
from llm_benchkit.matrix import (
    ExecutionState,
    MatrixConfig,
    MatrixPlanner,
    MatrixRunner,
    MatrixState,
)

baseline, matrix = load_matrix_config("configs/bench-004-physical.yaml")
planner = MatrixPlanner(matrix, baseline)
plan = planner.plan()
runner = MatrixRunner(baseline, benchmark_config, plan, planner=planner)
await runner.run(continue_on_failure=True, cooldown_seconds=5)
```

## Configuration Schema

The matrix definition lives in an optional `matrix` section of a normal
llm-benchkit YAML configuration. Configurations without a `matrix` section stay
fully compatible.

```yaml
runtime:
  binary: "/path/to/llama-server"
  host: "127.0.0.1"
  port: 18060

model:
  name: "Qwen4-35B-A3B"
  path: "/path/to/model.gguf"

parameters:
  context: 16384
  batch: 512
  ubatch: 128
  threads: 8
  gpu_layers: 99
  moe_cache_mib: 1792
  moe_cache_cpu_share: 0.98

output:
  directory: "./results"

benchmark:
  mode: "quick"
  prompt: "..."

matrix:
  name: cuda-moe-optimization
  strategy: cartesian

  parameters:
    context: [8192, 16384, 24576, 32768]
    moe_cache_mib: [1024, 1536, 1792, 2048]
    moe_cache_cpu_share: [0.95, 0.98]
    threads: [4, 8, 12, 16]

  exclude:
    - context: 32768
      moe_cache_mib: 2048

  execution:
    max_combinations: 128
    continue_on_failure: true
    cooldown_seconds: 5
    resume: true
```

### Strategies

| Strategy | Purpose | Parameters | Include |
|----------|---------|-----------|---------|
| `cartesian` (default) | Full grid over declared dimensions | required | rejected |
| `explicit` | Hand-picked configurations | rejected | required |

Mixing the two is rejected as ambiguous.

### Parameter Dimensions

Supported dimension names (values are lists of one type each):

`context`, `batch`, `ubatch`, `threads`, `gpu_layers`, `parallel`,
`flash_attn`, `cache_type_k`, `cache_type_v`, `moe_cache_mib`,
`moe_cache_cpu_share`, `cpu_moe`, `extra_args`.

Parameter types are preserved during expansion. Undeclared parameters are
inherited unchanged from the baseline configuration.

### Grouped Parameter Overrides

`cache_type_k` and `cache_type_v` describe the same KV cache and must change
together. Declaring them as two separate dimensions is rejected. Use the
explicit strategy to vary them as a unit:

```yaml
matrix:
  name: kv-cache-types
  strategy: explicit
  parameters: {}
  include:
    - cache_type_k: "f16"
      cache_type_v: "f16"
    - cache_type_k: "q8_0"
      cache_type_v: "q8_0"
```

### Execution Options

| Option | Default | Meaning |
|--------|---------|---------|
| `max_combinations` | 128 | Upper bound on generated configurations |
| `continue_on_failure` | true | Keep going after a configuration fails |
| `cooldown_seconds` | 5.0 | Delay between configurations (finite, `>= 0`) |
| `resume` | true | Allow resuming from checkpoints |

### Rejected Definitions

- Unknown parameter names in `parameters`, `exclude` or `include`
- Empty parameter lists
- Invalid parameter values (`context <= 0`, `moe_cache_cpu_share` outside
  `0.0..1.0`, unsupported `flash_attn`, empty cache types)
- Invalid execution limits (`max_combinations < 1`)
- Negative or non-finite `cooldown_seconds`
- Unsupported strategies
- Malformed filter rules (non-mapping, empty, unknown parameter)
- Ambiguous definitions (mixed strategies, split grouped parameters)

Filter rules are plain parameter mappings. No `eval`, `exec`, shell
expressions or executable filter expressions are used anywhere.

## Matrix Generation

### Cartesian

The generator produces the full Cartesian product of the declared dimensions.
Dimension order follows a fixed parameter order, and values inside a
dimension are sorted, so the generated order is deterministic regardless of
YAML key ordering.

### Explicit

The generator produces one configuration per `include` entry, in declaration
order. This lets the operator test selected configurations without generating
unnecessary combinations.

### Filtering Semantics

- **Exclude**: A rule matches a candidate when *every* field it specifies
  equals the candidate value. A field absent from the candidate never matches.
- **Include**: In the explicit strategy, each entry *is* a configuration. It
  is still validated against the runtime schema and still deduplicated.

### Deduplication

After filtering, configurations with identical effective parameters collapse
into one. The removed count is reported as `duplicate`.

### Safety Limits

The number of generated combinations is checked **before** the product is
materialized. An oversized matrix raises `MatrixGeneratorError` and is never
silently truncated. `max_combinations` bounds the matrix definition itself;
the separate `--limit` CLI flag bounds only how many configurations are
executed, leaving the remaining ones `PENDING`.

### Stable Identifiers

Each effective configuration receives a SHA-256 identifier computed from the
baseline configuration fingerprint (runtime, model, inference and benchmark
settings) plus the applied overrides.

- Transient execution metadata (state, attempt counter, timestamps, benchmark
  run IDs) is excluded from the identity.
- Python's built-in `hash()` is never used for persistent identifiers.

## Execution Planning

`matrix plan` produces the execution plan without starting anything.

Planning never:

- starts `llama-server`
- loads a model
- executes inference
- starts hardware sampling
- creates runtime benchmark results

The plan reports `total_generated`, `excluded`, `duplicate`, `invalid` and
`executable` counts, plus the resolved runtime argument vector for every
configuration. Runtime arguments are produced by the BENCH-001
`LlamaCppRuntime.build_args()` logic, so the matrix and the standalone
runtime commands always agree.

## Sequential Execution

For every configuration the runner:

1. Persists the `RUNNING` state.
2. Resolves the effective configuration (baseline + overrides).
3. Executes the existing BENCH-002 performance benchmark.
4. Preserves the original benchmark evidence (paths and run IDs).
5. Verifies runtime cleanup using the existing lifecycle guarantees.
6. Persists the final configuration status.
7. Applies the configured cooldown before the next configuration.

Only one owned `llama-server` runtime is active at a time. Execution is
sequential; parallel model execution is not implemented. Runtime process
management is not duplicated — the BENCH-002 runner owns it.

A configuration failure never invalidates previously successful
configurations. If runtime cleanup cannot be verified, the matrix stops
immediately regardless of `continue_on_failure`, because a stale runtime may
still own the port. Unrelated processes are never terminated.

## Execution States

### Configuration States

| State | Meaning |
|-------|---------|
| `PENDING` | Not executed yet |
| `RUNNING` | Currently executing |
| `SUCCESS` | Benchmark completed successfully |
| `FAILED` | Benchmark or execution failed |
| `INTERRUPTED` | Execution was interrupted or recovered from a stale `RUNNING` state |
| `SKIPPED` | Intentionally not executed |

Valid transitions: `PENDING → RUNNING → {SUCCESS, FAILED, INTERRUPTED}`,
`RUNNING → INTERRUPTED` (recovery), `FAILED → RUNNING` (explicit retry).

### Matrix States

| State | Meaning |
|-------|---------|
| `CREATED` | Plan generated, nothing executed |
| `RUNNING` | Execution in progress |
| `SUCCESS` | Every configuration succeeded |
| `PARTIAL` | Some succeeded, some failed or remain pending |
| `FAILED` | Nothing succeeded, or cleanup could not be verified |
| `INTERRUPTED` | Execution was interrupted |

`SUCCESS` is never reported while pending configurations remain. A limited
execution preserves unexecuted configurations as `PENDING`.

Failure reasons and BENCH-002 error classifications are recorded verbatim
(`RUNTIME_FAILED`, `INFERENCE_FAILED`, `MEASUREMENT_FAILED`,
`INTERRUPTED`, `EVIDENCE_FAILED`). No OOM classification is invented.

## Checkpoint Format

Checkpoints are written atomically: the payload goes to a temporary file which
is then renamed over the previous checkpoint. A crash never leaves a partially
written checkpoint behind.

```json
{
  "schema_version": "1.0",
  "matrix_run_id": "...",
  "matrix_name": "...",
  "matrix_definition_fingerprint": "...",
  "baseline_configuration_fingerprint": "...",
  "matrix_state": "RUNNING",
  "created_at": "...",
  "updated_at": "...",
  "completed_at": "...",
  "execution_plan": { "...": "..." },
  "configuration_ids": ["..."],
  "configuration_states": { "<config-id>": "SUCCESS" },
  "configuration_results": { "<config-id>": { "generation_throughput": 27.4, "started_at": "...", "completed_at": "..." } },
  "attempts": { "<config-id>": [ { "attempt": 1, "state": "FAILED", "...": "..." } ] },
  "benchmark_run_references": { "<config-id>": "<bench-run-id>" },
  "runtime_evidence_references": { "<config-id>": "<runtime-run-id>" },
  "monitoring_evidence_references": { "<config-id>": {} },
  "errors": { "<config-id>": "..." }
}
```

All timestamps are UTC ISO-8601. `completed_at` is set once no configuration
remains pending and stays empty while the run is in progress. A limited
(`--limit`) or interrupted run keeps `completed_at` empty so a later resume
records the real completion time.

Each `configuration_results` record carries the measured execution results
(metrics, timestamps, duration and error classification) for that
configuration. Identity fields (ID, overrides, index) are excluded: they are
recomputed deterministically when the plan is regenerated. `generated_tokens`
is the mean generated token count per measured sample, not the total.

## Resume and Retry Behavior

- The matrix run identifier combines the matrix name, the definition
  fingerprint and a short random execution token (for example
  `thread-sweep-1a2b3c4d5e6f-9f8e7d6c`). The name and fingerprint keep the
  identifier readable and traceable; the token guarantees that two independent
  executions of the same definition never share a run directory. An explicit
  `--run-id` overrides the derived identifier, and resume preserves whatever
  identifier the original run used.
- Successful configurations are never rerun. The recorded states, measured
  results (metrics, timestamps and duration), attempt counters, benchmark run
  IDs, runtime run IDs, cleanup verification and evidence paths are restored
  from the checkpoint before execution resumes.
- The matrix `created_at` timestamp is preserved across resume; `completed_at`
  is recorded once no configuration remains pending.
- Failed configurations are skipped on resume unless `--retry-failed` is given.
- Interrupted configurations are recovered conservatively: they are marked
  `INTERRUPTED` and never adopted. No unrelated process is terminated.
- An explicit retry creates a new attempt. Previous attempt evidence is
  preserved in the `attempts` history.
- Resume is rejected when the matrix definition fingerprint or the baseline
  configuration fingerprint changed, because that would silently produce a
  different execution plan.
- A corrupted or missing checkpoint is rejected with `MatrixCheckpointError`.
- Concurrent execution or resume of the same run is prevented by an
  exclusive lock file (`results/matrices/.<run-id>.lock`). A lock held by a
  dead process is reclaimed automatically.

Resume requires the original configuration file so that the fingerprints can
be recomputed and compared.

## Failure Handling

| Failure | Behaviour |
|---------|-----------|
| Benchmark reports a non-success status | Configuration marked `FAILED`, error and classification recorded |
| Exception during execution | Configuration marked `FAILED`, exception type recorded |
| Runtime cleanup not verified | Matrix stops immediately, `CLEANUP_UNVERIFIED` recorded |
| `continue_on_failure: false` | Matrix stops after the first failure |
| Interrupted (SIGINT) | Configuration marked `INTERRUPTED`, evidence persisted |
| Checkpoint write failure | Execution aborts, previous checkpoint intact |

## CLI Commands

```bash
# Validate the matrix definition
llm-benchkit matrix validate -c configs/bench-004-physical.yaml
llm-benchkit matrix validate -c configs/bench-004-physical.yaml --json

# Generate the execution plan (no runtime is started)
llm-benchkit matrix plan -c configs/bench-004-physical.yaml
llm-benchkit matrix plan -c configs/bench-004-physical.yaml --json

# Execute the matrix
llm-benchkit matrix run -c configs/bench-004-physical.yaml
llm-benchkit matrix run -c configs/bench-004-physical.yaml --limit 1
llm-benchkit matrix run -c configs/bench-004-physical.yaml --json

# Resume an interrupted run
llm-benchkit matrix resume --run-id RUN_ID -c configs/bench-004-physical.yaml
llm-benchkit matrix resume --run-id RUN_ID -c configs/bench-004-physical.yaml --retry-failed

# Inspect the persisted checkpoint
llm-benchkit matrix status --run-id RUN_ID
llm-benchkit matrix status --run-id RUN_ID --json
```

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Every configuration succeeded |
| 1 | The matrix failed (no configuration succeeded, or an error occurred) |
| 2 | Partial execution (some succeeded, some failed or are still pending) |
| 130 | The matrix was interrupted |

`--json` writes machine-readable JSON to stdout. Progress and diagnostics go
to stderr, so JSON output stays parseable.

## Evidence Format

Matrix evidence uses the existing results directory convention:

```
results/matrices/RUN_ID/
    matrix-definition.json
    baseline-configuration.json
    execution-plan.json
    checkpoint.json
    matrix-results.json
    environment.json
    report.md
```

Individual benchmark results stay in their own benchmark directories
(`results/benchmarks/...`) and are referenced, never duplicated. Raw
requests, responses and telemetry are not copied into the matrix directory.

Each configuration record contains:

- configuration ID
- effective parameter values
- effective runtime arguments
- status
- attempt number
- benchmark run ID
- runtime run ID
- start and end timestamps
- execution duration
- effective generation throughput
- prompt processing throughput
- time to first token
- end-to-end latency
- generated token counts
- error details and error classification
- evidence paths

Metrics use the existing BENCH-002 definitions. Missing metrics remain `null`
with the state explaining why; they are never reported as zero. A completed
configuration whose statistics were unavailable records an explicit
`metrics_reason` instead of a bare null set.

Hardware monitoring evidence is referenced when it exists and is never a
mandatory matrix dependency. The matrix remains fully operational without
monitoring.

The Markdown report contains the execution progress, the configuration
outcomes table, the failure list and the evidence references. It contains no
scores, rankings or comparative charts.

## Progressive Experimentation

A typical operator workflow:

1. Execute a baseline configuration.
2. Test several MoE cache sizes in a small matrix.
3. Select a configuration manually from the results.
4. Copy the selected values into a new baseline YAML file.
5. Test CPU share in a second matrix using that baseline.
6. Continue with threads, KV cache, context and batch sizes.

Each matrix stays small and independent. The operator never lets the toolkit
pick the next baseline.

## Tests

| File | Coverage |
|------|----------|
| `tests/test_matrix.py` | Schema, generation, filtering, deduplication, identifiers, planning, checkpoints, locks, CLI |
| `tests/test_matrix_execution.py` | Sequential execution, failure handling, cleanup, limits, resume, retry, interruption |

All tests use fake runtimes and mocked benchmark results. No physical GGUF
model is loaded.

## Physical Validation

Operator physical revalidation passed on 2026-12-16 with matrix run
`bench-004-physical-1be5bcfe2885-69e29d65` (model Qwen4-35B-A3B, mode
`quick`). Both configurations (threads=4 and threads=8) reached `SUCCESS` with
one attempt each, cleanup was verified, and no residual runtime survived.

| Metric | threads=4 | threads=8 |
|--------|-----------|-----------|
| Generation throughput | 24.838028430990192 | 19.906071986184024 |
| Prompt throughput | 26.073891341754482 | 21.297652778225135 |
| TTFT ms | 1057.762629003264 | 1196.1751484923298 |
| End-to-end ms | 11544.53319899767 | 13994.155471496924 |
| Duration seconds | 114.07069141599641 | 177.72499700599292 |
| Reported generated tokens | 256 | 256 |

The observed advantage of four threads is specific to this execution and does
not establish a globally optimal configuration. See
`tests/evidence/BENCH-004/final-acceptance-report.md` for the full record.

## Known Limitations

- No scoring, ranking or automatic optimization.
- No parallel execution.
- No SQLite storage; checkpoints are filesystem based.
- Grouped overrides are supported for the KV cache type pair only.
- Monitoring telemetry is referenced, not aggregated by the matrix engine.
- The `resume` command needs the original configuration file to recompute the
  fingerprints.
- Hardware telemetry was unavailable for the physical matrix run (BENCH-003
  remains CLOSED_WITH_LIMITATIONS).

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Matrix configuration invalid` | Schema violation | Read the reported error; it names the offending field |
| `Cartesian product ... exceeds max_combinations` | Matrix too large | Reduce dimensions, switch to `explicit`, or raise the limit |
| `Matrix run '...' is already locked by pid N` | Another run is active | Wait for it to finish, or remove the stale lock file after confirming the process is gone |
| `Matrix definition changed since the checkpoint was written` | Definition fingerprint mismatch | Start a new run with a new `--run-id` |
| `Checkpoint ... is corrupted` | Truncated or invalid JSON | Inspect the file; the previous run cannot be resumed |
| `runtime cleanup unverified` | The runtime did not release the port | Check for a leftover `llama-server` process before continuing |
| `Partial execution` exit code 2 | Some configurations failed or are pending | Inspect `matrix-results.json` and the per-configuration errors |

## Related Task IDs

- **BENCH-001** — Runtime lifecycle, argument resolution, cleanup verification
- **BENCH-002** — Performance benchmark engine and metric definitions
- **BENCH-003** — Hardware monitoring (optional matrix dependency)
- **BENCH-005** — Results storage and reporting (planned)
- **BENCH-009** — Scoring and ranking (planned, explicitly out of scope here)
