# Benchmarking Methodology

This document defines the future benchmark contract without implementing the benchmark engine. It serves as the specification for BENCH-002 and related tasks.

## 1. Performance Metrics

### 1.1 Latency Metrics

| Metric | Definition |
|--------|------------|
| **Runtime startup time** | Wall-clock time from process launch to readiness endpoint responding |
| **Time to First Token (TTFT)** | Time from request submission until first non-empty generated content arrives through streaming |
| **Total request latency** | Wall-clock time from request submission to final token received |

### 1.2 Throughput Metrics

| Metric | Definition |
|--------|------------|
| **Prompt processing tokens per second** | `prompt_tokens / prompt_processing_seconds` |
| **Generation tokens per second (per request)** | `generated_tokens / generation_seconds` for a single request |
| **Effective generation throughput** | `sum(generated_tokens) / sum(generation_seconds)` across all requests in a benchmark run |

> **Critical**: Effective generation throughput must be calculated as the ratio of aggregate tokens to aggregate time. Do not confuse with the arithmetic mean of individual request throughputs.

### 1.3 Statistical Measures

| Measure | When to Use |
|---------|-------------|
| **Median** | Central tendency, robust to outliers |
| **Standard deviation** | Variability around mean |
| **Percentiles (p50, p90, p95, p99)** | When sample size ≥ 30 |

### 1.4 Measurement Protocols

- **Cold inference**: First request after runtime startup (includes model loading, KV cache initialization)
- **Warm inference**: Subsequent requests with populated KV cache
- **TTFT measurement**: Must be measured from request submission until first non-empty streamed content. Do not derive from prompt processing time.
- **Warmup policy**: Explicit warmup requests (discarded from measurements) must be configurable and recorded

## 2. Resource Metrics

### 2.1 Memory Metrics

| Metric | Scope | Notes |
|--------|-------|-------|
| **Peak process RAM** | Process RSS | Includes all allocations |
| **Peak system RAM usage** | System-wide | Available via psutil |
| **Peak GPU memory** | GPU device | Dedicated VRAM or unified memory |
| **GPU memory allocated** | GPU device | Active allocations |
| **Swap occupancy** | System | Total swap used |
| **Active swap I/O** | System | Read/write rates during benchmark |

### 2.2 Compute Metrics

| Metric | Scope | Notes |
|--------|-------|-------|
| **GPU utilization** | GPU device | Percentage, sampled |
| **CPU utilization** | Process + system | Percentage, sampled |
| **GPU temperature** | GPU device | Celsius, where available |
| **Energy consumption** | Package/GPU | Joules, where supported (RAPL, powermetrics) |

### 2.3 Distinctions

| Category | Description |
|----------|-------------|
| **Dedicated GPU memory** | Discrete GPU VRAM (NVIDIA) |
| **Unified memory** | Apple Silicon shared memory |
| **Process memory** | RSS of benchmarked process |
| **System memory** | Total system RAM usage |
| **Swap occupancy** | Swap space currently used |
| **Active swap I/O** | Swap read/write during measurement |

> **Rule**: Do not report unavailable metrics as zero. Represent as `null`/`unavailable` with explicit reason.

### 2.4 Resource Reclamation

After runtime termination, verify:
- Process fully terminated
- GPU memory released
- System RAM returned
- No zombie processes
- No persistent allocations

## 3. Reproducibility

Every benchmark execution must record:

### 3.1 Run Identity

| Field | Description |
|-------|-------------|
| **Unique run ID** | UUID v4 |
| **Timestamp** | ISO 8601 UTC |
| **Application version** | llm-benchkit version |
| **Benchmark suite version** | Schema version for results |

### 3.2 Runtime Identity

| Field | Description |
|-------|-------------|
| **Runtime binary version** | `llama-server --version` output |
| **Runtime binary fingerprint** | SHA256 of binary |
| **Effective runtime arguments** | All CLI args passed to runtime |

### 3.3 Model Identity

| Field | Description |
|-------|-------------|
| **Model identity** | Name, quantization, variant |
| **Model file fingerprints** | SHA256 of every GGUF shard |
| **Fingerprinting method** | Efficient (e.g., first/last 1MB + size) |

> **Critical**: Fingerprinting large model files must not accidentally become part of the measured inference interval.

### 3.4 Hardware & OS

| Field | Description |
|-------|-------------|
| **CPU model** | `/proc/cpuinfo` or `sysctl` |
| **CPU cores** | Physical and logical |
| **Total RAM** | System memory |
| **GPU model** | `nvidia-smi` or `system_profiler` |
| **VRAM / Unified memory** | Dedicated or shared |
| **OS** | Distribution, kernel version |
| **Driver versions** | NVIDIA driver, Metal, etc. |

### 3.5 Benchmark Parameters

| Field | Description |
|-------|-------------|
| **Prompt identity** | Hash or name of prompt template |
| **Sampling parameters** | Temperature, top-p, top-k, seed, etc. |
| **Random seed** | Explicit seed for reproducibility |
| **Requested token counts** | `n_predict`, context size |
| **Actual token counts** | Prompt tokens, generated tokens |
| **Warmup policy** | Number and type of warmup requests |
| **Execution status** | Success, timeout, error, OOM |

### 3.6 Raw Measurements

All individual request measurements must be preserved:
- Per-request TTFT
- Per-request prompt processing time
- Per-request generation time
- Per-request token counts
- Per-request resource samples

## 4. Benchmark Isolation

### 4.1 Execution Model

- Run **one configuration at a time**
- No concurrent model runtimes
- Bounded startup timeout (configurable, default 60s)
- Bounded request timeout (configurable, default 300s)

### 4.2 Runtime Verification

- Verify readiness via health endpoint before benchmarking
- Capture runtime stdout and stderr to files
- Monitor for runtime crashes during benchmark

### 4.3 Process Management

- Stop **only processes owned by the benchmark**
- Verify process termination (wait with timeout, then SIGKILL)
- Verify resource reclamation where observable
- **Never** use unrestricted `pkill` or `killall`

### 4.4 Failure Evidence

- Persist all failure evidence: logs, exit codes, resource state
- Failed configurations must **never** be silently discarded
- Record partial measurements if any

## 5. Benchmark Comparability

When comparing configurations:

### 5.1 Controlled Variables

- **Identical model weights** unless explicitly benchmarking different models
- **Identical prompts and sampling parameters**
- **Separate cold and warm measurements** — report both
- **Record actual prompt token counts** — do not assume configured values

### 5.2 Context Handling

- Reserve context capacity for generated tokens
- Distinguish **configured context capacity** from **context actually exercised**
- Record whether prompt caching is enabled (`cache_prompt`)

### 5.3 Sampling Parameters

- Use `ignore_eos` **only** for controlled performance benchmarks
- Preserve normal EOS behavior for quality benchmarks
- Record all sampling parameters explicitly

### 5.4 Environmental Controls

- Record environmental changes that may affect results:
  - Background processes
  - Thermal throttling events
  - Power profile changes
  - Driver updates
- Avoid claiming causation from comparisons where multiple parameters changed

## 6. Quality Benchmarks

Future quality benchmarks must use **objective acceptance criteria** where possible.

### 6.1 Code Generation Criteria

| Criterion | Measurement |
|-----------|-------------|
| **Compilation success** | `go build`, `cargo build`, `gcc`, etc. |
| **Unit test pass rate** | `go test`, `cargo test`, `pytest`, etc. |
| **Static analysis** | Linting, type checking |

### 6.2 Structured Output Criteria

| Criterion | Measurement |
|-----------|-------------|
| **JSON schema validation** | Against defined schema |
| **Tool name correctness** | Exact match to expected |
| **Tool argument correctness** | Schema validation + semantic checks |

### 6.3 Reasoning Criteria

| Criterion | Measurement |
|-----------|-------------|
| **Context retrieval accuracy** | Needle-in-haystack, RAG benchmarks |
| **Instruction compliance** | Constraint satisfaction checking |

### 6.4 Security

> **Critical**: Generated code must be treated as **untrusted**.

Future code execution must occur in an isolated environment with:
- Resource limits (CPU, memory, disk, time)
- Timeouts (wall-clock and CPU)
- Restricted filesystem access (no host access)
- No unnecessary network access
- No privileged operations

Do not implement the execution sandbox in BENCH-000.

## 7. Historical Reference Measurements

The following operator-provided measurements are documented as historical reference data. They were produced manually using llama-server, **not** llm-benchkit.

### 7.1 Reference Results

| Profile | Context | MoE Cache (MiB) | KV Cache | CPU Share | Decode T/s |
|---------|--------:|----------------:|----------|----------:|-----------:|
| code-fast | 16384 | 2048 | q8_0 | 0.98 | 41.46 |
| code-precision | 16384 | 1792 | f16 | 0.98 | 39.89 |
| code-long | 24576 | 2048 | q8_0 | 0.98 | 35.91 |
| experimental-32k | 32768 | 2048 | q8_0 | 0.98 | FAILED |

### 7.2 Common Runtime Parameters

```yaml
gpu_layers: 99
cpu_moe: true
threads: 8
batch: 512
ubatch: 128
parallel: 1
flash_attn: "on"
```

### 7.3 Reference Benchmark Prompt

```
Implement a thread-safe generic LRU cache in Go with TTL support and unit tests. Return only source code.
```

### 7.4 Reference Request Parameters

```yaml
n_predict: 2048
temperature: 0.2
seed: 42
cache_prompt: false
ignore_eos: true
```

### 7.5 Important Limitations

- These are **historical operator-provided results**, not llm-benchkit results
- Reported prompts contained approximately **22 tokens**
- Configured context capacity was **not fully exercised**
- **Code quality was not measured**
- **Tool calling was not measured**
- **Hardware resource metrics were not collected**
- Root cause of 32K failure **remains unconfirmed**
- F16 KV cache has **not demonstrated superior code quality** in these tests

> **Rule**: Do not fabricate missing measurements. Do not import these values as newly executed benchmark results.

## Related Files

- `docs/architecture.md` — System design
- `docs/roadmap.md` — Task sequence
- `src/llm_benchkit/cli.py` — Current CLI (doctor command only)