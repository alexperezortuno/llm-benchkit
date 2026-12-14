# Runtime Configuration

## Overview

The runtime configuration system defines how llm-benchkit loads, validates, and expands configuration for llama.cpp server benchmarks. It uses Pydantic v2 for schema validation and YAML for the file format.

## Configuration Schema

### Root Structure

```yaml
runtime:
  binary: string (required)
  host: string (default: "127.0.0.1")
  port: integer (default: 18060, range: 1-65535)
  startup_timeout: float (default: 300.0, gt: 0)
  shutdown_timeout: float (default: 15.0, gt: 0)
  health_interval: float (default: 1.0, gt: 0)
  request_timeout: float (default: 5.0, gt: 0)

model:
  name: string (required, min_length: 1)
  path: string (required)

parameters:
  context: integer (required, gt: 0)
  batch: integer (required, gt: 0)
  ubatch: integer (required, gt: 0, le: batch)
  threads: integer (required, gt: 0)
  gpu_layers: integer (required, ge: 0)
  parallel: integer (default: 1, gt: 0)
  cpu_moe: boolean (default: false)
  flash_attn: string (default: "auto", enum: ["on", "off", "auto"])
  cache_type_k: string (default: "f16", min_length: 1)
  cache_type_v: string (default: "f16", min_length: 1)
  moe_cache_mib: integer (default: 0, ge: 0)
  moe_cache_cpu_share: float (default: 0.0, ge: 0.0, le: 1.0)
  extra_args: list[string] (default: [])

output:
  directory: string (default: "./results")
```

### Required and Optional Fields

| Section | Field | Required | Default | Validation |
|---------|-------|----------|---------|------------|
| runtime | binary | Yes | — | Path must exist, be file, executable |
| runtime | host | No | "127.0.0.1" | Must be "127.0.0.1" (BENCH-001) |
| runtime | port | No | 18060 | 1-65535 |
| runtime | startup_timeout | No | 300.0 | > 0 |
| runtime | shutdown_timeout | No | 15.0 | > 0 |
| runtime | health_interval | No | 1.0 | > 0 |
| runtime | request_timeout | No | 5.0 | > 0 |
| model | name | Yes | — | Non-empty string |
| model | path | Yes | — | Path with env expansion |
| parameters | context | Yes | — | > 0 |
| parameters | batch | Yes | — | > 0 |
| parameters | ubatch | Yes | — | > 0, ≤ batch |
| parameters | threads | Yes | — | > 0 |
| parameters | gpu_layers | Yes | — | ≥ 0 |
| parameters | parallel | No | 1 | > 0 |
| parameters | cpu_moe | No | false | Boolean |
| parameters | flash_attn | No | "auto" | "on"/"off"/"auto" |
| parameters | cache_type_k | No | "f16" | Non-empty |
| parameters | cache_type_v | No | "f16" | Non-empty |
| parameters | moe_cache_mib | No | 0 | ≥ 0 |
| parameters | moe_cache_cpu_share | No | 0.0 | 0.0-1.0 |
| parameters | extra_args | No | [] | List of strings |
| output | directory | No | "./results" | String |

### Default Values

All optional fields have sensible defaults as shown in the schema above. The `extra_args` field defaults to an empty list.

### Environment Variable Expansion

Configuration values support `${VAR_NAME}` syntax for environment variable expansion:

```yaml
runtime:
  binary: "${LLAMA_SERVER_BINARY}"
model:
  path: "${MODEL_PATH}/model.gguf"
```

Expansion occurs during configuration loading via `load_config_with_env()` or automatically from `os.environ` when using `load_config()`. Missing variables raise `EnvVarNotFoundError`.

### Relative Path Resolution

Model and binary paths can be relative. They are **not** automatically resolved relative to the config file directory in the current implementation. This is a known limitation (see [Known Limitations](#known-limitations)).

### Runtime Binary Validation

The runtime binary is validated at multiple stages:

1. **Configuration load**: Path expansion only
2. **Runtime initialization** (`validate_binary()`):
   - Path exists
   - Path is a file (not directory)
   - File is executable (`os.X_OK`)
3. **Flag verification** (`verify_required_flags()`):
   - Runs `binary --help`
   - Parses output for required flags
   - Times out after 10 seconds

Required flags verified:
- `-m`, `--model`
- `--host`
- `--port`
- `-ngl`, `--gpu-layers`
- `-t`, `--threads`
- `-c`, `--ctx-size`
- `-b`, `--batch-size`
- `-ub`, `--ubatch-size`
- `-fa`, `--flash-attn`
- `-ctk`, `--cache-type-k`
- `-ctv`, `--cache-type-v`
- `-np`, `--parallel`
- `-cmoe`, `--cpu-moe` (if `cpu_moe: true`)
- `--moe-cache-mib` (if `moe_cache_mib > 0`)
- `--moe-cache-cpu-share` (if `moe_cache_cpu_share > 0`)

### GGUF Shard Validation

For split GGUF models (named like `model-00001-of-00002.gguf`), the configuration validator:
1. Detects the `-00001-of-N` pattern in the model filename
2. Extracts shard count `N`
3. Verifies all shards `00001` through `0000N` exist in the same directory
4. Verifies all shards are readable

### Managed Runtime Parameters

The following parameters are **managed** by llm-benchkit and cannot be overridden via `extra_args`:

| Short | Long | Description |
|-------|------|-------------|
| `-m` | `--model` | Model path |
| `-h` | `--host` | Host binding |
| `-p` | `--port` | Port binding |
| `-ngl` | `--gpu-layers` | GPU layer count |
| `-cmoe` | `--cpu-moe` | CPU MoE offloading |
| `-t` | `--threads` | Thread count |
| `-c` | `--ctx-size` | Context size |
| `-b` | `--batch-size` | Batch size |
| `-ub` | `--ubatch-size` | Micro-batch size |
| `-fa` | `--flash-attn` | Flash attention mode |
| `-ctk` | `--cache-type-k` | K cache type |
| `-ctv` | `--cache-type-v` | V cache type |
| `-np` | `--parallel` | Parallel sequences |
| | `--moe-cache-mib` | MoE cache MiB |
| | `--moe-cache-cpu-share` | MoE cache CPU share |

### Extra Argument Restrictions

- `extra_args` must be a list of strings
- Cannot duplicate managed flags (raises `FlagConflictError`)
- Cannot override host via `--host`/`-h` (raises `HostOverrideError`)
- Cannot override port via `--port`/`-p` (raises `PortOverrideError`)
- All other arguments passed through to llama-server

### Supported Argument Aliases

Both short and long forms are recognized as managed flags. Use either form in `extra_args` to trigger conflict detection.

### Configuration Examples

#### CUDA Configuration

```yaml
runtime:
  binary: "/path/to/llama-server"
  host: "127.0.0.1"
  port: 18060
  startup_timeout: 300
  shutdown_timeout: 15
  health_interval: 1.0
  request_timeout: 5.0

model:
  name: "Qwen4-35B-A3B"
  path: "/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

parameters:
  context: 16384
  batch: 512
  ubatch: 128
  threads: 8
  gpu_layers: 99
  parallel: 1
  cpu_moe: true
  flash_attn: "on"
  cache_type_k: "f16"
  cache_type_v: "f16"
  moe_cache_mib: 1792
  moe_cache_cpu_share: 0.98
  extra_args: ["--jinja"]

output:
  directory: "./results"
```

#### Metal (Apple Silicon) Configuration

```yaml
runtime:
  binary: "/path/to/llama-server"
  port: 18060

model:
  name: "Llama-3.1-8B"
  path: "/models/llama-3.1-8b-q4_k_m.gguf"

parameters:
  context: 8192
  batch: 512
  ubatch: 128
  threads: 8
  gpu_layers: 99
  flash_attn: "on"
  cache_type_k: "f16"
  cache_type_v: "f16"

output:
  directory: "./results"
```

#### CPU-Only Configuration

```yaml
runtime:
  binary: "/path/to/llama-server"
  port: 18060

model:
  name: "Phi-3-mini"
  path: "/models/phi-3-mini-q4_k_m.gguf"

parameters:
  context: 4096
  batch: 256
  ubatch: 64
  threads: 4
  gpu_layers: 0
  flash_attn: "off"
  cache_type_k: "f16"
  cache_type_v: "f16"

output:
  directory: "./results"
```

### Validation Commands

```bash
# Validate configuration file
uv run llm-benchkit runtime validate --config config.yaml

# Validate with JSON output
uv run llm-benchkit runtime validate --config config.yaml --json

# Show effective runtime arguments
uv run llm-benchkit runtime args --config config.yaml

# Show effective runtime arguments (JSON)
uv run llm-benchkit runtime args --config config.yaml --json
```

### Error Messages and Troubleshooting

| Error | Cause | Resolution |
|-------|-------|------------|
| `ConfigNotFoundError` | Config file doesn't exist | Check path, ensure file exists |
| `ConfigEmptyError` | Config file is empty | Add valid YAML content |
| `EnvVarNotFoundError` | `${VAR}` not in environment | Set environment variable or use `load_config_with_env()` |
| `ValidationError` (Pydantic) | Field validation failed | Check error details for specific field |
| `BinaryNotFoundError` | Runtime binary not found | Verify `runtime.binary` path |
| `BinaryNotExecutableError` | Binary not executable | `chmod +x /path/to/llama-server` |
| `ModelNotFoundError` | Model file not found | Verify `model.path` and shards |
| `MissingFlagsError` | Binary missing required flags | Update llama.cpp or check binary compatibility |
| `FlagConflictError` | `extra_args` duplicates managed flag | Remove conflicting argument from `extra_args` |
| `HostOverrideError` | `extra_args` contains `--host`/`-h` | Remove host override from `extra_args` |
| `PortOverrideError` | `extra_args` contains `--port`/`-p` | Remove port override from `extra_args` |

### Relevant Source Files and Tests

| File | Purpose |
|------|---------|
| `src/llm_benchkit/config.py` | Configuration models, loading, validation |
| `src/llm_benchkit/runtime/llamacpp.py` | Runtime binary validation, flag verification |
| `tests/test_config.py` | Configuration loading and validation tests |
| `tests/test_runtime_args.py` | Argument generation tests |

### Known Limitations

1. **Relative paths not resolved** — Model and binary paths relative to config file are not automatically resolved. Use absolute paths or environment variables.
2. **Host restricted to loopback** — BENCH-001 only allows `127.0.0.1` for security. Future tasks may relax this.
3. **No schema versioning** — Configuration format changes may break compatibility.
4. **Extra args validation is syntactic only** — Semantic validation of `extra_args` against llama-server version is not performed.
5. **Environment expansion only at load time** — Variables must be set before loading config.
