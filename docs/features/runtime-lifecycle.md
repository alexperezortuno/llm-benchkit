# Runtime Lifecycle

## Overview

The runtime lifecycle manager (`LlamaCppRuntime`) provides deterministic process management for llama.cpp server instances. It handles the complete lifecycle from validation through startup, readiness detection, metadata collection, graceful shutdown, and cleanup verification.

## Runtime Architecture

```
┌─────────────┐
│   CREATED   │  ← Initial state after LlamaCppRuntime(config)
└──────┬──────┘
       │ start()
       ▼
┌─────────────┐     validate_binary()     ┌──────────────────┐
│  STARTING   │ ─────────────────────────►│ verify_required_ │
│             │     validate_model()      │     flags()      │
└──────┬──────┘     check_port_available() └──────────────────┘
       │
       │ Popen(start_new_session=True)
       ▼
┌─────────────┐     Health polling       ┌─────────────┐
│  STARTING   │ ────────────────────────►│    READY    │
│  (polling)  │     /health endpoint     │             │
└──────┬──────┘     interval: 1s          └──────┬──────┘
       │                                        │
       │ collect_metadata()                     │ hold_seconds
       ▼                                        ▼
┌─────────────────┐                    ┌─────────────────┐
│   METADATA      │                    │   HOLDING       │
│  COLLECTION     │                    │  (optional)     │
│ /props, /models │                    └────────┬────────┘
└────────┬────────┘                           │
         │                                    │ stop()
         ▼                                    ▼
┌─────────────────────────────────────────────────────────────┐
│                      STOPPING                               │
│  Signal escalation: SIGINT → SIGTERM → SIGKILL             │
│  Timeout: 15s (configurable)                               │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
                   ┌───────────────┐
                   │   STOPPED     │
                   │ Verification: │
                   │ • Process exit│
                   │ • PG cleanup  │
                   │ • Port release│
                   └───────────────┘
```

## Lifecycle States and Transitions

| State | Description | Valid Transitions |
|-------|-------------|-------------------|
| `CREATED` | Runtime instantiated, not started | → `STARTING` (start), → `STOPPED` (stop without start) |
| `STARTING` | Process launched, health polling | → `READY` (health OK), → `FAILED` (timeout/error) |
| `READY` | Health endpoint returns `{"status": "ok"}` | → `STOPPING` (stop), → `FAILED` (process dies) |
| `STOPPING` | Signal escalation in progress | → `STOPPED` (process reaped) |
| `STOPPED` | Process terminated, cleanup verified | Terminal |
| `FAILED` | Error during lifecycle | Terminal |

## Process Ownership

- **Process group**: Created via `start_new_session=True` in `subprocess.Popen`
- **PGID**: Set to child's PID (session leader)
- **Signal delivery**: Uses `os.killpg(pgid, signal)` to target entire process group
- **Orphan prevention**: Process group ensures child processes are terminated with parent

## POSIX Process Session Management

```python
# Process creation
self.process = subprocess.Popen(
    args,
    stdout=stdout_file,
    stderr=stderr_file,
    start_new_session=True,  # Creates new session, process becomes session leader
    close_fds=True,
)
self.pgid = os.getpgid(self.process.pid)  # PGID == PID for session leader
```

This ensures:
- Process cannot acquire controlling terminal
- All child processes inherit the session
- `os.killpg(pgid, signal)` terminates the entire tree

## Port Conflict Protection

Before starting, `check_port_available()` attempts a TCP connection to the configured host:port. If successful (port in use), `PortInUseError` is raised and the existing process is **not** terminated. This prevents accidental disruption of other services.

## Runtime Readiness Detection

Readiness is determined by polling the `/health` endpoint:

```python
async with httpx.AsyncClient(timeout=request_timeout) as client:
    while time.monotonic() < deadline:
        response = await client.get(f"http://{host}:{port}/health")
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "ok":
                return True  # Ready
            elif data.get("status") == "loading":
                await asyncio.sleep(interval)
                continue
        await asyncio.sleep(interval)
```

States handled:
- `"ok"` → Ready
- `"loading"` → Continue polling
- Any other status → Continue polling
- Connection errors → Continue polling
- Timeout → `ReadinessTimeoutError`

## Health Polling

- **Interval**: Configurable via `runtime.health_interval` (default: 1.0s)
- **Request timeout**: Configurable via `runtime.request_timeout` (default: 5.0s)
- **Overall deadline**: `runtime.startup_timeout` (default: 300s)
- **Client**: `httpx.AsyncClient` with per-request timeout

## Startup and Shutdown Deadlines

| Deadline | Config Field | Default | Purpose |
|----------|--------------|---------|---------|
| Startup | `startup_timeout` | 300s | Max time to reach READY |
| Shutdown | `shutdown_timeout` | 15s | Max time for signal escalation |
| Health check | `health_interval` | 1s | Polling interval |
| HTTP request | `request_timeout` | 5s | Per-request timeout |

## Metadata Collection

After readiness, metadata is collected from llama-server endpoints:

| Endpoint | Purpose | Stored In |
|----------|---------|-----------|
| `/props` | Server version, build info, model config | `metadata.props` |
| `/v1/models` | OpenAI-compatible model list | `metadata.models` |

Failures are logged at DEBUG level and don't fail the lifecycle.

## SIGINT, SIGTERM, and SIGKILL Escalation

```python
escalation_signals = [
    (signal.SIGINT, "SIGINT"),  # Graceful shutdown
    (signal.SIGTERM, "SIGTERM"),  # Forceful termination
    (signal.SIGKILL, "SIGKILL"),  # Immediate kill (cannot be caught)
]
```

For each signal:
1. Send via `os.killpg(pgid, signal)`
2. Record in `signal_escalation_history`
3. Wait up to 2s (or remaining deadline) for process exit
4. If process exits, stop escalation
5. If timeout, continue to next signal
6. If deadline exceeded, break

Each escalation step is recorded with timestamp and success status.

## Controller Interruption Handling

If the controller process receives SIGINT/SIGTERM during `run_lifecycle()`:
1. Exception propagates to `run_lifecycle()`'s exception handler
2. `lifecycle.final_state = FAILED`
3. `lifecycle.failure_reason = str(exception)`
4. `stop()` is called to clean up runtime process
5. Evidence is persisted if `evidence_dir` configured
6. Failed `LifecycleResult` returned

## Process Reaping

After signal escalation:
1. `process.wait(timeout=1)` collects exit code
2. If timeout, `exit_code = None` (process still alive after SIGKILL)
3. `process_exit_verified = True` if process polled as exited

## Process-Group Cleanup

```python
try:
    os.killpg(pgid, 0)  # Signal 0 checks process group existence
    process_group_cleanup_verified = False  # Still exists
except ProcessLookupError:
    process_group_cleanup_verified = True  # Fully reaped
except Exception:
    process_group_cleanup_verified = False  # Error checking
```

## Port Release Verification

After shutdown, `check_port_available()` is called again. `port_release_verified = True` if port is free.

## Evidence File Structure

Each run creates a unique directory: `{output_dir}/runtime/{timestamp}-{run_id}/`

```
run_dir/
├── arguments.json       # Effective argument vector
├── configuration.json   # Full resolved configuration
├── runtime.stdout.log   # Server stdout
├── runtime.stderr.log   # Server stderr
├── lifecycle.json       # LifecycleResult as JSON
├── metadata.json        # Collected metadata
└── report.md            # Human-readable report
```

### Mandatory Evidence Files

All seven files are required for a successful lifecycle check:
1. `arguments.json` — Effective argument vector passed to llama-server
2. `configuration.json` — Full resolved configuration (validated)
3. `runtime.stdout.log` — Process stdout (may be empty)
4. `runtime.stderr.log` — Process stderr (captures startup errors)
5. `lifecycle.json` — Complete `LifecycleResult` serialization
6. `metadata.json` — Collected server metadata (empty object if endpoints unavailable)
7. `report.md` — Human-readable summary report

If any mandatory file fails to persist, the overall status becomes `EVIDENCE_FAILED` and the CLI returns exit code 1.

### LifecycleResult Fields

| Field | Type | Description |
|-------|------|-------------|
| `schema_version` | str | Evidence schema version |
| `run_id` | str | Unique 8-char run identifier |
| `model_name` | str | Model name from config |
| `runtime_binary` | str | Binary path from config |
| `runtime_version` | str \| None | From binary `--version` flag (bounded timeout, no model server); fallback to `/props` version field |
| `effective_args` | list[str] | Full argument vector |
| `pid` | int \| None | Process PID |
| `pgid` | int \| None | Process group ID |
| `start_timestamp` | str \| None | ISO format start time |
| `readiness_timestamp` | str \| None | ISO format ready time |
| `startup_duration` | float \| None | Seconds to readiness |
| `shutdown_duration` | float \| None | Seconds for shutdown |
| `exit_code` | int \| None | Process exit code |
| `termination_signal` | str \| None | Signal that terminated process |
| `signal_escalation_history` | list[SignalEscalation] | Escalation record |
| `final_state` | RuntimeState | Terminal state |
| `process_exit_verified` | bool | Process reaped |
| `process_group_cleanup_verified` | bool | PG fully cleaned |
| `port_release_verified` | bool | Port free |
| `overall_status` | str | "SUCCESS" \| "PARTIAL_CLEANUP" \| "FAILED" \| "EVIDENCE_FAILED" |
| `failure_reason` | str \| None | Error message if failed |
| `evidence_paths` | dict[str, str] | Paths to evidence files |

### SignalEscalation Fields

| Field | Type | Description |
|-------|------|-------------|
| `signal` | str | Signal name (SIGINT, SIGTERM, SIGKILL) |
| `timestamp` | str | ISO format timestamp |
| `success` | bool | Signal delivered successfully |

## CLI Usage

```bash
# Complete lifecycle check
uv run llm-benchkit runtime check --config config.yaml [--hold-seconds N] [--json]

# Validate only
uv run llm-benchkit runtime validate --config config.yaml [--json]

# Show effective arguments
uv run llm-benchkit runtime args --config config.yaml [--json]
```

### Exit Codes

| Code | Meaning |
|------|---------|
| 0 | SUCCESS (all verifications passed, evidence persisted) |
| 1 | FAILED, PARTIAL_CLEANUP, or EVIDENCE_FAILED |

## Troubleshooting

| Symptom | Likely Cause | Resolution |
|---------|--------------|------------|
| `PortInUseError` | Another process on port | Stop other process or change port |
| `ReadinessTimeoutError` | Server didn't become ready | Check `stderr` log, increase `startup_timeout` |
| `BinaryNotExecutableError` | Binary lacks execute bit | `chmod +x binary` |
| `MissingFlagsError` | Old llama.cpp version | Update llama.cpp or check binary |
| `PARTIAL_CLEANUP` status | Process group or port not cleaned | Check for zombie processes, port conflicts |
| `FAILED` status | Any lifecycle error | Check `failure_reason` and evidence logs |
| `EVIDENCE_FAILED` status | Mandatory evidence write failed | Check disk space, permissions, output directory |
| `Evidence: N/A` in CLI output | Evidence persistence not triggered | Fixed in FIX-01: evidence now persists without explicit `evidence_dir` parameter |
| Incomplete evidence on SIGINT | Controller interrupted before persistence | Fixed in CLOSE-04: `CancelledError`/`KeyboardInterrupt` now trigger evidence persistence before re-raising |

## Relevant Source Files and Tests

| File | Purpose |
|------|---------|
| `src/llm_benchkit/runtime/llamacpp.py` | Lifecycle manager implementation |
| `src/llm_benchkit/runtime/exceptions.py` | Custom exception hierarchy |
| `tests/test_runtime_lifecycle.py` | Lifecycle tests (26 tests) |
| `tests/test_runtime_cli.py` | CLI integration tests |
| `tests/fixtures/fake_llama_server.py` | Test double for llama-server |

## Known Limitations

1. **Host restricted to 127.0.0.1** — BENCH-001 only allows loopback binding for security.
2. **No Windows signal support** — Signal escalation uses POSIX signals; Windows uses different process termination.
3. **No durable recovery after SIGKILL** — **Ordinary process cleanup does not provide durable recovery after controller SIGKILL, kernel failure, or machine power loss.** The process group and port cleanup relies on the controller process executing `stop()`. If the controller is killed by SIGKILL (signal 9), kernel panic, or power loss, the llama-server process group may survive as orphans and the port may remain in TIME_WAIT state. External supervision (systemd, container runtime) is required for production durability.
4. **No automatic restart** — Failed lifecycles are not automatically retried.
5. **Single runtime instance** — No built-in support for managing multiple concurrent runtimes.
6. **Health endpoint coupling** — Assumes llama-server `/health` endpoint with `{"status": "ok"}` format.
7. **SIGINT/SIGTERM during lifecycle** — Controller interruption (SIGINT/SIGTERM) triggers evidence persistence before re-raising; however, SIGKILL (signal 9) cannot be caught and will leave evidence incomplete.
