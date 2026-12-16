"""Runtime lifecycle manager for llama.cpp server."""

import asyncio
import json
import logging
import os
import signal
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from llm_benchkit.config import BenchkitConfig
from llm_benchkit.runtime.exceptions import (
    BinaryNotExecutableError,
    BinaryNotFileError,
    BinaryNotFoundError,
    EvidencePersistenceError,
    FlagConflictError,
    FlagVerifyError,
    FlagVerifyTimeoutError,
    HostOverrideError,
    InvalidStateError,
    MetadataStateError,
    MissingFlagsError,
    ModelNotFileError,
    ModelNotFoundError,
    ModelNotReadableError,
    PortInUseError,
    PortOverrideError,
    ProcessExitedError,
    ReadinessTimeoutError,
    StartFailedError,
)

logger = logging.getLogger(__name__)

HTTP_OK = 200


class RuntimeState(StrEnum):
    """Runtime lifecycle states."""

    CREATED = "CREATED"
    STARTING = "STARTING"
    READY = "READY"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


@dataclass
class SignalEscalation:
    """Record of signal escalation during shutdown."""

    signal: str
    timestamp: str
    success: bool


@dataclass
class LifecycleResult:
    """Complete lifecycle execution result."""

    schema_version: str = "1.0"
    run_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    model_name: str = ""
    runtime_binary: str = ""
    runtime_version: str | None = None
    effective_args: list[str] = field(default_factory=list)
    pid: int | None = None
    pgid: int | None = None
    start_timestamp: str | None = None
    readiness_timestamp: str | None = None
    startup_duration: float | None = None
    shutdown_duration: float | None = None
    exit_code: int | None = None
    termination_signal: str | None = None
    signal_escalation_history: list[SignalEscalation] = field(default_factory=list)
    final_state: RuntimeState = RuntimeState.CREATED
    process_exit_verified: bool = False
    process_group_cleanup_verified: bool = False
    port_release_verified: bool = False
    overall_status: str = "PENDING"
    failure_reason: str | None = None
    evidence_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        data["final_state"] = self.final_state.value
        return data


class LlamaCppRuntime:
    """Lifecycle manager for llama.cpp server process."""

    def __init__(self, config: BenchkitConfig, evidence_dir: Path | None = None):
        self.config = config
        self.evidence_dir = evidence_dir
        self.state = RuntimeState.CREATED
        self.process: subprocess.Popen | None = None
        self.pgid: int | None = None
        self.stdout_log: Path | None = None
        self.stderr_log: Path | None = None
        self.lifecycle = LifecycleResult(
            model_name=config.model.name,
            runtime_binary=config.runtime.binary,
        )
        self._start_time: float | None = None
        self._readiness_time: float | None = None
        self._shutdown_start_time: float | None = None
        self._stdout_file: Any | None = None
        self._stderr_file: Any | None = None

    def build_args(self) -> list[str]:
        """Build deterministic argument vector for llama-server."""
        params = self.config.parameters
        args = [
            self.config.runtime.binary,
            "-m",
            self.config.model.path,
            "--host",
            self.config.runtime.host,
            "--port",
            str(self.config.runtime.port),
        ]

        if params.gpu_layers > 0:
            args.extend(["-ngl", str(params.gpu_layers)])

        if params.cpu_moe:
            args.append("-cmoe")

        args.extend(["-t", str(params.threads)])
        args.extend(["-c", str(params.context)])
        args.extend(["-b", str(params.batch)])
        args.extend(["-ub", str(params.ubatch)])

        if params.flash_attn != "auto":
            args.extend(["-fa", params.flash_attn])

        args.extend(["-ctk", params.cache_type_k])
        args.extend(["-ctv", params.cache_type_v])

        if params.parallel >= 1:
            args.extend(["-np", str(params.parallel)])

        if params.moe_cache_mib > 0:
            args.extend(["--moe-cache-mib", str(params.moe_cache_mib)])
            if params.moe_cache_cpu_share > 0:
                args.extend(["--moe-cache-cpu-share", str(params.moe_cache_cpu_share)])

        managed_flags = {
            "-m",
            "--model",
            "--host",
            "-h",
            "--port",
            "-p",
            "-ngl",
            "--gpu-layers",
            "-cmoe",
            "--cpu-moe",
            "-t",
            "--threads",
            "-c",
            "--ctx-size",
            "-b",
            "--batch-size",
            "-ub",
            "--ubatch-size",
            "-fa",
            "--flash-attn",
            "-ctk",
            "--cache-type-k",
            "-ctv",
            "--cache-type-v",
            "-np",
            "--parallel",
            "--moe-cache-mib",
            "--moe-cache-cpu-share",
        }

        for extra_arg in params.extra_args:
            if extra_arg in managed_flags:
                raise FlagConflictError(extra_arg, managed_flags)
            if extra_arg.startswith("--host") or extra_arg.startswith("-h"):
                raise HostOverrideError()
            if extra_arg.startswith("--port") or extra_arg.startswith("-p"):
                raise PortOverrideError()
            args.append(extra_arg)

        return args

    def validate_binary(self) -> None:
        """Validate that the runtime binary exists and is executable."""
        binary_path = Path(self.config.runtime.binary)
        if not binary_path.exists():
            raise BinaryNotFoundError(binary_path)
        if not binary_path.is_file():
            raise BinaryNotFileError(binary_path)
        if not os.access(binary_path, os.X_OK):
            raise BinaryNotExecutableError(binary_path)

    @staticmethod
    def validate_binary_for_testing(binary_path: Path) -> None:
        """Validate binary for testing (allows fake binaries)."""
        if not binary_path.exists():
            raise BinaryNotFoundError(binary_path)
        if not binary_path.is_file():
            raise BinaryNotFileError(binary_path)
        if not os.access(binary_path, os.X_OK):
            raise BinaryNotExecutableError(binary_path)

    def validate_model(self) -> None:
        """Validate that the model file exists and is readable."""
        model_path = Path(self.config.model.path)
        if not model_path.exists():
            raise ModelNotFoundError(model_path)
        if not model_path.is_file():
            raise ModelNotFileError(model_path)
        if not os.access(model_path, os.R_OK):
            raise ModelNotReadableError(model_path)

    def check_port_available(self) -> bool:
        """Check if the configured port is available."""
        import socket

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.settimeout(1)
                result = sock.connect_ex((self.config.runtime.host, self.config.runtime.port))
                return result != 0
        except Exception:
            return False

    def _run_help_command(self) -> str:
        """Run binary --help and return output."""
        result = subprocess.run(
            [self.config.runtime.binary, "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout + result.stderr

    def _collect_runtime_version(self) -> str | None:
        """Collect runtime version from binary --version flag.

        Does not start a model server. Uses bounded timeout.
        Returns None if version cannot be determined.
        """
        try:
            result = subprocess.run(
                [self.config.runtime.binary, "--version"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except Exception:
            return None

        output = (result.stdout or result.stderr).strip()
        return output if output else None

    def _check_required_flags(self, help_text: str) -> list[str]:
        """Check required flags in help text, return missing flags."""
        required_flags = [
            ("-m", "--model"),
            ("--host",),
            ("--port",),
            ("-ngl", "--gpu-layers"),
            ("-t", "--threads"),
            ("-c", "--ctx-size"),
            ("-b", "--batch-size"),
            ("-ub", "--ubatch-size"),
            ("-fa", "--flash-attn"),
            ("-ctk", "--cache-type-k"),
            ("-ctv", "--cache-type-v"),
            ("-np", "--parallel"),
        ]

        if self.config.parameters.cpu_moe:
            required_flags.append(("-cmoe", "--cpu-moe"))

        if self.config.parameters.moe_cache_mib > 0:
            required_flags.append(("--moe-cache-mib",))
            if self.config.parameters.moe_cache_cpu_share > 0:
                required_flags.append(("--moe-cache-cpu-share",))

        missing = []
        for flag_group in required_flags:
            found = any(flag in help_text for flag in flag_group)
            if not found:
                missing.append(flag_group[0])
        return missing

    def verify_required_flags(self) -> None:
        """Verify that the binary supports required flags."""
        try:
            help_text = self._run_help_command()
        except subprocess.TimeoutExpired as e:
            raise FlagVerifyTimeoutError() from e
        except Exception as e:
            raise FlagVerifyError(e) from e

        missing = self._check_required_flags(help_text)
        if missing:
            raise MissingFlagsError(missing)

    def create_evidence_dir(self) -> Path:
        """Create unique evidence directory for this run."""
        if self.evidence_dir is None:
            base = Path(self.config.output.directory) / "runtime"
        else:
            base = self.evidence_dir

        run_id = self.lifecycle.run_id
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = base / f"{timestamp}-{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def start(self) -> None:
        """Start the llama-server process."""
        if self.state != RuntimeState.CREATED:
            raise InvalidStateError("start runtime", self.state.value)  # ruff: ignore[raise-exception-with-message]

        self.validate_binary()
        self.validate_model()
        self.verify_required_flags()

        if not self.check_port_available():
            raise PortInUseError(self.config.runtime.port)

        run_dir = self.create_evidence_dir()
        self.stdout_log = run_dir / "runtime.stdout.log"
        self.stderr_log = run_dir / "runtime.stderr.log"

        args = self.build_args()
        self.lifecycle.effective_args = args

        self._stdout_file = self.stdout_log.open("w")
        self._stderr_file = self.stderr_log.open("w")

        try:
            self.process = subprocess.Popen(
                args,
                stdout=self._stdout_file,
                stderr=self._stderr_file,
                start_new_session=True,
                close_fds=True,
            )
        except Exception as e:
            if self._stdout_file:
                self._stdout_file.close()
            if self._stderr_file:
                self._stderr_file.close()
            raise StartFailedError(e) from e

        self.pgid = os.getpgid(self.process.pid)
        self.lifecycle.pid = self.process.pid
        self.lifecycle.pgid = self.pgid
        self._start_time = time.monotonic()
        self.lifecycle.start_timestamp = datetime.now().isoformat()
        self.state = RuntimeState.STARTING

        args_path = run_dir / "arguments.json"
        args_path.write_text(json.dumps(args, indent=2))

        config_path = run_dir / "configuration.json"
        config_path.write_text(json.dumps(self.config.model_dump(), indent=2, default=str))

        self.lifecycle.evidence_paths["arguments"] = str(args_path)
        self.lifecycle.evidence_paths["configuration"] = str(config_path)
        self.lifecycle.evidence_paths["stdout_log"] = str(self.stdout_log)
        self.lifecycle.evidence_paths["stderr_log"] = str(self.stderr_log)

        # Collect runtime version from binary --version (does not start model server)
        self.lifecycle.runtime_version = self._collect_runtime_version()

    async def wait_until_ready(self) -> None:
        """Wait for runtime to become ready via health checks."""
        if self.state != RuntimeState.STARTING:
            raise InvalidStateError("wait for readiness", self.state.value)  # ruff: ignore[raise-exception-with-message]

        deadline = self._start_time + self.config.runtime.startup_timeout
        interval = self.config.runtime.health_interval
        request_timeout = self.config.runtime.request_timeout

        async with httpx.AsyncClient(timeout=request_timeout) as client:
            while time.monotonic() < deadline:
                if self.process is not None and self.process.poll() is not None:
                    self._handle_unexpected_exit()

                if await self._check_health(client):
                    self._mark_ready()
                    return

                await asyncio.sleep(interval)

        if self.process is not None and self.process.poll() is None:
            self.stop()

        raise ReadinessTimeoutError(self.config.runtime.startup_timeout)

    def _handle_unexpected_exit(self) -> None:
        """Handle unexpected process exit during readiness wait."""
        assert self.process is not None
        exit_code = self.process.returncode
        stdout_content = self.stdout_log.read_text() if self.stdout_log else ""
        stderr_content = self.stderr_log.read_text() if self.stderr_log else ""
        raise ProcessExitedError(exit_code, stdout_content, stderr_content)

    async def _check_health(self, client: httpx.AsyncClient) -> bool:
        """Check health endpoint, return True if ready."""
        try:
            response = await client.get(
                f"http://{self.config.runtime.host}:{self.config.runtime.port}/health"
            )
        except (httpx.ConnectError, httpx.TimeoutException, json.JSONDecodeError):
            return False
        except Exception:
            return False

        if response.status_code != HTTP_OK:
            return False

        data = response.json()
        return data.get("status") == "ok"

    def _mark_ready(self) -> None:
        """Mark runtime as ready and record timing."""
        self._readiness_time = time.monotonic()
        self.lifecycle.readiness_timestamp = datetime.now().isoformat()
        self.lifecycle.startup_duration = self._readiness_time - self._start_time
        self.state = RuntimeState.READY

    async def collect_metadata(self) -> dict[str, Any]:
        """Collect runtime metadata after readiness."""
        if self.state != RuntimeState.READY:
            raise MetadataStateError(self.state.value)

        metadata = {}
        request_timeout = self.config.runtime.request_timeout

        async with httpx.AsyncClient(timeout=request_timeout) as client:
            metadata["props"] = await self._fetch_json(
                client, f"http://{self.config.runtime.host}:{self.config.runtime.port}/props"
            )
            metadata["models"] = await self._fetch_json(
                client,
                f"http://{self.config.runtime.host}:{self.config.runtime.port}/v1/models",
            )

        metadata = {k: v for k, v in metadata.items() if v is not None}

        # Use version from binary --version if available; otherwise try /props endpoint
        if self.lifecycle.runtime_version is None and "props" in metadata:
            props = metadata["props"]
            self.lifecycle.runtime_version = props.get("version")

        return metadata

    @staticmethod
    async def _fetch_json(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
        """Fetch JSON from endpoint, return None on failure."""
        try:
            response = await client.get(url)
        except Exception as e:
            logger.debug(f"Failed to collect {url}: {e}")
            return None

        if response.status_code != HTTP_OK:
            return None

        return response.json()

    def stop(self) -> None:
        """Stop the runtime process with signal escalation."""
        if self.state in {RuntimeState.STOPPED, RuntimeState.FAILED}:
            return

        if self.state == RuntimeState.CREATED:
            self.state = RuntimeState.STOPPED
            return

        self.state = RuntimeState.STOPPING
        self._shutdown_start_time = time.monotonic()

        if self.process is None:
            self._finalize_stop()
            return

        escalation_signals = [
            (signal.SIGINT, "SIGINT"),
            (signal.SIGTERM, "SIGTERM"),
            (signal.SIGKILL, "SIGKILL"),
        ]

        shutdown_timeout = self.config.runtime.shutdown_timeout
        deadline = self._shutdown_start_time + shutdown_timeout

        for sig, sig_name in escalation_signals:
            if self.process.poll() is not None:
                break

            if time.monotonic() >= deadline:
                break

            try:
                if self.pgid is not None:
                    os.killpg(self.pgid, sig)
                else:
                    self.process.send_signal(sig)
            except ProcessLookupError:
                break
            except Exception as e:
                logger.warning(f"Failed to send {sig_name}: {e}")

            self.lifecycle.signal_escalation_history.append(
                SignalEscalation(
                    signal=sig_name,
                    timestamp=datetime.now().isoformat(),
                    success=True,
                )
            )

            wait_time = min(2.0, deadline - time.monotonic())
            if wait_time <= 0:
                break

            try:
                self.process.wait(timeout=wait_time)
                break
            except subprocess.TimeoutExpired:
                continue

        self._finalize_stop()

    def _finalize_stop(self) -> None:
        """Finalize stop process and verify cleanup."""
        if self.process is not None:
            try:
                exit_code = self.process.wait(timeout=1)
                self.lifecycle.exit_code = exit_code
            except subprocess.TimeoutExpired:
                self.lifecycle.exit_code = None

        self.lifecycle.final_state = RuntimeState.STOPPED

        if self._shutdown_start_time and self._readiness_time:
            self.lifecycle.shutdown_duration = time.monotonic() - self._shutdown_start_time

        if self.process is not None and self.process.poll() is not None:
            self.lifecycle.process_exit_verified = True

        if self.pgid is not None:
            try:
                os.killpg(self.pgid, 0)
                self.lifecycle.process_group_cleanup_verified = False
            except ProcessLookupError:
                self.lifecycle.process_group_cleanup_verified = True
            except Exception:
                self.lifecycle.process_group_cleanup_verified = False

        self.lifecycle.port_release_verified = self.check_port_available()

        if self._stdout_file:
            self._stdout_file.close()
        if self._stderr_file:
            self._stderr_file.close()

        # Only set overall_status if not already a failure state
        failure_states = {"FAILED", "EVIDENCE_FAILED"}
        if self.lifecycle.overall_status not in failure_states:
            if self.lifecycle.process_exit_verified and self.lifecycle.port_release_verified:
                self.lifecycle.overall_status = "SUCCESS"
            else:
                self.lifecycle.overall_status = "PARTIAL_CLEANUP"

        self.state = RuntimeState.STOPPED

    async def _execute_lifecycle(self, hold_seconds: float) -> LifecycleResult:
        """Execute the lifecycle steps."""
        self.start()
        await self.wait_until_ready()
        metadata = await self.collect_metadata()

        if hold_seconds > 0:
            await asyncio.sleep(hold_seconds)

        self.stop()

        # Persist evidence if a run directory was created (evidence_paths has configuration)
        if self.lifecycle.evidence_paths.get("configuration"):
            try:
                await self.persist_evidence(metadata)
            except EvidencePersistenceError as e:
                self.lifecycle.overall_status = "EVIDENCE_FAILED"
                self.lifecycle.failure_reason = str(e)
                # Runtime lifecycle itself succeeded, but evidence persistence failed

        return self.lifecycle

    async def _handle_lifecycle_failure(self, error: Exception) -> LifecycleResult:
        """Handle lifecycle failure and return result."""
        self.lifecycle.final_state = RuntimeState.FAILED
        self.lifecycle.overall_status = "FAILED"
        self.lifecycle.failure_reason = str(error)
        self.stop()

        # Persist evidence if a run directory was created
        if self.lifecycle.evidence_paths.get("configuration"):
            try:
                await self.persist_evidence({})
            except EvidencePersistenceError as e:
                # Evidence persistence also failed - record but don't overwrite original failure
                if not self.lifecycle.failure_reason:
                    self.lifecycle.failure_reason = str(e)
                self.lifecycle.overall_status = "EVIDENCE_FAILED"

        return self.lifecycle

    async def run_lifecycle(self, hold_seconds: float = 0) -> LifecycleResult:
        """Execute complete lifecycle: start, wait ready, collect metadata, stop."""
        try:
            return await self._execute_lifecycle(hold_seconds)
        except asyncio.CancelledError:
            # Controller interrupted (SIGINT) - treat as failure but persist evidence
            self.lifecycle.final_state = RuntimeState.FAILED
            self.lifecycle.overall_status = "FAILED"
            self.lifecycle.failure_reason = "Controller interrupted (cancelled)"
            self.stop()

            # Persist evidence if a run directory was created
            if self.lifecycle.evidence_paths.get("configuration"):
                try:
                    await self.persist_evidence({})
                except EvidencePersistenceError as e:
                    if not self.lifecycle.failure_reason:
                        self.lifecycle.failure_reason = str(e)
                    self.lifecycle.overall_status = "EVIDENCE_FAILED"

            # Re-raise to preserve cancellation semantics
            raise
        except KeyboardInterrupt:
            # Direct keyboard interrupt - treat as failure but persist evidence
            self.lifecycle.final_state = RuntimeState.FAILED
            self.lifecycle.overall_status = "FAILED"
            self.lifecycle.failure_reason = "Keyboard interrupt"
            self.stop()

            # Persist evidence if a run directory was created
            if self.lifecycle.evidence_paths.get("configuration"):
                try:
                    await self.persist_evidence({})
                except EvidencePersistenceError as e:
                    if not self.lifecycle.failure_reason:
                        self.lifecycle.failure_reason = str(e)
                    self.lifecycle.overall_status = "EVIDENCE_FAILED"

            # Re-raise
            raise
        except Exception as e:
            return await self._handle_lifecycle_failure(e)

    async def persist_evidence(self, metadata: dict[str, Any]) -> None:
        """Persist lifecycle evidence to disk."""
        run_dir = Path(self.lifecycle.evidence_paths.get("configuration", "")).parent
        if not run_dir.exists():
            return

        try:
            self._write_evidence_files(run_dir, metadata)
        except Exception as e:
            raise EvidencePersistenceError(e, run_dir) from e

    def _write_evidence_files(self, run_dir: Path, metadata: dict[str, Any]) -> None:
        """Write evidence files to run directory."""
        # Pre-populate evidence paths so lifecycle.json includes all 7 mandatory files
        lifecycle_path = run_dir / "lifecycle.json"
        metadata_path = run_dir / "metadata.json"
        report_path = run_dir / "report.md"

        self.lifecycle.evidence_paths["lifecycle"] = str(lifecycle_path)
        self.lifecycle.evidence_paths["metadata"] = str(metadata_path)
        self.lifecycle.evidence_paths["report"] = str(report_path)

        lifecycle_path.write_text(json.dumps(self.lifecycle.to_dict(), indent=2))
        metadata_path.write_text(json.dumps(metadata, indent=2))
        report_path.write_text(self.generate_report())

    def generate_report(self) -> str:
        """Generate human-readable lifecycle report."""
        lines = [
            "# Runtime Lifecycle Report",
            "",
            f"**Run ID:** {self.lifecycle.run_id}",
            f"**Model:** {self.lifecycle.model_name}",
            f"**Runtime Binary:** {self.lifecycle.runtime_binary}",
            f"**Runtime Version:** {self.lifecycle.runtime_version or 'unknown'}",
            f"**Status:** {self.lifecycle.overall_status}",
            f"**Final State:** {self.lifecycle.final_state.value}",
            "",
            "## Timing",
            "",
        ]

        if self.lifecycle.start_timestamp:
            lines.append(f"- **Start:** {self.lifecycle.start_timestamp}")
        if self.lifecycle.readiness_timestamp:
            lines.append(f"- **Ready:** {self.lifecycle.readiness_timestamp}")
        if self.lifecycle.startup_duration is not None:
            lines.append(f"- **Startup Duration:** {self.lifecycle.startup_duration:.2f}s")
        if self.lifecycle.shutdown_duration is not None:
            lines.append(f"- **Shutdown Duration:** {self.lifecycle.shutdown_duration:.2f}s")

        exit_code_str = (
            str(self.lifecycle.exit_code) if self.lifecycle.exit_code is not None else "N/A"
        )
        termination_signal = self.lifecycle.termination_signal or "N/A"
        proc_exit = "✓" if self.lifecycle.process_exit_verified else "✗"
        proc_group = "✓" if self.lifecycle.process_group_cleanup_verified else "✗"
        port_rel = "✓" if self.lifecycle.port_release_verified else "✗"

        lines.extend(
            [
                "",
                "## Process",
                "",
                f"- **PID:** {self.lifecycle.pid or 'N/A'}",
                f"- **PGID:** {self.lifecycle.pgid or 'N/A'}",
                f"- **Exit Code:** {exit_code_str}",
                f"- **Termination Signal:** {termination_signal}",
                "",
                "## Verification",
                "",
                f"- **Process Exit Verified:** {proc_exit}",
                f"- **Process Group Cleanup Verified:** {proc_group}",
                f"- **Port Release Verified:** {port_rel}",
                "",
            ]
        )

        if self.lifecycle.signal_escalation_history:
            lines.append("## Signal Escalation")
            lines.append("")
            for esc in self.lifecycle.signal_escalation_history:
                status = "✓" if esc.success else "✗"
                lines.append(f"- {esc.signal} at {esc.timestamp} [{status}]")
            lines.append("")

        if self.lifecycle.failure_reason:
            lines.extend(
                [
                    "## Failure",
                    "",
                    f"{self.lifecycle.failure_reason}",
                    "",
                ]
            )

        lines.extend(
            [
                "## Evidence",
                "",
            ]
        )

        for key, path in self.lifecycle.evidence_paths.items():
            lines.append(f"- **{key}:** `{path}`")

        return "\n".join(lines)
