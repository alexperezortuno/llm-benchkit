"""Matrix checkpoint persistence and resume support."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_benchkit.matrix.models import (
    ExecutionState,
    MatrixCheckpointError,
    MatrixPlan,
    MatrixState,
    utc_now,
)

CHECKPOINT_SCHEMA_VERSION = "1.0"


class MatrixLockError(MatrixCheckpointError):
    """Raised when another process holds the matrix run lock."""


class MatrixCheckpointConflictError(MatrixCheckpointError):
    """Raised when a checkpoint is incompatible with the requested resume."""

    def __init__(self, message: str, run_id: str):
        self.run_id = run_id
        super().__init__(message)


@dataclass
class ConfigurationAttempt:
    """One execution attempt of a matrix configuration."""

    attempt: int
    state: str
    started_at: str | None = None
    completed_at: str | None = None
    benchmark_run_id: str | None = None
    runtime_run_id: str | None = None
    error: str | None = None
    error_classification: str | None = None
    evidence_paths: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON."""
        return {
            "attempt": self.attempt,
            "state": self.state,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "benchmark_run_id": self.benchmark_run_id,
            "runtime_run_id": self.runtime_run_id,
            "error": self.error,
            "error_classification": self.error_classification,
            "evidence_paths": self.evidence_paths,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfigurationAttempt":
        """Deserialize from JSON data."""
        return cls(
            attempt=int(data.get("attempt", 0)),
            state=str(data.get("state", ExecutionState.PENDING.value)),
            started_at=data.get("started_at"),
            completed_at=data.get("completed_at"),
            benchmark_run_id=data.get("benchmark_run_id"),
            runtime_run_id=data.get("runtime_run_id"),
            error=data.get("error"),
            error_classification=data.get("error_classification"),
            evidence_paths=dict(data.get("evidence_paths") or {}),
        )


@dataclass
class MatrixCheckpointData:
    """Persisted checkpoint payload."""

    schema_version: str = CHECKPOINT_SCHEMA_VERSION
    matrix_run_id: str = ""
    matrix_name: str = ""
    matrix_definition_fingerprint: str = ""
    baseline_configuration_fingerprint: str = ""
    matrix_state: str = MatrixState.CREATED.value
    created_at: str = ""
    updated_at: str = ""
    completed_at: str = ""

    execution_plan: dict[str, Any] = field(default_factory=dict)
    configuration_ids: list[str] = field(default_factory=list)
    configuration_states: dict[str, str] = field(default_factory=dict)
    configuration_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    attempts: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    benchmark_run_references: dict[str, str] = field(default_factory=dict)
    runtime_evidence_references: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    monitoring_evidence_references: dict[str, dict[str, str]] = field(default_factory=dict)
    cleanup_verification: dict[str, bool] = field(default_factory=dict)
    evidence_paths: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON."""
        return {
            "schema_version": self.schema_version,
            "matrix_run_id": self.matrix_run_id,
            "matrix_name": self.matrix_name,
            "matrix_definition_fingerprint": self.matrix_definition_fingerprint,
            "baseline_configuration_fingerprint": self.baseline_configuration_fingerprint,
            "matrix_state": self.matrix_state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "execution_plan": self.execution_plan,
            "configuration_ids": self.configuration_ids,
            "configuration_states": self.configuration_states,
            "configuration_results": self.configuration_results,
            "attempts": self.attempts,
            "benchmark_run_references": self.benchmark_run_references,
            "runtime_evidence_references": self.runtime_evidence_references,
            "monitoring_evidence_references": self.monitoring_evidence_references,
            "cleanup_verification": self.cleanup_verification,
            "evidence_paths": self.evidence_paths,
            "errors": self.errors,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MatrixCheckpointData":
        """Deserialize from JSON data."""
        obj = cls()
        obj.schema_version = str(data.get("schema_version", CHECKPOINT_SCHEMA_VERSION))
        obj.matrix_run_id = str(data.get("matrix_run_id", ""))
        obj.matrix_name = str(data.get("matrix_name", ""))
        obj.matrix_definition_fingerprint = str(data.get("matrix_definition_fingerprint", ""))
        obj.baseline_configuration_fingerprint = str(
            data.get("baseline_configuration_fingerprint", "")
        )
        obj.matrix_state = str(data.get("matrix_state", MatrixState.CREATED.value))
        obj.created_at = str(data.get("created_at", ""))
        obj.updated_at = str(data.get("updated_at", ""))
        obj.completed_at = str(data.get("completed_at", ""))
        obj.execution_plan = dict(data.get("execution_plan") or {})
        obj.configuration_ids = list(data.get("configuration_ids") or [])
        obj.configuration_states = dict(data.get("configuration_states") or {})
        obj.configuration_results = {
            key: dict(value) for key, value in (data.get("configuration_results") or {}).items()
        }
        obj.attempts = {key: list(value) for key, value in (data.get("attempts") or {}).items()}
        obj.benchmark_run_references = dict(data.get("benchmark_run_references") or {})
        obj.runtime_evidence_references = dict(data.get("runtime_evidence_references") or {})
        obj.monitoring_evidence_references = {
            key: dict(value)
            for key, value in (data.get("monitoring_evidence_references") or {}).items()
        }
        obj.cleanup_verification = {
            key: bool(value) for key, value in (data.get("cleanup_verification") or {}).items()
        }
        obj.evidence_paths = {
            key: dict(value) for key, value in (data.get("evidence_paths") or {}).items()
        }
        obj.errors = dict(data.get("errors") or {})
        return obj

    @classmethod
    def from_plan(cls, plan: MatrixPlan) -> "MatrixCheckpointData":
        """Create checkpoint data from a fresh execution plan."""
        now = utc_now()
        data = cls(
            matrix_run_id=plan.matrix_run_id,
            matrix_name=plan.matrix_name,
            matrix_definition_fingerprint=plan.definition_fingerprint,
            baseline_configuration_fingerprint=plan.baseline_fingerprint,
            matrix_state=MatrixState.CREATED.value,
            created_at=plan.created_at,
            updated_at=now,
            execution_plan=plan.to_dict(),
            configuration_ids=list(plan.execution_order),
        )
        for configuration in plan.configurations:
            data.configuration_states[configuration.id.hash] = configuration.state.value
        return data


class MatrixCheckpoint:
    """Atomic checkpoint storage for a matrix run."""

    def __init__(self, base_dir: Path, run_id: str):
        self.base_dir = Path(base_dir)
        self.run_id = run_id
        self.run_dir = self.base_dir / "matrices" / run_id
        self.checkpoint_file = self.run_dir / "checkpoint.json"
        self.lock_file = self.base_dir / "matrices" / f".{run_id}.lock"

    # ------------------------------------------------------------------
    # Locking
    # ------------------------------------------------------------------
    def acquire_lock(self) -> int:
        """Acquire an exclusive lock for this run.

        Raises:
            MatrixLockError: If another live process holds the lock.
        """
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"pid": os.getpid(), "acquired_at": utc_now()})
        try:
            fd = os.open(self.lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            existing = self._read_lock()
            if existing is not None and self._process_alive(int(existing.get("pid", -1))):
                raise MatrixLockError(
                    f"Matrix run '{self.run_id}' is already locked by pid {existing['pid']}"
                ) from None
            # Stale lock from a dead process.
            self.lock_file.unlink(missing_ok=True)
            return self.acquire_lock()
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        return os.getpid()

    @staticmethod
    def _process_alive(pid: int) -> bool:
        """Return True when the given process id is still running."""
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def release_lock(self) -> None:
        """Release the lock if held by this process."""
        if not self.lock_file.exists():
            return
        existing = self._read_lock()
        if existing is None or existing.get("pid") == os.getpid():
            self.lock_file.unlink(missing_ok=True)

    def is_locked(self) -> bool:
        """Return True when a live process holds the lock."""
        existing = self._read_lock()
        if existing is None:
            return False
        return self._process_alive(int(existing.get("pid", -1)))

    def _read_lock(self) -> dict[str, Any] | None:
        """Read lock payload, returning None when unreadable or stale."""
        if not self.lock_file.exists():
            return None
        try:
            data = json.loads(self.lock_file.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        return data

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, data: MatrixCheckpointData) -> None:
        """Persist checkpoint data atomically.

        The payload is written to a temporary file and then renamed, so a
        crash never leaves a partially written checkpoint behind. Existing
        attempt history is preserved across saves.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        data.updated_at = utc_now()
        payload = json.dumps(data.to_dict(), indent=2, sort_keys=True)

        temp_file = self.checkpoint_file.with_suffix(".json.tmp")
        with temp_file.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temp_file.replace(self.checkpoint_file)

    def load(self) -> MatrixCheckpointData:
        """Load checkpoint data.

        Raises:
            MatrixCheckpointError: If the checkpoint is missing or corrupted.
        """
        if not self.checkpoint_file.exists():
            raise MatrixCheckpointError(f"No checkpoint found for matrix run '{self.run_id}'")
        try:
            raw = self.checkpoint_file.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            raise MatrixCheckpointError(
                f"Checkpoint for matrix run '{self.run_id}' is corrupted: {exc}"
            ) from exc
        if not isinstance(data, dict):
            raise MatrixCheckpointError(
                f"Checkpoint for matrix run '{self.run_id}' is corrupted: payload is not an object"
            )
        checkpoint = MatrixCheckpointData.from_dict(data)
        if not checkpoint.matrix_run_id:
            raise MatrixCheckpointError(
                f"Checkpoint for matrix run '{self.run_id}' is corrupted: missing matrix_run_id"
            )
        return checkpoint

    def exists(self) -> bool:
        """Return True when a checkpoint file exists."""
        return self.checkpoint_file.exists()

    def verify_compatible(
        self,
        checkpoint: MatrixCheckpointData,
        definition_fingerprint: str,
        baseline_fingerprint: str,
    ) -> None:
        """Reject resume when the persisted plan does not match.

        Raises:
            MatrixCheckpointConflictError: On incompatible configuration.
        """
        if checkpoint.matrix_definition_fingerprint != definition_fingerprint:
            raise MatrixCheckpointConflictError(
                "Matrix definition changed since the checkpoint was written; "
                "resume would generate a different execution plan.",
                self.run_id,
            )
        if checkpoint.baseline_configuration_fingerprint != baseline_fingerprint:
            raise MatrixCheckpointConflictError(
                "Baseline configuration changed since the checkpoint was written; "
                "resume would execute different configurations.",
                self.run_id,
            )

    def stale_running_configurations(self, checkpoint: MatrixCheckpointData) -> list[str]:
        """Return configuration IDs left in RUNNING state.

        These are recovered conservatively: they are marked INTERRUPTED and
        never adopted or terminated automatically.
        """
        return [
            config_id
            for config_id, state in checkpoint.configuration_states.items()
            if state == ExecutionState.RUNNING.value
        ]


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "ConfigurationAttempt",
    "MatrixCheckpoint",
    "MatrixCheckpointConflictError",
    "MatrixCheckpointData",
    "MatrixCheckpointError",
    "MatrixLockError",
]
