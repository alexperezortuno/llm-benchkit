"""Custom exceptions for runtime module."""

from pathlib import Path


class RuntimeError(Exception):
    """Base exception for runtime errors."""


class BinaryNotFoundError(RuntimeError, FileNotFoundError):
    """Runtime binary not found."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        super().__init__(f"Runtime binary not found: {self.path}")


class BinaryNotFileError(RuntimeError, ValueError):
    """Runtime binary is not a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        super().__init__(f"Runtime binary is not a file: {self.path}")


class BinaryNotExecutableError(RuntimeError, PermissionError):
    """Runtime binary not executable."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        super().__init__(f"Runtime binary not executable: {self.path}")


class ModelNotFoundError(RuntimeError, FileNotFoundError):
    """Model file not found."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        super().__init__(f"Model file not found: {self.path}")


class ModelNotFileError(RuntimeError, ValueError):
    """Model file is not a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        super().__init__(f"Model file is not a file: {self.path}")


class ModelNotReadableError(RuntimeError, PermissionError):
    """Model file not readable."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        super().__init__(f"Model file not readable: {self.path}")


class InvalidStateError(RuntimeError):
    """Operation not allowed in current state."""

    def __init__(self, operation: str, state: str) -> None:
        self.operation = operation
        self.state = state
        super().__init__(f"Cannot {operation} in state: {state}")


class PortInUseError(RuntimeError):
    """Port already in use."""

    def __init__(self, port: int) -> None:
        self.port = port
        super().__init__(f"Port {port} is already in use. Will not terminate existing process.")


class StartFailedError(RuntimeError):
    """Failed to start runtime."""

    def __init__(self, cause: Exception) -> None:
        self.cause = cause
        super().__init__(f"Failed to start runtime: {cause}")


class FlagConflictError(RuntimeError, ValueError):
    """Extra argument conflicts with managed flag."""

    def __init__(self, arg: str, managed_flags: set[str]) -> None:
        self.arg = arg
        self.managed_flags = managed_flags
        super().__init__(
            f"Extra argument '{arg}' conflicts with managed flag. "
            f"Managed flags: {sorted(managed_flags)}"
        )


class HostOverrideError(RuntimeError, ValueError):
    """Extra argument attempts to override host."""

    def __init__(self) -> None:
        super().__init__("Extra arguments cannot override host binding")


class PortOverrideError(RuntimeError, ValueError):
    """Extra argument attempts to override port."""

    def __init__(self) -> None:
        super().__init__("Extra arguments cannot override port")


class MissingFlagsError(RuntimeError, ValueError):
    """Runtime binary missing required flags."""

    def __init__(self, missing: list[str]) -> None:
        self.missing = missing
        super().__init__(
            f"Runtime binary missing required flags: {missing}. "
            f"Check llama.cpp version compatibility."
        )


class FlagVerifyTimeoutError(RuntimeError):
    """Runtime binary --help timed out."""

    def __init__(self) -> None:
        super().__init__("Runtime binary --help timed out")


class FlagVerifyError(RuntimeError):
    """Failed to verify runtime flags."""

    def __init__(self, cause: Exception) -> None:
        self.cause = cause
        super().__init__(f"Failed to verify runtime flags: {cause}")


class ProcessExitedError(RuntimeError):
    """Runtime process exited unexpectedly."""

    def __init__(self, exit_code: int, stdout: str, stderr: str) -> None:
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(
            f"Runtime process exited unexpectedly with code {exit_code}. "
            f"stdout: {stdout[-500:]} stderr: {stderr[-500:]}"
        )


class ReadinessTimeoutError(RuntimeError, TimeoutError):
    """Runtime did not become ready within timeout."""

    def __init__(self, timeout: float) -> None:
        self.timeout = timeout
        super().__init__(f"Runtime did not become ready within {timeout}s")


class MetadataStateError(RuntimeError):
    """Cannot collect metadata in current state."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Cannot collect metadata in state: {state}")


class EvidencePersistenceError(RuntimeError):
    """Failed to persist mandatory evidence files."""

    def __init__(self, cause: Exception, run_dir: Path) -> None:
        self.cause = cause
        self.run_dir = Path(run_dir)
        super().__init__(f"Failed to persist mandatory evidence to {self.run_dir}: {cause}")
