"""Configuration matrix engine for llm-benchkit."""

from llm_benchkit.matrix.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    ConfigurationAttempt,
    MatrixCheckpoint,
    MatrixCheckpointConflictError,
    MatrixCheckpointData,
    MatrixCheckpointError,
    MatrixLockError,
)
from llm_benchkit.matrix.evidence import MatrixEvidenceManager
from llm_benchkit.matrix.generator import (
    CartesianGenerator,
    ExplicitGenerator,
    generate_candidates,
)
from llm_benchkit.matrix.models import (
    GROUPED_PARAMETERS,
    PARAMETER_NAMES,
    Configuration,
    ConfigurationID,
    EffectiveParameterOverride,
    ExecutionState,
    MatrixConfig,
    MatrixConfigError,
    MatrixConfigParameters,
    MatrixExecutionConfig,
    MatrixGeneratorError,
    MatrixPlan,
    MatrixRunnerError,
    MatrixState,
    MatrixStrategy,
    compute_fingerprint,
    utc_now,
)
from llm_benchkit.matrix.planner import MatrixPlanner, configuration_identifier
from llm_benchkit.matrix.runner import MatrixRunner

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "GROUPED_PARAMETERS",
    "PARAMETER_NAMES",
    # Core
    "CartesianGenerator",
    "Configuration",
    "ConfigurationAttempt",
    "ConfigurationID",
    "EffectiveParameterOverride",
    "ExecutionState",
    "ExplicitGenerator",
    "MatrixCheckpoint",
    "MatrixCheckpointConflictError",
    "MatrixCheckpointData",
    "MatrixCheckpointError",
    "MatrixConfig",
    "MatrixConfigError",
    "MatrixConfigParameters",
    "MatrixEvidenceManager",
    "MatrixExecutionConfig",
    "MatrixGeneratorError",
    "MatrixLockError",
    "MatrixPlan",
    "MatrixPlanner",
    "MatrixRunner",
    "MatrixRunnerError",
    "MatrixState",
    "MatrixStrategy",
    "compute_fingerprint",
    "configuration_identifier",
    "generate_candidates",
    "utc_now",
]
