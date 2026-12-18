"""Deterministic context benchmark (BENCH-006).

Provides single- and multi-needle retrieval evaluation over local llama.cpp
runtimes with token-budget planning, context-capacity validation and
truncation detection.
"""

from llm_benchkit.context.assembler import (
    MAX_FITTING_ITERATIONS,
    AssembledPrompt,
    PromptAssembler,
    estimate_tokens,
)
from llm_benchkit.context.capacity import (
    CapacityCheck,
    detect_truncation,
    validate_context_capacity,
)
from llm_benchkit.context.dataset import DatasetGenerator, DatasetManifest
from llm_benchkit.context.evaluation import evaluate_retrieval, normalize_response
from llm_benchkit.context.models import (
    CaseState,
    ContextCase,
    ContextCaseResult,
    ContextConfig,
    ContextResult,
    ContextRunStatus,
    ContextStatistics,
    Needle,
    PositionVerification,
    RetrievalMode,
    TruncationResult,
    TruncationStatus,
    case_count_for,
    resolve_context_config,
    stable_fingerprint,
)
from llm_benchkit.context.planner import ContextPlanner
from llm_benchkit.context.runner import ContextRunner

__all__ = [
    "MAX_FITTING_ITERATIONS",
    "AssembledPrompt",
    "CapacityCheck",
    "CaseState",
    "ContextCase",
    "ContextCaseResult",
    "ContextConfig",
    "ContextPlanner",
    "ContextResult",
    "ContextRunStatus",
    "ContextRunner",
    "ContextStatistics",
    "DatasetGenerator",
    "DatasetManifest",
    "Needle",
    "PositionVerification",
    "PromptAssembler",
    "RetrievalMode",
    "TruncationResult",
    "TruncationStatus",
    "case_count_for",
    "detect_truncation",
    "estimate_tokens",
    "evaluate_retrieval",
    "normalize_response",
    "resolve_context_config",
    "stable_fingerprint",
    "validate_context_capacity",
]
