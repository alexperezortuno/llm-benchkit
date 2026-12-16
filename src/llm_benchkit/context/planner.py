"""Context benchmark planning (never starts a runtime)."""

from __future__ import annotations

import uuid
from typing import Any

from llm_benchkit.benchmark.models import BenchmarkMode
from llm_benchkit.context.dataset import DatasetGenerator
from llm_benchkit.context.models import (
    ContextCase,
    ContextConfig,
    RetrievalMode,
    case_count_for,
)

PLAN_SCHEMA_VERSION = "1.0"


class ContextPlanner:
    """Build a deterministic context benchmark plan from a resolved config."""

    def __init__(self, config: ContextConfig, mode: BenchmarkMode | None = None):
        self.config = config
        self.mode = mode or BenchmarkMode.STANDARD

    def generate_cases(self) -> list[ContextCase]:
        """Generate the full logical case list in a stable order."""
        generator = DatasetGenerator(self.config.dataset_seed)
        cases: list[ContextCase] = []
        for target in self.config.target_prompt_tokens:
            for position in self.config.needle_positions:
                for mode in self.config.retrieval_modes:
                    for repetition in range(1, self.config.repetitions + 1):
                        cases.append(
                            generator.make_case(
                                target,
                                position,
                                mode,
                                repetition,
                                self.config.multi_needle_count,
                            )
                        )
        return cases

    def plan(self) -> dict[str, Any]:
        """Return a machine-readable plan without starting a runtime."""
        cases = self.generate_cases()
        generator = DatasetGenerator(self.config.dataset_seed)
        manifest = generator.manifest().to_dict()

        breakdown = self._case_breakdown(cases)
        return {
            "schema_version": PLAN_SCHEMA_VERSION,
            "suite": "context",
            "mode": self.mode.value,
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "generator_version": manifest["generator_version"],
            "dataset_seed": self.config.dataset_seed,
            "total_cases": len(cases),
            "case_breakdown": breakdown,
            "max_cases": self.config.max_cases,
            "context_config": self.config.model_dump(mode="json"),
            "cases": [self._case_summary(c) for c in cases],
        }

    def summary(self) -> dict[str, Any]:
        """Return a short planning summary for the CLI."""
        plan = self.plan()
        return {
            "suite": plan["suite"],
            "mode": plan["mode"],
            "dataset_fingerprint": plan["dataset_fingerprint"],
            "generator_version": plan["generator_version"],
            "dataset_seed": plan["dataset_seed"],
            "total_cases": plan["total_cases"],
            "case_breakdown": plan["case_breakdown"],
            "max_cases": plan["max_cases"],
        }

    @staticmethod
    def _case_summary(case: ContextCase) -> dict[str, Any]:
        return {
            "case_id": case.case_id,
            "target_prompt_tokens": case.target_prompt_tokens,
            "needle_position": case.needle_position,
            "retrieval_mode": case.retrieval_mode.value,
            "repetition": case.repetition,
            "needle_count": len(case.needles),
        }

    @staticmethod
    def _case_breakdown(cases: list[ContextCase]) -> dict[str, Any]:
        by_target: dict[int, int] = {}
        by_position: dict[float, int] = {}
        by_mode: dict[str, int] = {}
        for case in cases:
            by_target[case.target_prompt_tokens] = by_target.get(case.target_prompt_tokens, 0) + 1
            by_position[case.needle_position] = by_position.get(case.needle_position, 0) + 1
            by_mode[case.retrieval_mode.value] = by_mode.get(case.retrieval_mode.value, 0) + 1
        return {
            "by_target_prompt_tokens": dict(sorted(by_target.items())),
            "by_needle_position": dict(sorted(by_position.items())),
            "by_retrieval_mode": dict(sorted(by_mode.items())),
        }


def _default_run_id(seed: int) -> str:
    """Return a unique, readable run id for a new context run."""
    return f"context-{seed}-{uuid.uuid4().hex[:8]}"


__all__ = [
    "PLAN_SCHEMA_VERSION",
    "ContextPlanner",
    "case_count_for",
    "_default_run_id",
]
