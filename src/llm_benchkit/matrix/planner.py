"""Matrix execution planning."""

import uuid
from typing import Any

from llm_benchkit.config import BenchkitConfig, ParametersConfig
from llm_benchkit.matrix.generator import generate_candidates
from llm_benchkit.matrix.models import (
    Configuration,
    ConfigurationID,
    EffectiveParameterOverride,
    ExecutionState,
    MatrixConfig,
    MatrixGeneratorError,
    MatrixPlan,
    compute_fingerprint,
    utc_now,
)
from llm_benchkit.runtime import LlamaCppRuntime


def _apply_override(
    parameters: ParametersConfig,
    override: EffectiveParameterOverride,
) -> ParametersConfig:
    """Return a copy of parameters with the override applied."""
    data = parameters.model_dump()
    for name, value in override.active_items():
        data[name] = value
    return ParametersConfig(**data)


def configuration_identifier(
    override: EffectiveParameterOverride,
    baseline_fingerprint: str,
) -> ConfigurationID:
    """Compute the stable identifier for one effective configuration.

    The identifier covers the baseline runtime, model, inference and benchmark
    settings plus the applied overrides. Transient execution metadata is
    excluded.
    """
    payload = {
        "baseline": baseline_fingerprint,
        "overrides": override.to_dict(),
    }
    return ConfigurationID(hash=compute_fingerprint(payload))


class MatrixPlanner:
    """Build a deterministic execution plan for a matrix definition."""

    def __init__(
        self,
        config: MatrixConfig,
        baseline: BenchkitConfig,
        benchmark_fingerprint: str = "",
    ):
        self.config = config
        self.baseline = baseline
        self.benchmark_fingerprint = benchmark_fingerprint

    @property
    def baseline_fingerprint(self) -> str:
        """Fingerprint of the baseline configuration."""
        payload = {
            "runtime": self.baseline.runtime.model_dump(mode="json"),
            "model": self.baseline.model.model_dump(mode="json"),
            "parameters": self.baseline.parameters.model_dump(mode="json"),
            "benchmark": self.benchmark_fingerprint,
        }
        return compute_fingerprint(payload)

    @property
    def definition_fingerprint(self) -> str:
        """Fingerprint of the matrix definition itself."""
        return compute_fingerprint(self.config.model_dump(mode="json"))

    def plan(self, run_id: str = "") -> MatrixPlan:
        """Generate the execution plan.

        Planning never starts a runtime, loads a model or executes inference.

        Args:
            run_id: Identifier of the matrix run. When empty, a unique
                execution identifier is derived from the matrix name, the
                definition fingerprint and a short random execution token. The
                definition fingerprint stays deterministic; the execution token
                makes independent runs distinct.

        Raises:
            MatrixGeneratorError: If candidates cannot be generated.
        """
        candidates = generate_candidates(self.config)

        total_generated = len(candidates)

        # Apply exclusion rules.
        kept: list[EffectiveParameterOverride] = []
        excluded = 0
        for candidate in candidates:
            if any(candidate.matches(rule) for rule in self.config.exclude):
                excluded += 1
                continue
            kept.append(candidate)

        # Remove duplicate effective configurations.
        seen: set[str] = set()
        unique: list[EffectiveParameterOverride] = []
        duplicate = 0
        for candidate in kept:
            identifier = configuration_identifier(candidate, self.baseline_fingerprint)
            if identifier.hash in seen:
                duplicate += 1
                continue
            seen.add(identifier.hash)
            unique.append(candidate)

        # Validate effective configurations.
        validated: list[tuple[EffectiveParameterOverride, str]] = []
        invalid = 0
        for candidate in unique:
            try:
                identifier = configuration_identifier(candidate, self.baseline_fingerprint)
                self._validate(candidate)
            except Exception:
                invalid += 1
                continue
            validated.append((candidate, identifier.hash))

        baseline_fp = self.baseline_fingerprint

        configurations: list[Configuration] = []
        for index, (candidate, identifier_hash) in enumerate(validated):
            effective_args = self._effective_args(candidate)
            configurations.append(
                Configuration(
                    id=ConfigurationID(hash=identifier_hash),
                    override=candidate,
                    index=index,
                    state=ExecutionState.PENDING,
                    evidence_paths={"effective_runtime_args": effective_args},
                )
            )

        plan = MatrixPlan(
            matrix_run_id=run_id or self._default_run_id(),
            matrix_name=self.config.name,
            strategy=self.config.strategy.value,
            baseline_fingerprint=baseline_fp,
            definition_fingerprint=self.definition_fingerprint,
            total_generated=total_generated,
            total=len(configurations),
            excluded=excluded,
            duplicate=duplicate,
            invalid=invalid,
            executable=len(configurations),
            configurations=configurations,
            execution_order=[c.id.hash for c in configurations],
            created_at=utc_now(),
        )
        return plan

    def _default_run_id(self) -> str:
        """Return a unique execution identifier for a new matrix run.

        The identifier combines the matrix name, the definition fingerprint and
        a short random execution token. The name and fingerprint keep the
        identifier readable and traceable; the token guarantees that two
        independent executions of the same definition never share a run
        directory. Resume preserves whatever identifier the original run used.
        """
        slug = "".join(
            character if character.isalnum() or character in "-_" else "-"
            for character in self.config.name
        ).strip("-")
        return f"{slug}-{self.definition_fingerprint[:12]}-{uuid.uuid4().hex[:8]}"

    def _validate(self, override: EffectiveParameterOverride) -> None:
        """Validate the effective configuration against the runtime schema."""
        parameters = _apply_override(self.baseline.parameters, override)
        # Re-validating through Pydantic enforces cross-field rules.
        ParametersConfig(**parameters.model_dump())

    def _effective_args(self, override: EffectiveParameterOverride) -> str:
        """Resolve runtime arguments for an override using BENCH-001 logic."""
        data = self.baseline.model_dump()
        data["parameters"] = _apply_override(self.baseline.parameters, override).model_dump()
        effective = BenchkitConfig(**data)
        runtime = LlamaCppRuntime(effective)
        args = runtime.build_args()
        return " ".join(args)

    def effective_configuration(self, override: EffectiveParameterOverride) -> BenchkitConfig:
        """Return the baseline configuration with the override applied."""
        data = self.baseline.model_dump()
        data["parameters"] = _apply_override(self.baseline.parameters, override).model_dump()
        return BenchkitConfig(**data)

    def summary(self, plan: MatrixPlan) -> dict[str, Any]:
        """Return a machine-readable planning summary."""
        return {
            "matrix_name": plan.matrix_name,
            "strategy": plan.strategy,
            "matrix_run_id": plan.matrix_run_id,
            "baseline_fingerprint": plan.baseline_fingerprint,
            "definition_fingerprint": plan.definition_fingerprint,
            "counts": {
                "total_generated": plan.total_generated,
                "total": plan.total,
                "excluded": plan.excluded,
                "duplicate": plan.duplicate,
                "invalid": plan.invalid,
                "executable": plan.executable,
            },
            "execution_order": plan.execution_order,
            "configurations": [
                {
                    "id": c.id.to_dict(),
                    "index": c.index,
                    "state": c.state.value,
                    "overrides": c.override.to_dict(),
                    "effective_runtime_args": c.evidence_paths.get("effective_runtime_args"),
                }
                for c in plan.configurations
            ],
        }


__all__ = ["MatrixGeneratorError", "MatrixPlanner", "configuration_identifier"]
