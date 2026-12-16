"""Matrix candidate generation."""

import itertools
from typing import Any

from llm_benchkit.matrix.models import (
    GROUPED_PARAMETERS,
    PARAMETER_NAMES,
    EffectiveParameterOverride,
    MatrixConfig,
    MatrixGeneratorError,
    MatrixStrategy,
)


def _value_sort_key(value: Any) -> tuple[int, str, float]:
    """Return a deterministic sort key for parameter values."""
    if isinstance(value, bool):
        return (0, str(value), 0.0)
    if isinstance(value, (int, float)):
        return (1, "", float(value))
    return (2, str(value), 0.0)


def _sorted_unique(values: list[Any]) -> list[Any]:
    """Return sorted unique values, preserving determinism."""
    unique: list[Any] = []
    seen: list[Any] = []
    for value in values:
        if value not in seen:
            seen.append(value)
            unique.append(value)
    return sorted(unique, key=_value_sort_key)


class CartesianGenerator:
    """Generate the Cartesian product of declared parameter dimensions."""

    @staticmethod
    def generate(config: MatrixConfig) -> list[EffectiveParameterOverride]:
        """Return one override per combination.

        Dimension order follows ``PARAMETER_NAMES`` so execution order is
        deterministic regardless of YAML key ordering.

        Raises:
            MatrixGeneratorError: If the product exceeds the configured limit.
        """
        dimensions = config.parameters.defined_dimensions()

        if not dimensions:
            raise MatrixGeneratorError(f"Matrix '{config.name}' defines no parameter dimensions")

        names: list[str] = []
        value_lists: list[list[Any]] = []

        for name in PARAMETER_NAMES:
            values = dimensions.get(name)
            if values is None:
                continue
            names.append(name)
            value_lists.append(_sorted_unique(list(values)))

        total = 1
        for values in value_lists:
            total *= len(values)

        if total > config.execution.max_combinations:
            raise MatrixGeneratorError(
                f"Cartesian product of {total} configurations exceeds "
                f"max_combinations={config.execution.max_combinations}. "
                "Reduce dimensions, use the explicit strategy, or raise the limit."
            )

        overrides: list[EffectiveParameterOverride] = []
        for combination in itertools.product(*value_lists):
            override = EffectiveParameterOverride()
            for name, value in zip(names, combination, strict=True):
                setattr(override, name, value)
            overrides.append(override)

        return overrides


class ExplicitGenerator:
    """Generate configurations from an explicit override list."""

    @staticmethod
    def generate(config: MatrixConfig) -> list[EffectiveParameterOverride]:
        """Return one override per ``include`` entry.

        Raises:
            MatrixGeneratorError: If the list is empty or too large.
        """
        if not config.include:
            raise MatrixGeneratorError(
                f"Matrix '{config.name}' with explicit strategy has no 'include' entries"
            )

        if len(config.include) > config.execution.max_combinations:
            raise MatrixGeneratorError(
                f"Explicit list of {len(config.include)} configurations exceeds "
                f"max_combinations={config.execution.max_combinations}"
            )

        overrides: list[EffectiveParameterOverride] = []
        for entry in config.include:
            unknown = [key for key in entry if key not in PARAMETER_NAMES]
            if unknown:
                raise MatrixGeneratorError(
                    f"Unknown matrix parameter(s) {sorted(unknown)} in explicit entry"
                )
            override = EffectiveParameterOverride()
            for name, value in entry.items():
                setattr(override, name, value)
            overrides.append(override)

        return overrides


def generate_candidates(config: MatrixConfig) -> list[EffectiveParameterOverride]:
    """Generate candidate configurations for the configured strategy."""
    if config.strategy == MatrixStrategy.CARTESIAN:
        return CartesianGenerator.generate(config)
    return ExplicitGenerator.generate(config)


def group_overrides(
    overrides: list[EffectiveParameterOverride],
) -> list[dict[str, Any]]:
    """Return grouped override descriptors for documentation purposes."""
    grouped: list[dict[str, Any]] = []
    for first, second in GROUPED_PARAMETERS:
        values = {
            getattr(override, first, None)
            for override in overrides
            if getattr(override, first, None) is not None
        }
        if values:
            grouped.append({"group": f"{first}+{second}", "values": sorted(map(str, values))})
    return grouped
