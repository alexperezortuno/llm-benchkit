"""Configuration models for llm-benchkit."""

import os
import re
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError


class ConfigError(Exception):
    """Base exception for configuration errors."""


class ConfigNotFoundError(ConfigError, FileNotFoundError):
    """Configuration file not found."""


class ConfigEmptyError(ConfigError, ValueError):
    """Configuration file is empty."""


class EnvVarNotFoundError(ConfigError, ValueError):
    """Required environment variable not found."""


def expand_env_var(value: str) -> str:
    """Expand environment variable references in a string."""
    if not isinstance(value, str):
        return value

    pattern = re.compile(r"\$\{([^}]+)\}")

    def replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        if var_name not in os.environ:
            raise PydanticCustomError(
                "env_var_not_found",
                f"Environment variable '{var_name}' not found",
                {"var_name": var_name},
            )
        return os.environ[var_name]

    return pattern.sub(replace, value)


ExpandEnvVar = Annotated[str, BeforeValidator(expand_env_var)]


class RuntimeConfig(BaseModel):
    """Runtime configuration for llama-server."""

    binary: ExpandEnvVar = Field(..., description="Path to llama-server binary")
    host: str = Field(default="127.0.0.1", description="Host to bind to")
    port: int = Field(default=18060, ge=1, le=65535, description="Port to bind to")
    startup_timeout: float = Field(default=300.0, gt=0, description="Startup timeout in seconds")
    shutdown_timeout: float = Field(default=15.0, gt=0, description="Shutdown timeout in seconds")
    health_interval: float = Field(
        default=1.0, gt=0, description="Health check interval in seconds"
    )
    request_timeout: float = Field(default=5.0, gt=0, description="HTTP request timeout in seconds")

    @field_validator("host")
    @classmethod
    def validate_host(cls, v: str) -> str:
        if v != "127.0.0.1":
            raise PydanticCustomError(
                "invalid_host",
                "Only loopback address 127.0.0.1 is allowed for BENCH-001",
                {"host": v},
            )
        return v


class ModelConfig(BaseModel):
    """Model configuration."""

    name: str = Field(..., min_length=1, description="Model identifier")
    path: ExpandEnvVar = Field(..., description="Path to model file (first shard for split models)")


class ParametersConfig(BaseModel):
    """Inference parameters for llama-server."""

    context: int = Field(..., gt=0, description="Context size")
    batch: int = Field(..., gt=0, description="Batch size")
    ubatch: int = Field(..., gt=0, description="Micro-batch size")
    threads: int = Field(..., gt=0, description="Number of threads")
    gpu_layers: int = Field(..., ge=0, description="Number of GPU layers (0 for CPU-only)")
    parallel: int = Field(default=1, gt=0, description="Number of parallel sequences")
    cpu_moe: bool = Field(default=False, description="Enable CPU MoE offloading")
    flash_attn: str = Field(default="auto", description="Flash attention mode")
    cache_type_k: str = Field(default="f16", min_length=1, description="K cache type")
    cache_type_v: str = Field(default="f16", min_length=1, description="V cache type")
    moe_cache_mib: int = Field(default=0, ge=0, description="MoE cache size in MiB")
    moe_cache_cpu_share: float = Field(
        default=0.0, ge=0.0, le=1.0, description="MoE cache CPU share"
    )
    extra_args: list[str] = Field(
        default_factory=list, description="Extra arguments passed to llama-server"
    )

    @field_validator("ubatch")
    @classmethod
    def validate_ubatch(cls, v: int, info: Any) -> int:
        if "batch" in info.data and v > info.data["batch"]:
            raise PydanticCustomError(
                "ubatch_exceeds_batch",
                "ubatch ({ubatch}) cannot exceed batch ({batch})",
                {"ubatch": v, "batch": info.data["batch"]},
            )
        return v

    @field_validator("flash_attn")
    @classmethod
    def validate_flash_attn(cls, v: str) -> str:
        valid = {"on", "off", "auto"}
        if v not in valid:
            raise PydanticCustomError(
                "invalid_flash_attn",
                f"flash_attn must be one of: {valid}",
                {"valid": valid},
            )
        return v

    @field_validator("cache_type_k", "cache_type_v")
    @classmethod
    def validate_cache_type(cls, v: str) -> str:
        if not v:
            raise PydanticCustomError(
                "empty_cache_type",
                "Cache type cannot be empty",
                {},
            )
        return v

    @model_validator(mode="after")
    def validate_moe_config(self) -> "ParametersConfig":
        if self.moe_cache_cpu_share > 0 and self.moe_cache_mib == 0:
            raise PydanticCustomError(
                "moe_cpu_share_requires_cache",
                "moe_cache_cpu_share > 0 requires moe_cache_mib > 0",
                {
                    "moe_cache_mib": self.moe_cache_mib,
                    "moe_cache_cpu_share": self.moe_cache_cpu_share,
                },
            )
        return self


class OutputConfig(BaseModel):
    """Output configuration."""

    directory: str = Field(default="./results", description="Output directory for results")


class MonitoringConfig(BaseModel):
    """Hardware monitoring configuration."""

    enabled: bool = Field(default=False, description="Enable hardware monitoring")
    interval_ms: int = Field(
        default=1000, ge=100, le=60000, description="Sampling interval in milliseconds"
    )
    baseline_seconds: float = Field(
        default=3.0, ge=0, description="Baseline collection duration in seconds"
    )
    post_cleanup_seconds: float = Field(
        default=3.0, ge=0, description="Post-cleanup collection duration in seconds"
    )
    providers: dict[str, str] = Field(
        default_factory=lambda: {"system": "true", "nvidia": "auto", "apple": "auto"},
        description="Provider modes: system (true/false), nvidia/apple (auto/enabled/disabled)",
    )
    include_process_children: bool = Field(
        default=True, description="Include child processes in metrics"
    )
    failure_policy: str = Field(
        default="best_effort", description="Failure policy: best_effort or strict"
    )

    @field_validator("failure_policy")
    @classmethod
    def validate_failure_policy(cls, v: str) -> str:
        valid = {"best_effort", "strict"}
        if v not in valid:
            raise PydanticCustomError(
                "invalid_failure_policy",
                f"failure_policy must be one of: {valid}",
                {"valid": valid},
            )
        return v

    @field_validator("providers")
    @classmethod
    def validate_providers(cls, v: dict[str, str]) -> dict[str, str]:
        allowed_keys = {"system", "nvidia", "apple"}
        for key in v:
            if key not in allowed_keys:
                raise PydanticCustomError(
                    "invalid_provider",
                    f"Unknown provider: {key}. Allowed: {allowed_keys}",
                    {"allowed": allowed_keys},
                )
        # Validate system provider mode
        if "system" in v and v["system"] not in {"true", "false"}:
            raise PydanticCustomError(
                "invalid_system_provider",
                "system provider must be 'true' or 'false'",
                {},
            )
        # Validate nvidia/apple provider modes
        for key in ("nvidia", "apple"):
            if key in v and v[key] not in {"auto", "enabled", "disabled"}:
                raise PydanticCustomError(
                    "invalid_provider_mode",
                    f"{key} provider must be 'auto', 'enabled', or 'disabled'",
                    {},
                )
        return v


class BenchkitConfig(BaseModel):
    """Root configuration model."""

    runtime: RuntimeConfig
    model: ModelConfig
    parameters: ParametersConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    benchmark: Any = Field(default=None, description="Benchmark configuration (optional)")
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    matrix: Any = Field(default=None, description="Matrix configuration (optional)")

    model_config = {"extra": "forbid"}

    @model_validator(mode="after")
    def validate_split_model(self) -> "BenchkitConfig":
        model_path = Path(self.model.path)
        if model_path.name.endswith("-00001-of-") or "-00001-of-" in model_path.name:
            match = re.search(r"-00001-of-(\d+)", model_path.name)
            if match:
                shard_count = int(match.group(1))
                parent = model_path.parent
                stem = model_path.name.replace("-00001-of-", "-{shard:05d}-of-")
                for i in range(2, shard_count + 1):
                    shard_name = stem.format(shard=i)
                    shard_path = parent / shard_name
                    if not shard_path.exists():
                        raise PydanticCustomError(
                            "missing_model_shard",
                            f"Missing model shard: {shard_path}",
                            {"shard_path": str(shard_path)},
                        )
                    if not os.access(shard_path, os.R_OK):
                        raise PydanticCustomError(
                            "unreadable_model_shard",
                            f"Model shard not readable: {shard_path}",
                            {"shard_path": str(shard_path)},
                        )
        return self


def load_config(path: str | Path) -> BenchkitConfig:
    """Load and validate configuration from YAML file."""
    import yaml

    config_path = Path(path)
    if not config_path.exists():
        raise ConfigNotFoundError(config_path) from None

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        raise ConfigEmptyError() from None

    return BenchkitConfig(**data)


def load_config_with_env(path: str | Path, env: dict[str, str] | None = None) -> BenchkitConfig:
    """Load configuration with custom environment for expansion."""
    import yaml

    config_path = Path(path)
    if not config_path.exists():
        raise ConfigNotFoundError(config_path) from None

    with config_path.open("r", encoding="utf-8") as f:
        content = f.read()

    if env is not None:
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if var_name not in env:
                raise EnvVarNotFoundError(var_name) from None
            return env[var_name]

        content = pattern.sub(replace, content)

    data = yaml.safe_load(content)
    if data is None:
        raise ConfigEmptyError() from None

    return BenchkitConfig(**data)


def load_matrix_config(path: str | Path) -> tuple[BenchkitConfig, "MatrixConfig"]:  # ruff: ignore[undefined-name]
    """Load a configuration file and extract its validated matrix section.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Tuple of the baseline configuration and the validated matrix definition.

    Raises:
        ConfigError: If the file is missing, empty or the matrix section is invalid.
    """
    from llm_benchkit.matrix import MatrixConfig

    config_path = Path(path)
    if not config_path.exists():
        raise ConfigNotFoundError(config_path) from None

    import yaml

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        raise ConfigEmptyError() from None

    matrix_data = data.get("matrix")
    if matrix_data is None:
        raise ConfigError(f"No 'matrix' section found in {config_path}") from None

    baseline = BenchkitConfig(**{k: v for k, v in data.items() if k != "matrix"})
    return baseline, MatrixConfig(**matrix_data)
