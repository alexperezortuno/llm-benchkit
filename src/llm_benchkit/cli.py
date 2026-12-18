"""CLI for llm-benchkit."""

import asyncio
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console
from rich.table import Table

from llm_benchkit import __version__
from llm_benchkit.benchmark import (
    BenchmarkConfig,
    BenchmarkMode,
    BenchmarkRunner,
    BenchmarkSuite,
    apply_mode_defaults,
    create_benchmark_plan,
)
from llm_benchkit.config import load_config, load_matrix_config
from llm_benchkit.context.cli import context_app, context_plan, context_run
from llm_benchkit.matrix import (
    ExecutionState,
    MatrixPlan,
    MatrixPlanner,
    MatrixRunner,
    MatrixState,
)
from llm_benchkit.monitoring import MonitoringConfig, detect_capabilities
from llm_benchkit.results.cli import results_app
from llm_benchkit.runtime import LlamaCppRuntime

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

app = typer.Typer(
    name="llm-benchkit",
    help=(
        "Local-first benchmarking toolkit for evaluating and optimizing "
        "local LLM inference configurations"
    ),
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode="rich",
)

console = Console(stderr=True)

# Hardware sub-app
hardware_app = typer.Typer(
    name="hardware",
    help="Hardware capability inspection and monitoring",
    no_args_is_help=True,
)
app.add_typer(hardware_app, name="hardware")


def version_callback(value: bool) -> None:
    if value:
        typer.echo(f"llm-benchkit {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-v",
            callback=version_callback,
            is_eager=True,
            help="Show version and exit",
        ),
    ] = None,
) -> None:
    """Local-first benchmarking toolkit for evaluating and optimizing
    local LLM inference configurations."""


runtime_app = typer.Typer(
    name="runtime",
    help="Runtime lifecycle management commands",
    no_args_is_help=True,
)
app.add_typer(runtime_app, name="runtime")

benchmark_app = typer.Typer(
    name="benchmark",
    help="Performance benchmark commands",
    no_args_is_help=True,
)
app.add_typer(benchmark_app, name="benchmark")

matrix_app = typer.Typer(
    name="matrix",
    help="Configuration matrix execution engine",
    no_args_is_help=True,
)
app.add_typer(matrix_app, name="matrix")

app.add_typer(results_app, name="results")
app.add_typer(context_app, name="context")


def check_binary(name: str, path: str | None = None) -> dict:
    """Check if a binary is available and executable."""
    result = {
        "name": name,
        "available": False,
        "path": None,
        "version": None,
        "error": None,
    }

    if path:
        binary_path = Path(path)
        if binary_path.exists():
            if binary_path.is_file() and os.access(binary_path, os.X_OK):
                result["available"] = True
                result["path"] = str(binary_path.absolute())
                try:
                    proc = subprocess.run(
                        [str(binary_path), "--version"],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    result["version"] = proc.stdout.strip() or proc.stderr.strip()
                except Exception as e:
                    result["version"] = f"unknown ({e})"
            else:
                result["error"] = "File exists but is not executable"
        else:
            result["error"] = "File does not exist"
        return result

    found = shutil.which(name)
    if found:
        result["available"] = True
        result["path"] = found
        try:
            proc = subprocess.run(
                [found, "--version"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            result["version"] = proc.stdout.strip() or proc.stderr.strip()
        except Exception as e:
            result["version"] = f"unknown ({e})"
    else:
        result["error"] = "Not found in PATH"

    return result


def get_cpu_info() -> dict:
    """Get CPU information."""
    info = {
        "architecture": platform.machine(),
        "logical_count": os.cpu_count(),
        "physical_count": None,
    }
    if psutil is not None:
        info["physical_count"] = psutil.cpu_count(logical=False)
    return info


def get_os_info() -> dict:
    """Get OS information."""
    return {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
    }


@app.command()
def doctor(
    runtime_binary: Annotated[
        str | None,
        typer.Option(
            "--runtime-binary",
            help="Explicit path to llama-server binary for validation",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Inspect the execution environment and report available tools."""
    cpu_info = get_cpu_info()
    os_info = get_os_info()

    llama_server = check_binary("llama-server", runtime_binary)
    nvidia_smi = check_binary("nvidia-smi")
    powermetrics = check_binary("powermetrics")

    result = {
        "application": {
            "name": "llm-benchkit",
            "version": __version__,
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "os": os_info,
        "cpu": cpu_info,
        "tools": {
            "llama_server": llama_server,
            "nvidia_smi": nvidia_smi,
            "powermetrics": powermetrics,
        },
    }

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        return

    # Human-readable output
    console.rule(f"[bold]llm-benchkit {__version__} - Environment Doctor[/bold]")

    # Application info
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    table.add_row("Application", "llm-benchkit")
    table.add_row("Version", __version__)
    console.print(table)

    console.rule("[bold]Python[/bold]")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    table.add_row("Version", platform.python_version())
    table.add_row("Implementation", platform.python_implementation())
    console.print(table)

    console.rule("[bold]Operating System[/bold]")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for key, value in os_info.items():
        table.add_row(key.capitalize(), value)
    console.print(table)

    console.rule("[bold]CPU[/bold]")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    table.add_row("Architecture", cpu_info["architecture"])
    table.add_row("Logical cores", str(cpu_info["logical_count"]))
    if cpu_info["physical_count"]:
        table.add_row("Physical cores", str(cpu_info["physical_count"]))
    console.print(table)

    console.rule("[bold]Tools[/bold]")
    table = Table(show_header=True, box=None, padding=(0, 2))
    table.add_column("Tool", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Path", style="dim")
    table.add_column("Version", style="dim")

    for tool_name, tool_info in result["tools"].items():
        status = "✓ Available" if tool_info["available"] else "✗ Unavailable"
        status_style = "green" if tool_info["available"] else "red"
        path = tool_info["path"] or "-"
        version = tool_info["version"] or tool_info["error"] or "-"
        table.add_row(
            tool_name.replace("_", "-"),
            f"[{status_style}]{status}[/{status_style}]",
            path,
            version,
        )

    console.print(table)


@hardware_app.command("inspect")
def hardware_inspect(
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Inspect hardware capabilities for monitoring without starting any runtime."""
    caps = detect_capabilities()

    if json_output:
        typer.echo(json.dumps(caps.to_dict(), indent=2))
        return

    _print_hardware_capabilities(caps)


def _print_hardware_capabilities(caps) -> None:
    """Print the hardware capability report in human-readable form."""
    # Human-readable output
    console.rule("[bold]Hardware Capabilities[/bold]")

    # OS
    console.rule("[bold]Operating System[/bold]")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for key, value in caps.os.items():
        table.add_row(key.capitalize(), str(value))
    console.print(table)

    # CPU
    console.rule("[bold]CPU[/bold]")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for key, value in caps.cpu.items():
        table.add_row(key.replace("_", " ").capitalize(), str(value))
    console.print(table)

    # Memory
    console.rule("[bold]Memory[/bold]")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    if caps.memory.get("total_bytes"):
        table.add_row("Total", f"{caps.memory['total_bytes'] / (1024**3):.2f} GiB")
    if caps.memory.get("available_bytes"):
        table.add_row("Available", f"{caps.memory['available_bytes'] / (1024**3):.2f} GiB")
    console.print(table)

    # Swap
    console.rule("[bold]Swap[/bold]")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    if caps.swap.get("total_bytes"):
        table.add_row("Total", f"{caps.swap['total_bytes'] / (1024**3):.2f} GiB")
    if caps.swap.get("used_bytes"):
        table.add_row("Used", f"{caps.swap['used_bytes'] / (1024**3):.2f} GiB")
    console.print(table)

    # GPUs
    console.rule("[bold]GPU Devices[/bold]")
    if caps.gpus:
        table = Table(show_header=True, box=None, padding=(0, 2))
        table.add_column("Device ID", style="cyan")
        table.add_column("Name")
        table.add_column("Provider")
        table.add_column("Backend")
        for gpu in caps.gpus:
            table.add_row(
                gpu.get("device_id", "-"),
                gpu.get("name", "-"),
                gpu.get("provider", "-"),
                gpu.get("backend", "-"),
            )
        console.print(table)
    else:
        console.print("No GPU devices detected")

    # Providers
    console.rule("[bold]Monitoring Providers[/bold]")
    table = Table(show_header=True, box=None, padding=(0, 2))
    table.add_column("Provider", style="cyan")
    table.add_column("State")
    table.add_column("Backend")
    table.add_column("Reason")
    table.add_column("Metrics")
    for name, prov in caps.providers.items():
        metrics = prov.get("metrics", {})
        available_metrics = [k for k, v in metrics.items() if v == "available"]
        table.add_row(
            name.capitalize(),
            prov.get("state", "unknown"),
            prov.get("backend", "-"),
            prov.get("reason", "-"),
            f"{len(available_metrics)} available",
        )
    console.print(table)

    console.rule("[bold]Selected Backend[/bold]")
    console.print(caps.selected_backend or "none")


@app.command("plan")
def plan(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file",
            exists=True,
            readable=True,
        ),
    ],
    suite: Annotated[
        BenchmarkSuite,
        typer.Option(
            "--suite",
            help="Benchmark suite to run",
        ),
    ] = BenchmarkSuite.PERFORMANCE,
    mode: Annotated[
        BenchmarkMode | None,
        typer.Option(
            "--mode",
            help="Preset mode (overrides config)",
        ),
    ] = None,
    repetitions: Annotated[
        int | None,
        typer.Option(
            "--repetitions",
            help="Number of measured repetitions (overrides config)",
            min=1,
        ),
    ] = None,
    warmup: Annotated[
        int | None,
        typer.Option(
            "--warmup",
            help="Number of warmup runs (overrides config)",
            min=0,
        ),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens",
            help="Maximum tokens per generation (overrides config)",
            min=1,
        ),
    ] = None,
    fingerprint: Annotated[
        bool,
        typer.Option(
            "--fingerprint",
            help="Enable cryptographic fingerprinting of runtime binary and model",
        ),
    ] = False,
    monitor: Annotated[
        bool | None,
        typer.Option(
            "--monitor/--no-monitor",
            help="Enable/disable hardware monitoring (overrides config)",
        ),
    ] = None,
    monitor_interval_ms: Annotated[
        int | None,
        typer.Option(
            "--monitor-interval-ms",
            help="Monitoring sampling interval in milliseconds (overrides config)",
            min=100,
            max=60000,
        ),
    ] = None,
    monitor_strict: Annotated[
        bool | None,
        typer.Option(
            "--monitor-strict",
            help="Use strict failure policy for monitoring (overrides config)",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Display benchmark execution plan without starting runtime (top-level shortcut)."""
    benchmark_plan(
        config=config,
        suite=suite,
        mode=mode,
        repetitions=repetitions,
        warmup=warmup,
        max_tokens=max_tokens,
        fingerprint=fingerprint,
        monitor=monitor,
        monitor_interval_ms=monitor_interval_ms,
        monitor_strict=monitor_strict,
        json_output=json_output,
    )


@app.command("run")
def run(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file",
            exists=True,
            readable=True,
        ),
    ],
    suite: Annotated[
        BenchmarkSuite,
        typer.Option(
            "--suite",
            help="Benchmark suite to run",
        ),
    ] = BenchmarkSuite.PERFORMANCE,
    mode: Annotated[
        BenchmarkMode | None,
        typer.Option(
            "--mode",
            help="Preset mode (overrides config)",
        ),
    ] = None,
    repetitions: Annotated[
        int | None,
        typer.Option(
            "--repetitions",
            help="Number of measured repetitions (overrides config)",
            min=1,
        ),
    ] = None,
    warmup: Annotated[
        int | None,
        typer.Option(
            "--warmup",
            help="Number of warmup runs (overrides config)",
            min=0,
        ),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens",
            help="Maximum tokens per generation (overrides config)",
            min=1,
        ),
    ] = None,
    fingerprint: Annotated[
        bool,
        typer.Option(
            "--fingerprint",
            help="Enable cryptographic fingerprinting of runtime binary and model",
        ),
    ] = False,
    monitor: Annotated[
        bool | None,
        typer.Option(
            "--monitor/--no-monitor",
            help="Enable/disable hardware monitoring (overrides config)",
        ),
    ] = None,
    monitor_interval_ms: Annotated[
        int | None,
        typer.Option(
            "--monitor-interval-ms",
            help="Monitoring sampling interval in milliseconds (overrides config)",
            min=100,
            max=60000,
        ),
    ] = None,
    monitor_strict: Annotated[
        bool | None,
        typer.Option(
            "--monitor-strict",
            help="Use strict failure policy for monitoring (overrides config)",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Execute complete benchmark lifecycle (top-level shortcut)."""
    benchmark_run(
        config=config,
        suite=suite,
        mode=mode,
        repetitions=repetitions,
        warmup=warmup,
        max_tokens=max_tokens,
        fingerprint=fingerprint,
        monitor=monitor,
        monitor_interval_ms=monitor_interval_ms,
        monitor_strict=monitor_strict,
        json_output=json_output,
    )


@runtime_app.command("validate")
def runtime_validate(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file",
            exists=True,
            readable=True,
        ),
    ],
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Validate configuration file and all referenced paths."""
    try:
        cfg = load_config(config)
        result = {
            "valid": True,
            "config": cfg.model_dump(mode="json"),
        }
    except Exception as e:
        result = {
            "valid": False,
            "error": str(e),
            "error_type": type(e).__name__,
        }

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        return

    if result["valid"]:
        console.print("[green]✓ Configuration is valid[/green]")
        console.print(f"  Model: {cfg.model.name}")
        console.print(f"  Model path: {cfg.model.path}")
        console.print(f"  Runtime binary: {cfg.runtime.binary}")
        console.print(f"  Host: {cfg.runtime.host}:{cfg.runtime.port}")
    else:
        console.print("[red]✗ Configuration invalid[/red]")
        console.print(f"  Error: {result['error']}")
        raise typer.Exit(1)


@runtime_app.command("args")
def runtime_args(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file",
            exists=True,
            readable=True,
        ),
    ],
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Display the effective runtime command arguments."""
    try:
        cfg = load_config(config)
        runtime = LlamaCppRuntime(cfg)
        args = runtime.build_args()
    except Exception as e:
        result = {
            "valid": False,
            "error": str(e),
            "error_type": type(e).__name__,
        }
        if json_output:
            typer.echo(json.dumps(result, indent=2))
        else:
            console.print("[red]✗ Failed to generate arguments[/red]")
            console.print(f"  Error: {e}")
        raise typer.Exit(1) from None

    if json_output:
        result = {
            "valid": True,
            "arguments": args,
            "command": " ".join(f'"{arg}"' if " " in arg else arg for arg in args),
        }
        typer.echo(json.dumps(result, indent=2))
        return

    console.print("[bold]Effective runtime command:[/bold]")
    console.print(" ".join(f'"{arg}"' if " " in arg else arg for arg in args))
    console.print()
    console.print("[bold]Argument vector:[/bold]")
    for i, arg in enumerate(args):
        console.print(f"  [{i}] {arg}")


def _print_lifecycle_result(lifecycle) -> bool:
    """Print human-readable lifecycle result. Return True if successful."""
    status_messages = {
        "SUCCESS": ("[green]✓ Lifecycle check completed successfully[/green]", True),
        "PARTIAL_CLEANUP": (
            "[yellow]⚠ Lifecycle check completed with cleanup issues[/yellow]",
            True,
        ),
        "EVIDENCE_FAILED": (
            "[red]✗ Lifecycle check failed: evidence persistence error[/red]",
            False,
        ),
    }
    default_msg = ("[red]✗ Lifecycle check failed[/red]", False)
    msg, is_success = status_messages.get(lifecycle.overall_status, default_msg)
    console.print(msg)

    console.print(f"  Run ID: {lifecycle.run_id}")
    console.print(f"  Status: {lifecycle.overall_status}")
    console.print(f"  Final State: {lifecycle.final_state.value}")
    if lifecycle.startup_duration is not None:
        console.print(f"  Startup Duration: {lifecycle.startup_duration:.2f}s")
    if lifecycle.shutdown_duration is not None:
        console.print(f"  Shutdown Duration: {lifecycle.shutdown_duration:.2f}s")
    console.print(f"  Process Exit Verified: {'✓' if lifecycle.process_exit_verified else '✗'}")
    console.print(
        f"  Process Group Cleanup: {'✓' if lifecycle.process_group_cleanup_verified else '✗'}"
    )
    console.print(f"  Port Release Verified: {'✓' if lifecycle.port_release_verified else '✗'}")
    if lifecycle.failure_reason:
        console.print(f"  Failure: {lifecycle.failure_reason}")

    if lifecycle.evidence_paths:
        console.print(f"  Evidence: {lifecycle.evidence_paths.get('report', 'N/A')}")

    return is_success


@runtime_app.command("check")
def runtime_check(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file",
            exists=True,
            readable=True,
        ),
    ],
    hold_seconds: Annotated[
        float,
        typer.Option(
            "--hold-seconds",
            help="Seconds to hold runtime after readiness before shutdown (0-300)",
            min=0,
            max=300,
        ),
    ] = 0.0,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Execute complete lifecycle check: validate, start, wait ready,
    collect metadata, stop, verify."""
    try:
        cfg = load_config(config)
    except Exception as e:
        result = {
            "valid": False,
            "error": str(e),
            "error_type": type(e).__name__,
        }
        if json_output:
            typer.echo(json.dumps(result, indent=2))
        else:
            console.print("[red]✗ Failed to load configuration[/red]")
            console.print(f"  Error: {e}")
        raise typer.Exit(1) from None

    runtime = LlamaCppRuntime(cfg)
    lifecycle = asyncio.run(runtime.run_lifecycle(hold_seconds=hold_seconds))

    if json_output:
        result = lifecycle.to_dict()
        result["valid"] = True
        typer.echo(json.dumps(result, indent=2))
        return

    if not _print_lifecycle_result(lifecycle):
        raise typer.Exit(1)


def _load_benchmark_config(config: Path) -> tuple:
    """Load base config and extract/validate benchmark section."""

    cfg = load_config(config)
    base_config = cfg

    # Extract benchmark config from YAML if present
    import yaml

    with config.open("r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f)

    benchmark_data = raw_data.get("benchmark", {}) if raw_data else {}

    # Build benchmark config with defaults
    bench_config = BenchmarkConfig(**benchmark_data)
    return base_config, bench_config


def _build_cli_overrides(
    mode: BenchmarkMode | None,
    repetitions: int | None,
    warmup: int | None,
    max_tokens: int | None,
) -> dict:
    """Build CLI overrides dict, only including explicitly provided values."""
    overrides = {}
    if mode is not None:
        overrides["mode"] = mode
    if repetitions is not None:
        overrides["repetitions"] = repetitions
    if warmup is not None:
        overrides["warmup_runs"] = warmup
    if max_tokens is not None:
        overrides["max_tokens"] = max_tokens
    return overrides


def _build_monitoring_cli_overrides(
    monitor: bool | None,
    monitor_interval_ms: int | None,
    monitor_strict: bool | None,
) -> dict:
    """Build monitoring CLI overrides dict."""
    overrides = {}
    if monitor is not None:
        overrides["enabled"] = monitor
    if monitor_interval_ms is not None:
        overrides["interval_ms"] = monitor_interval_ms
    if monitor_strict is not None:
        overrides["failure_policy"] = "strict" if monitor_strict else "best_effort"
    return overrides


@benchmark_app.command("plan")
def benchmark_plan(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file",
            exists=True,
            readable=True,
        ),
    ],
    suite: Annotated[
        BenchmarkSuite,
        typer.Option(
            "--suite",
            help="Benchmark suite to run",
        ),
    ] = BenchmarkSuite.PERFORMANCE,
    mode: Annotated[
        BenchmarkMode | None,
        typer.Option(
            "--mode",
            help="Preset mode (overrides config)",
        ),
    ] = None,
    repetitions: Annotated[
        int | None,
        typer.Option(
            "--repetitions",
            help="Number of measured repetitions (overrides config)",
            min=1,
        ),
    ] = None,
    warmup: Annotated[
        int | None,
        typer.Option(
            "--warmup",
            help="Number of warmup runs (overrides config)",
            min=0,
        ),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens",
            help="Maximum tokens per generation (overrides config)",
            min=1,
        ),
    ] = None,
    fingerprint: Annotated[
        bool,
        typer.Option(
            "--fingerprint",
            help="Enable cryptographic fingerprinting of runtime binary and model",
        ),
    ] = False,
    monitor: Annotated[
        bool | None,
        typer.Option(
            "--monitor/--no-monitor",
            help="Enable/disable hardware monitoring (overrides config)",
        ),
    ] = None,
    monitor_interval_ms: Annotated[
        int | None,
        typer.Option(
            "--monitor-interval-ms",
            help="Monitoring sampling interval in milliseconds (overrides config)",
            min=100,
            max=60000,
        ),
    ] = None,
    monitor_strict: Annotated[
        bool | None,
        typer.Option(
            "--monitor-strict",
            help="Use strict failure policy for monitoring (overrides config)",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Display benchmark execution plan without starting runtime."""
    try:
        _execute_benchmark_plan(
            config,
            suite,
            mode,
            repetitions,
            warmup,
            max_tokens,
            fingerprint,
            monitor,
            monitor_interval_ms,
            monitor_strict,
            json_output,
        )
    except Exception as e:
        if json_output:
            result = {"valid": False, "error": str(e), "error_type": type(e).__name__}
            typer.echo(json.dumps(result, indent=2))
        else:
            console.print("[red]✗ Failed to generate plan[/red]")
            console.print(f"  Error: {e}")
        raise typer.Exit(1) from None


def _execute_benchmark_plan(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    config: Path,
    suite: BenchmarkSuite,
    mode: BenchmarkMode | None,
    repetitions: int | None,
    warmup: int | None,
    max_tokens: int | None,
    fingerprint: bool,
    monitor: bool | None,
    monitor_interval_ms: int | None,
    monitor_strict: bool | None,
    json_output: bool,
) -> None:
    """Execute benchmark plan generation logic."""
    if suite == BenchmarkSuite.CONTEXT:
        context_plan(config=config, mode=mode, json_output=json_output)
        return

    base_config, bench_config = _load_benchmark_config(config)

    # Apply suite override
    if suite:
        bench_config.suite = suite

    # Apply CLI overrides with deterministic precedence
    cli_overrides = _build_cli_overrides(mode, repetitions, warmup, max_tokens)
    effective_config = apply_mode_defaults(bench_config, cli_overrides)

    # Apply monitoring CLI overrides
    monitoring_cli_overrides = _build_monitoring_cli_overrides(
        monitor, monitor_interval_ms, monitor_strict
    )
    if monitoring_cli_overrides:
        # Merge with existing monitoring config
        existing_monitoring = base_config.monitoring.model_dump() if base_config.monitoring else {}
        merged = {**existing_monitoring, **monitoring_cli_overrides}
        base_config.monitoring = MonitoringConfig(**merged)

    # Create execution plan
    plan = create_benchmark_plan(base_config, effective_config)
    plan["fingerprinting_enabled"] = fingerprint
    plan["output_directory"] = str(Path(base_config.output.directory) / "benchmarks")
    plan["monitoring"] = base_config.monitoring.model_dump(mode="json")

    if json_output:
        typer.echo(json.dumps(plan, indent=2))
        return

    # Human-readable output
    console.rule("[bold]Benchmark Execution Plan[/bold]")
    console.print(f"Suite: {plan['suite']}")
    console.print(f"Mode: {plan['mode']}")
    console.print(f"First-request count: {plan['first_request_count']}")
    console.print(f"Warmup count: {plan['warmup_count']}")
    console.print(f"Measured repetition count: {plan['measured_repetition_count']}")
    console.print(f"Total inference requests: {plan['total_inference_requests']}")
    console.print(f"Requested tokens per inference: {plan['tokens_per_inference']}")
    console.print(f"Total requested generation tokens: {plan['total_requested_generation_tokens']}")
    console.print(f"Output location: {plan['output_directory']}")
    console.print(f"Fingerprinting enabled: {plan['fingerprinting_enabled']}")
    console.print(f"Context validation: {plan['context_validation']}")
    if plan.get("monitoring"):
        mon = plan["monitoring"]
        console.print(f"Monitoring enabled: {mon.get('enabled', False)}")
        if mon.get("enabled"):
            console.print(f"  Interval: {mon.get('interval_ms', 1000)} ms")
            console.print(f"  Baseline: {mon.get('baseline_seconds', 3)}s")
            console.print(f"  Post-cleanup: {mon.get('post_cleanup_seconds', 3)}s")
            console.print(f"  Providers: {mon.get('providers', {})}")
            console.print(f"  Failure policy: {mon.get('failure_policy', 'best_effort')}")


def _print_benchmark_result(result, json_output: bool = False) -> bool:
    """Print human-readable benchmark result. Return True if successful."""
    if json_output:
        return result.status.value == "SUCCESS"

    _print_status_header(result)
    _print_runtime_info(result)
    _print_timing_info(result)
    _print_statistics(result)
    _print_cleanup_info(result)
    _print_evidence_info(result)
    _print_error_info(result)

    return result.status.value == "SUCCESS"


def _print_status_header(result) -> None:
    """Print benchmark status header."""
    status_messages = {
        "SUCCESS": "[green]✓ Benchmark completed successfully[/green]",
        "RUNTIME_FAILED": "[red]✗ Benchmark failed: runtime error[/red]",
        "INFERENCE_FAILED": "[red]✗ Benchmark failed: inference error[/red]",
        "MEASUREMENT_FAILED": "[red]✗ Benchmark failed: measurement error[/red]",
        "INTERRUPTED": "[yellow]⚠ Benchmark interrupted[/yellow]",
        "EVIDENCE_FAILED": "[red]✗ Benchmark failed: evidence persistence error[/red]",
    }
    msg = status_messages.get(
        result.status.value, f"[red]✗ Benchmark failed: {result.status.value}[/red]"
    )
    console.print(msg)

    console.print(f"  Run ID: {result.run_id}")
    console.print(f"  Suite: {result.suite.value}")
    console.print(f"  Mode: {result.mode.value}")
    console.print(f"  Model: {result.model}")
    console.print(f"  Status: {result.status.value}")


def _print_runtime_info(result) -> None:
    """Print runtime information."""
    if result.runtime_status:
        console.print(f"  Runtime Status: {result.runtime_status}")
    if result.runtime_run_id:
        console.print(f"  Runtime Run ID: {result.runtime_run_id}")
    if result.runtime_version:
        console.print(f"  Runtime Version: {result.runtime_version}")


def _print_timing_info(result) -> None:
    """Print timing information."""
    if result.startup_seconds is not None:
        console.print(f"  Startup: {result.startup_seconds:.2f}s")

    if result.first_request and result.first_request.decode_tps:
        console.print(f"  First-request decode: {result.first_request.decode_tps:.2f} t/s")

    if result.measured_samples:
        successful = [s for s in result.measured_samples if s.status.value == "success"]
        console.print(f"  Measured repetitions: {len(successful)}/{len(result.measured_samples)}")


def _print_statistics(result) -> None:
    """Print statistics."""
    if not result.statistics:
        return
    stats = result.statistics
    if stats.mean_decode_tps:
        console.print(f"  Mean decode: {stats.mean_decode_tps:.2f} t/s")
    if stats.median_decode_tps:
        console.print(f"  Median decode: {stats.median_decode_tps:.2f} t/s")
    if stats.effective_decode_tps:
        console.print(f"  Effective decode: {stats.effective_decode_tps:.2f} t/s")
    if stats.mean_prefill_tps:
        console.print(f"  Mean prefill: {stats.mean_prefill_tps:.2f} t/s")
    if stats.mean_ttft_ms:
        console.print(f"  Mean TTFT: {stats.mean_ttft_ms:.2f} ms")
    if stats.stdev_decode_tps:
        console.print(f"  Decode standard deviation: {stats.stdev_decode_tps:.2f} t/s")
    if stats.cv_decode_tps:
        console.print(f"  Decode CV: {stats.cv_decode_tps:.2f}%")


def _print_cleanup_info(result) -> None:
    """Print cleanup verification info."""
    if not result.cleanup_verification:
        return
    cv = result.cleanup_verification
    proc_exit = "✓" if cv.get("process_exit_verified") else "✗"
    proc_group = "✓" if cv.get("process_group_cleanup_verified") else "✗"
    port_rel = "✓" if cv.get("port_release_verified") else "✗"
    console.print(f"  Runtime cleanup: Process={proc_exit} Group={proc_group} Port={port_rel}")


def _print_evidence_info(result) -> None:
    """Print evidence path info."""
    if not result.evidence_paths:
        return
    report_path = result.evidence_paths.get("report")
    if report_path:
        console.print(f"  Evidence: {report_path}")


def _print_error_info(result) -> None:
    """Print error info."""
    if result.error:
        console.print(f"  Error: {result.error}")


@benchmark_app.command("run")
def benchmark_run(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file",
            exists=True,
            readable=True,
        ),
    ],
    suite: Annotated[
        BenchmarkSuite,
        typer.Option(
            "--suite",
            help="Benchmark suite to run",
        ),
    ] = BenchmarkSuite.PERFORMANCE,
    mode: Annotated[
        BenchmarkMode | None,
        typer.Option(
            "--mode",
            help="Preset mode (overrides config)",
        ),
    ] = None,
    repetitions: Annotated[
        int | None,
        typer.Option(
            "--repetitions",
            help="Number of measured repetitions (overrides config)",
            min=1,
        ),
    ] = None,
    warmup: Annotated[
        int | None,
        typer.Option(
            "--warmup",
            help="Number of warmup runs (overrides config)",
            min=0,
        ),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-tokens",
            help="Maximum tokens per generation (overrides config)",
            min=1,
        ),
    ] = None,
    fingerprint: Annotated[
        bool,
        typer.Option(
            "--fingerprint",
            help="Enable cryptographic fingerprinting of runtime binary and model",
        ),
    ] = False,
    monitor: Annotated[
        bool | None,
        typer.Option(
            "--monitor/--no-monitor",
            help="Enable/disable hardware monitoring (overrides config)",
        ),
    ] = None,
    monitor_interval_ms: Annotated[
        int | None,
        typer.Option(
            "--monitor-interval-ms",
            help="Monitoring sampling interval in milliseconds (overrides config)",
            min=100,
            max=60000,
        ),
    ] = None,
    monitor_strict: Annotated[
        bool | None,
        typer.Option(
            "--monitor-strict",
            help="Use strict failure policy for monitoring (overrides config)",
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output machine-readable JSON",
        ),
    ] = False,
) -> None:
    """Execute complete benchmark lifecycle."""
    try:
        _execute_benchmark_run(
            config,
            suite,
            mode,
            repetitions,
            warmup,
            max_tokens,
            fingerprint,
            monitor,
            monitor_interval_ms,
            monitor_strict,
            json_output,
        )
    except asyncio.CancelledError:
        if json_output:
            typer.echo(
                json.dumps({"status": "INTERRUPTED", "error": "Controller interrupted"}, indent=2)
            )
        else:
            console.print("[yellow]⚠ Benchmark interrupted[/yellow]")
        raise typer.Exit(130) from None
    except KeyboardInterrupt:
        if json_output:
            typer.echo(
                json.dumps({"status": "INTERRUPTED", "error": "Keyboard interrupt"}, indent=2)
            )
        else:
            console.print("[yellow]⚠ Benchmark interrupted[/yellow]")
        raise typer.Exit(130) from None
    except Exception as e:
        if json_output:
            typer.echo(
                json.dumps(
                    {"valid": False, "error": str(e), "error_type": type(e).__name__}, indent=2
                )
            )
        else:
            console.print("[red]✗ Benchmark failed[/red]")
            console.print(f"  Error: {e}")
        raise typer.Exit(1) from None


def _execute_benchmark_run(  # ruff: ignore[too-many-parameters, too-many-positional-parameters]
    config: Path,
    suite: BenchmarkSuite,
    mode: BenchmarkMode | None,
    repetitions: int | None,
    warmup: int | None,
    max_tokens: int | None,
    fingerprint: bool,
    monitor: bool | None,
    monitor_interval_ms: int | None,
    monitor_strict: bool | None,
    json_output: bool,
) -> None:
    """Execute benchmark run logic."""
    if suite == BenchmarkSuite.CONTEXT:
        context_run(config=config, mode=mode, json_output=json_output)
        return

    base_config, bench_config = _load_benchmark_config(config)

    # Apply suite override
    if suite:
        bench_config.suite = suite

    # Apply CLI overrides with deterministic precedence
    cli_overrides = _build_cli_overrides(mode, repetitions, warmup, max_tokens)
    effective_config = apply_mode_defaults(bench_config, cli_overrides)

    # Apply monitoring CLI overrides
    monitoring_cli_overrides = _build_monitoring_cli_overrides(
        monitor, monitor_interval_ms, monitor_strict
    )
    if monitoring_cli_overrides:
        existing_monitoring = base_config.monitoring.model_dump() if base_config.monitoring else {}
        merged = {**existing_monitoring, **monitoring_cli_overrides}
        base_config.monitoring = MonitoringConfig(**merged)

    # Run benchmark
    runner = BenchmarkRunner(
        config=base_config,
        benchmark_config=effective_config,
        fingerprint=fingerprint,
    )
    result = asyncio.run(runner.run())

    if json_output:
        # Include monitoring summary in JSON output
        output = result.to_dict()
        if result.monitoring_summary:
            output["monitoring_summary"] = result.monitoring_summary.to_dict()
        if result.monitoring_evidence_paths:
            output["monitoring_evidence_paths"] = result.monitoring_evidence_paths
        typer.echo(json.dumps(output, indent=2))
        if result.status.value != "SUCCESS":
            raise typer.Exit(1)
        return

    if not _print_benchmark_result(result):
        raise typer.Exit(1)


# Matrix commands
@matrix_app.command("validate")
def matrix_validate(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file containing a matrix section",
            exists=True,
            readable=True,
        ),
    ],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Validate matrix configuration."""
    try:
        baseline_cfg, matrix_config = load_matrix_config(config)

        result = {
            "valid": True,
            "name": matrix_config.name,
            "strategy": matrix_config.strategy.value,
            "total_params": len(matrix_config.parameters.defined_dimensions()),
            "total_exclusions": len(matrix_config.exclude),
            "total_inclusions": len(matrix_config.include),
            "baseline_model": baseline_cfg.model.name,
            "execution": {
                "max_combinations": matrix_config.execution.max_combinations,
                "continue_on_failure": matrix_config.execution.continue_on_failure,
                "cooldown_seconds": matrix_config.execution.cooldown_seconds,
                "resume": matrix_config.execution.resume,
            },
        }

    except Exception as e:
        result = {"valid": False, "error": str(e), "error_type": type(e).__name__}

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        if not result["valid"]:
            raise typer.Exit(1)
        return

    if result["valid"]:
        console.print("[green]✓ Matrix configuration is valid[/green]")
        console.print(f"  Name: {result['name']}")
        console.print(f"  Strategy: {result['strategy']}")
        console.print(f"  Parameters: {result['total_params']}")
        console.print(f"  Exclusions: {result['total_exclusions']}")
        console.print(f"  Inclusions: {result['total_inclusions']}")
        console.print(f"  Max combinations: {result['execution']['max_combinations']}")
        console.print(f"  Continue on failure: {result['execution']['continue_on_failure']}")
        console.print(f"  Cooldown seconds: {result['execution']['cooldown_seconds']}")
        console.print(f"  Resume enabled: {result['execution']['resume']}")
        return

    console.print("[red]✗ Matrix configuration invalid[/red]")
    console.print(f"  Error: {result['error']}")
    raise typer.Exit(1)


@matrix_app.command("plan")
def matrix_plan(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file containing a matrix section",
            exists=True,
            readable=True,
        ),
    ],
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Display matrix execution plan without starting execution."""
    try:
        baseline_cfg, matrix_config = load_matrix_config(config)
        planner = MatrixPlanner(matrix_config, baseline_cfg)
        plan = planner.plan()
        result = planner.summary(plan)
        result["valid"] = True
    except Exception as e:
        result = {"valid": False, "error": str(e), "error_type": type(e).__name__}

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        if not result.get("valid"):
            raise typer.Exit(1)
        return

    if not result.get("valid"):
        console.print("[red]✗ Failed to generate plan[/red]")
        console.print(f"  Error: {result.get('error', 'Unknown error')}")
        raise typer.Exit(1)

    counts = result["counts"]
    console.rule("[bold]Matrix Execution Plan[/bold]")
    console.print(f"Matrix: {result['matrix_name']}")
    console.print(f"Strategy: {result['strategy']}")
    console.print(f"Baseline fingerprint: {result['baseline_fingerprint']}")
    console.print(f"Definition fingerprint: {result['definition_fingerprint']}")
    console.print()
    console.print("[cyan]Counts[/cyan]")
    console.print(f"  Total generated: {counts['total_generated']}")
    console.print(f"  Excluded: {counts['excluded']}")
    console.print(f"  Duplicates removed: {counts['duplicate']}")
    console.print(f"  Invalid: {counts['invalid']}")
    console.print(f"  Executable: {counts['executable']}")
    console.print()

    table = Table(show_header=True, box=None, padding=(0, 2))
    table.add_column("#", style="cyan")
    table.add_column("Configuration ID", style="dim")
    table.add_column("Overrides")
    for entry in result["configurations"]:
        overrides = ", ".join(f"{k}={v}" for k, v in entry["overrides"].items()) or "-"
        table.add_row(str(entry["index"] + 1), entry["id"]["hash"][:12], overrides)
    console.print(table)


def _load_matrix_inputs(config: Path) -> tuple:
    """Load the baseline configuration, matrix definition and benchmark config."""
    baseline_cfg, matrix_config = load_matrix_config(config)

    bench_data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    bench_config = BenchmarkConfig(**(bench_data.get("benchmark") or {}))
    effective_bench_config = apply_mode_defaults(bench_config, {})

    return baseline_cfg, matrix_config, effective_bench_config


def _execute_matrix_run(
    config: Path,
    limit: int | None,
    json_output: bool,
    resume_run_id: str | None = None,
    retry_failed: bool = False,
) -> int:
    """Execute or resume a matrix run."""

    async def run_matrix() -> int:
        try:
            baseline_cfg, matrix_config, effective_bench_config = _load_matrix_inputs(config)
            planner = MatrixPlanner(matrix_config, baseline_cfg)
            plan = planner.plan(run_id=resume_run_id or "")

            runner = MatrixRunner(
                config=baseline_cfg,
                benchmark_config=effective_bench_config,
                plan=plan,
                evidence_dir=Path(baseline_cfg.output.directory),
                planner=planner,
            )

            if resume_run_id:
                run_result = await runner.resume(
                    retry_failed=retry_failed,
                    cooldown_seconds=matrix_config.execution.cooldown_seconds,
                    limit=limit,
                )
            else:
                run_result = await runner.run(
                    continue_on_failure=matrix_config.execution.continue_on_failure,
                    cooldown_seconds=matrix_config.execution.cooldown_seconds,
                    limit=limit,
                )

            if json_output:
                typer.echo(json.dumps(run_result.to_dict(), indent=2, default=str))
            else:
                _print_matrix_results(run_result)

            return _matrix_exit_code(run_result)
        except (KeyboardInterrupt, asyncio.CancelledError):
            if json_output:
                typer.echo(json.dumps({"matrix_state": MatrixState.INTERRUPTED.value}, indent=2))
            else:
                console.print("[yellow]⚠ Matrix execution interrupted[/yellow]")
            return 130
        except Exception as e:
            if json_output:
                typer.echo(
                    json.dumps(
                        {"valid": False, "error": str(e), "error_type": type(e).__name__},
                        indent=2,
                    )
                )
            else:
                console.print("[red]✗ Matrix execution failed[/red]")
                console.print(f"  Error: {e}")
            return 1

    return asyncio.run(run_matrix())


def _matrix_exit_code(plan: MatrixPlan) -> int:
    """Map matrix result to a process exit code.

    0 success, 1 failure, 2 partial execution, 130 interruption.
    """
    states = [c.state for c in plan.configurations]
    if any(s == ExecutionState.INTERRUPTED for s in states):
        return 130
    if any(s == ExecutionState.PENDING for s in states):
        return 2
    if all(s == ExecutionState.SUCCESS for s in states):
        return 0
    if any(s == ExecutionState.SUCCESS for s in states):
        return 2
    return 1


@matrix_app.command("run")
def matrix_run(
    config: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Path to configuration YAML file containing a matrix section",
            exists=True,
            readable=True,
        ),
    ],
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            help="Maximum number of configurations to execute",
            min=1,
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Execute matrix configurations sequentially."""
    raise typer.Exit(_execute_matrix_run(config, limit, json_output))


@matrix_app.command("resume")
def matrix_resume(
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Matrix run ID to resume"),
    ],
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Path to the original configuration YAML file",
            exists=True,
            readable=True,
        ),
    ] = None,
    retry_failed: Annotated[
        bool,
        typer.Option("--retry-failed", help="Retry previously failed configurations"),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit",
            help="Maximum number of configurations to execute",
            min=1,
        ),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Resume an interrupted matrix run from its checkpoint."""
    if config is None:
        console.print("[red]✗ --config is required to resume a matrix run[/red]")
        raise typer.Exit(1)

    raise typer.Exit(
        _execute_matrix_run(
            config,
            limit,
            json_output,
            resume_run_id=run_id,
            retry_failed=retry_failed,
        )
    )


@matrix_app.command("status")
def matrix_status(
    run_id: Annotated[
        str,
        typer.Option("--run-id", help="Matrix run ID"),
    ],
    results_dir: Annotated[
        Path,
        typer.Option(
            "--results-dir",
            help="Results directory containing the matrix run",
            exists=True,
            readable=True,
        ),
    ] = Path("./results"),
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Display matrix execution status from the persisted checkpoint."""
    checkpoint_file = Path(results_dir) / "matrices" / run_id / "checkpoint.json"

    if not checkpoint_file.exists():
        message = f"No checkpoint found for matrix run '{run_id}'"
        if json_output:
            typer.echo(json.dumps({"valid": False, "error": message}, indent=2))
        else:
            console.print(f"[red]✗ {message}[/red]")
        raise typer.Exit(1)

    try:
        data = json.loads(checkpoint_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        message = f"Checkpoint for matrix run '{run_id}' is corrupted: {exc}"
        if json_output:
            typer.echo(json.dumps({"valid": False, "error": message}, indent=2))
        else:
            console.print(f"[red]✗ {message}[/red]")
        raise typer.Exit(1) from None

    if json_output:
        typer.echo(json.dumps(data, indent=2))
        return

    state = data.get("matrix_state", "UNKNOWN")
    console.rule("[bold]Matrix Status[/bold]")
    console.print(f"Run ID: {data.get('matrix_run_id', run_id)}")
    console.print(f"Matrix: {data.get('matrix_name', 'unknown')}")
    console.print(f"State: {state}")
    console.print(f"Updated: {data.get('updated_at', 'unknown')}")

    states = data.get("configuration_states") or {}
    counts: dict[str, int] = {}
    for value in states.values():
        counts[value] = counts.get(value, 0) + 1
    console.print()
    console.print("[cyan]Configurations[/cyan]")
    for name in sorted(counts):
        console.print(f"  {name}: {counts[name]}")

    attempts = data.get("attempts") or {}
    total_attempts = sum(len(entries) for entries in attempts.values())
    console.print(f"  Recorded attempts: {total_attempts}")

    console.print()
    console.print(f"Checkpoint: {checkpoint_file}")


def _print_matrix_results(plan: MatrixPlan) -> None:
    """Print matrix execution results."""
    console.rule("[bold]Matrix Execution Results[/bold]")
    console.print(f"Run ID: {plan.matrix_run_id}")
    console.print(f"Name: {plan.matrix_name}")
    console.print(f"Strategy: {plan.strategy}")
    console.print()

    counts = {
        "total_generated": plan.total_generated,
        "total": plan.total,
        "excluded": plan.excluded,
        "duplicate": plan.duplicate,
        "invalid": plan.invalid,
        "executable": plan.executable,
    }
    console.print("[cyan]Counts[/cyan]")
    for key, value in counts.items():
        console.print(f"  {key.replace('_', ' ').capitalize()}: {value}")
    console.print()

    table = Table(show_header=True, box=None, padding=(0, 2))
    table.add_column("#", style="cyan")
    table.add_column("Configuration ID", style="dim")
    table.add_column("State")
    table.add_column("Attempts", justify="right")
    table.add_column("Decode t/s", justify="right")
    table.add_column("Prefill t/s", justify="right")
    table.add_column("TTFT ms", justify="right")
    table.add_column("Benchmark Run")

    for configuration in plan.configurations:
        decode = (
            f"{configuration.generation_throughput:.2f}"
            if configuration.generation_throughput is not None
            else "n/a"
        )
        prefill = (
            f"{configuration.prompt_throughput:.2f}"
            if configuration.prompt_throughput is not None
            else "n/a"
        )
        ttft = f"{configuration.ttft_ms:.2f}" if configuration.ttft_ms is not None else "n/a"
        table.add_row(
            str(configuration.index + 1),
            configuration.id.short(),
            configuration.state.value,
            str(configuration.attempt),
            decode,
            prefill,
            ttft,
            configuration.benchmark_run_id or "n/a",
        )
    console.print(table)

    failures = [c for c in plan.configurations if c.state == ExecutionState.FAILED]
    if failures:
        console.print()
        console.print("[red]Failures[/red]")
        for configuration in failures:
            console.print(
                f"  ✗ {configuration.id.short()}: {configuration.error or 'unknown error'}"
            )


if __name__ == "__main__":
    app()
