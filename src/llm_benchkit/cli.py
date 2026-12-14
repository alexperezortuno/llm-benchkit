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
from rich.console import Console
from rich.table import Table

from llm_benchkit import __version__
from llm_benchkit.config import load_config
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


if __name__ == "__main__":
    app()
