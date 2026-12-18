"""Typer sub-application for the context benchmark commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
import yaml
from rich.console import Console

from llm_benchkit.benchmark.models import (
    BenchmarkConfig,
    BenchmarkMode,
    apply_mode_defaults,
)
from llm_benchkit.config import BenchkitConfig, load_config
from llm_benchkit.context.models import ContextConfig, resolve_context_config
from llm_benchkit.context.planner import ContextPlanner
from llm_benchkit.context.runner import ContextRunner

console = Console(stderr=True)

context_app = typer.Typer(
    name="context",
    help="Deterministic single/multi-needle context retrieval benchmark",
    no_args_is_help=True,
)


def _load_context_inputs(
    config: Path, mode: BenchmarkMode | None = None
) -> tuple[BenchkitConfig, ContextConfig, BenchmarkConfig]:
    """Load and resolve the context configuration from a YAML file."""
    cfg = load_config(config)
    raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    bench_data = raw.get("benchmark") or {}

    context_data = {}
    if isinstance(bench_data, dict):
        context_data = bench_data.get("context") or {}

    bench_data_no_context = {k: v for k, v in bench_data.items() if k != "context"}
    # The context benchmark generates its own prompts; the shared benchmark
    # section still requires a non-empty ``prompt`` field, so inject a
    # placeholder when the YAML omits it.
    if "prompt" not in bench_data_no_context:
        bench_data_no_context["prompt"] = "context"
    bench_config = BenchmarkConfig(**bench_data_no_context)
    overrides = {"mode": mode} if mode is not None else {}
    effective = apply_mode_defaults(bench_config, overrides)
    context_config = resolve_context_config(context_data, effective.mode)
    return cfg, context_config, effective


@context_app.command("validate")
def context_validate(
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
    mode: Annotated[
        BenchmarkMode | None,
        typer.Option("--mode", help="Preset mode (overrides config)"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Validate the context benchmark section without starting a runtime."""
    try:
        _cfg, context_config, effective = _load_context_inputs(config, mode)
        planner = ContextPlanner(context_config, effective.mode)
        plan = planner.plan()
        result = {
            "valid": True,
            "mode": effective.mode.value,
            "total_cases": plan["total_cases"],
            "dataset_fingerprint": plan["dataset_fingerprint"],
            "generator_version": plan["generator_version"],
            "dataset_seed": plan["dataset_seed"],
            "case_breakdown": plan["case_breakdown"],
            "context_config": context_config.model_dump(mode="json"),
        }
    except Exception as exc:
        result = {"valid": False, "error": str(exc), "error_type": type(exc).__name__}

    if json_output:
        typer.echo(json.dumps(result, indent=2))
        if not result.get("valid"):
            raise typer.Exit(1)
        return

    if not result.get("valid"):
        console.print("[red]✗ Context configuration invalid[/red]")
        console.print(f"  Error: {result['error']}")
        raise typer.Exit(1)

    console.print("[green]✓ Context configuration is valid[/green]")
    console.print(f"  Mode: {result['mode']}")
    console.print(f"  Total cases: {result['total_cases']}")
    console.print(f"  Dataset fingerprint: {result['dataset_fingerprint']}")
    console.print(f"  Generator version: {result['generator_version']}")
    console.print(f"  Dataset seed: {result['dataset_seed']}")
    console.print(f"  Case breakdown: {result['case_breakdown']}")


def _print_plan(plan: dict) -> None:
    console.rule("[bold]Context Benchmark Plan[/bold]")
    console.print(f"Suite: {plan['suite']}")
    console.print(f"Mode: {plan['mode']}")
    console.print(f"Dataset fingerprint: {plan['dataset_fingerprint']}")
    console.print(f"Generator version: {plan['generator_version']}")
    console.print(f"Dataset seed: {plan['dataset_seed']}")
    console.print(f"Total cases: {plan['total_cases']}")
    console.print(f"Max cases: {plan['max_cases']}")
    console.print(f"Case breakdown: {plan['case_breakdown']}")


@context_app.command("plan")
def context_plan(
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
    mode: Annotated[
        BenchmarkMode | None,
        typer.Option("--mode", help="Preset mode (overrides config)"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Display the context benchmark plan without starting a runtime."""
    try:
        _cfg, context_config, effective = _load_context_inputs(config, mode)
        planner = ContextPlanner(context_config, effective.mode)
        plan = planner.plan()
    except Exception as exc:
        if json_output:
            typer.echo(
                json.dumps({"valid": False, "error": str(exc), "error_type": type(exc).__name__})
            )
        else:
            console.print("[red]✗ Failed to generate plan[/red]")
            console.print(f"  Error: {exc}")
        raise typer.Exit(1) from None

    if json_output:
        typer.echo(json.dumps(plan, indent=2))
        return
    _print_plan(plan)


def _print_result(result) -> None:
    console.rule("[bold]Context Benchmark Result[/bold]")
    console.print(f"Run ID: {result.run_id}")
    console.print(f"Mode: {result.mode}")
    console.print(f"Model: {result.model}")
    console.print(f"Status: {result.status.value}")
    stats = result.statistics
    if stats is not None:
        d = stats.to_dict()
        console.print(f"Planned cases: {d['planned_cases']}")
        console.print(f"Skipped cases: {d['skipped_cases']}")
        console.print(f"Attempted cases: {d['attempted_cases']}")
        console.print(f"Success cases: {d['success_cases']}")
        console.print(f"Exact-match accuracy: {d['exact_match_accuracy']}")
        console.print(f"Needle-retrieval accuracy: {d['needle_retrieval_accuracy']}")
        console.print(f"Complete-retrieval accuracy: {d['complete_retrieval_accuracy']}")
    if result.error:
        console.print(f"Error: {result.error}")
    if result.evidence_paths:
        console.print(f"Evidence: {result.evidence_paths.get('report', 'N/A')}")


@context_app.command("run")
def context_run(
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
    mode: Annotated[
        BenchmarkMode | None,
        typer.Option("--mode", help="Preset mode (overrides config)"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output machine-readable JSON"),
    ] = False,
) -> None:
    """Execute the context benchmark lifecycle."""
    try:
        cfg, context_config, effective = _load_context_inputs(config, mode)
    except Exception as exc:
        if json_output:
            typer.echo(
                json.dumps({"valid": False, "error": str(exc), "error_type": type(exc).__name__})
            )
        else:
            console.print("[red]✗ Failed to load configuration[/red]")
            console.print(f"  Error: {exc}")
        raise typer.Exit(1) from None

    try:
        runner = ContextRunner(
            config=cfg,
            context_config=context_config,
            benchmark_config=effective,
        )
        result = asyncio.run(runner.run())
    except (asyncio.CancelledError, KeyboardInterrupt):
        if json_output:
            typer.echo(json.dumps({"status": "INTERRUPTED"}))
        else:
            console.print("[yellow]⚠ Context benchmark interrupted[/yellow]")
        raise typer.Exit(130) from None
    except Exception as exc:
        if json_output:
            typer.echo(
                json.dumps({"valid": False, "error": str(exc), "error_type": type(exc).__name__})
            )
        else:
            console.print("[red]✗ Context benchmark failed[/red]")
            console.print(f"  Error: {exc}")
        raise typer.Exit(1) from None

    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        if result.status.value != "SUCCESS":
            raise typer.Exit(1)
        return

    _print_result(result)
    if result.status.value != "SUCCESS":
        raise typer.Exit(1)


__all__ = [
    "_load_context_inputs",
    "context_app",
    "context_plan",
    "context_run",
    "context_validate",
]
