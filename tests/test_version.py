"""Tests for version consistency."""

import subprocess
import sys
from importlib.metadata import version as pkg_version

from llm_benchkit import __version__

SEMVER_PARTS = 3


def test_version_format() -> None:
    """Version follows semantic versioning."""
    parts = __version__.split(".")
    assert len(parts) == SEMVER_PARTS
    for part in parts:
        assert part.isdigit()


def test_version_matches_package_metadata() -> None:
    """Package version matches __version__."""
    pkg_ver = pkg_version("llm-benchkit")
    assert __version__ == pkg_ver


def test_cli_version_output() -> None:
    """CLI --version outputs correct version."""
    result = subprocess.run(
        [sys.executable, "-m", "llm_benchkit", "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == f"llm-benchkit {__version__}"


def test_cli_short_version_output() -> None:
    """CLI -v outputs correct version."""
    result = subprocess.run(
        [sys.executable, "-m", "llm_benchkit", "-v"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == f"llm-benchkit {__version__}"
