"""llm-benchkit: Local-first benchmarking toolkit for LLM inference configurations."""

from importlib.metadata import version as _version

try:
    __version__ = _version("llm-benchkit")
except Exception:
    __version__ = "0.1.0"

__all__ = ["__version__"]
