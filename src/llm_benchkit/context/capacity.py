"""Context-capacity validation and truncation classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm_benchkit.context.models import TruncationResult, TruncationStatus


@dataclass
class CapacityCheck:
    """Result of validating that a prompt fits the configured context."""

    configured_context: int | None = None
    effective_capacity: int | None = None
    prompt_tokens: int | None = None
    reserved_response_tokens: int = 0
    safety_margin: int = 0
    required_tokens: int | None = None
    fits: bool | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_context": self.configured_context,
            "effective_capacity": self.effective_capacity,
            "prompt_tokens": self.prompt_tokens,
            "reserved_response_tokens": self.reserved_response_tokens,
            "safety_margin": self.safety_margin,
            "required_tokens": self.required_tokens,
            "fits": self.fits,
            "reason": self.reason,
        }


def validate_context_capacity(
    configured_context: int | None,
    prompt_tokens: int | None,
    reserved_response_tokens: int,
    safety_margin: int,
    parallel: int = 1,
) -> CapacityCheck:
    """Validate that a prompt plus response budget fits the context.

    ``configured_context`` and ``prompt_tokens`` may be ``None`` when the
    runtime or tokenizer cannot supply them; in that case the check reports
    ``fits=None`` with a reason instead of fabricating a decision.
    """
    check = CapacityCheck(
        configured_context=configured_context,
        prompt_tokens=prompt_tokens,
        reserved_response_tokens=reserved_response_tokens,
        safety_margin=safety_margin,
    )

    if configured_context is None:
        check.reason = "context size unavailable"
        return check

    effective = max(1, configured_context // max(1, parallel))
    check.effective_capacity = effective

    if prompt_tokens is None:
        check.reason = "prompt token count unavailable"
        return check

    required = prompt_tokens + reserved_response_tokens + safety_margin
    check.required_tokens = required
    check.fits = required <= effective
    if not check.fits:
        check.reason = (
            f"required {required} tokens exceeds effective capacity {effective}"
        )
    return check


def _is_natural_stop(stop_reason: str | None) -> bool:
    if stop_reason is None:
        return False
    normalized = stop_reason.strip().lower()
    return normalized in {
        "eos",
        "end",
        "eosfound",
        "eos_token",
        "stop",
        "length_reached",
        "end_of_generation",
    }


def detect_truncation(
    generated_tokens: int | None,
    max_tokens: int,
    stop_reason: str | None,
    native_truncated: bool | None,
    *,
    prompt_exceeds_context: bool = False,
) -> TruncationResult:
    """Classify truncation for a single inference.

    Precedence (first match wins):

    1. ``native_truncated`` True: the runtime reported context shift or prompt
       truncation.
    2. ``prompt_exceeds_context`` True: our capacity check found the prompt plus
       budget exceeds the effective context.
    3. ``generated_tokens >= max_tokens``: generation hit the ``n_predict`` cap,
       so the response may be incomplete.
    4. A natural stop reason: no truncation.
    5. Otherwise: unknown (insufficient evidence).
    """
    evidence = {
        "generated_tokens": generated_tokens,
        "max_tokens": max_tokens,
        "stop_reason": stop_reason,
        "native_truncated": native_truncated,
        "prompt_exceeds_context": prompt_exceeds_context,
    }

    if native_truncated is True:
        return TruncationResult(TruncationStatus.CONTEXT_SHIFT, evidence)
    if prompt_exceeds_context:
        return TruncationResult(TruncationStatus.PROMPT_EXCEEDS_CONTEXT, evidence)
    if generated_tokens is not None and max_tokens > 0 and generated_tokens >= max_tokens:
        return TruncationResult(TruncationStatus.GENERATION_LIMIT, evidence)
    if _is_natural_stop(stop_reason):
        return TruncationResult(TruncationStatus.NONE, evidence)
    return TruncationResult(TruncationStatus.UNKNOWN, evidence)


__all__ = [
    "CapacityCheck",
    "detect_truncation",
    "validate_context_capacity",
]
