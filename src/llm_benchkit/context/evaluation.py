"""Deterministic needle-retrieval evaluation.

Evaluation is a local, deterministic string-matching procedure. It never calls
an external model, service or LLM as a judge, and it never introduces
randomness. Missing or malformed responses are recorded as unevaluated rather
than silently scored.
"""

from __future__ import annotations

import json
from typing import Any

from llm_benchkit.context.models import ContextCase, RetrievalMode


def normalize_response(text: str | None) -> str:
    """Normalize a response by stripping surrounding whitespace.

    This is the single documented normalization policy
    (``NORMALIZATION_POLICY``). It never rewrites inner whitespace, casing or
    punctuation, so scoring stays transparent and reproducible.
    """
    if text is None:
        return ""
    return text.strip()


def _parse_multi_answer(normalized: str) -> dict[str, str] | None:
    """Parse a multi-needle answer as a JSON object mapping project to id."""
    if not normalized:
        return None
    try:
        data = json.loads(normalized)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return {str(key): str(value) for key, value in data.items()}


def evaluate_retrieval(case: ContextCase, raw_response: str | None) -> dict[str, Any]:
    """Score a single case deterministically against its expected answers.

    Returns a dictionary with:
    - ``retrieved``: per-project boolean, True when the expected identifier
      occurs verbatim in the normalized response.
    - ``needle_correct`` / ``needle_expected``: counts for accuracy.
    - ``complete``: True when every needle was retrieved.
    - ``exact_match``: True when the whole answer matches exactly (single
      identifier, or an exact JSON mapping for multi-needle cases).
    - ``normalized_response``: the normalized text used for scoring.
    """
    normalized = normalize_response(raw_response)
    expected = case.expected

    retrieved: dict[str, bool] = {}
    for project, identifier in expected.items():
        retrieved[project] = identifier in normalized

    needle_correct = sum(1 for found in retrieved.values() if found)
    needle_expected = len(expected)
    complete = needle_expected > 0 and needle_correct == needle_expected

    exact_match = False
    if case.retrieval_mode == RetrievalMode.SINGLE:
        only_identifier = next(iter(expected.values()), "")
        exact_match = bool(normalized) and normalized == only_identifier
    else:
        parsed = _parse_multi_answer(normalized)
        if parsed is not None:
            exact_match = parsed == expected

    return {
        "retrieved": retrieved,
        "needle_correct": needle_correct,
        "needle_expected": needle_expected,
        "complete": complete,
        "exact_match": exact_match,
        "normalized_response": normalized,
    }


__all__ = ["evaluate_retrieval", "normalize_response"]
