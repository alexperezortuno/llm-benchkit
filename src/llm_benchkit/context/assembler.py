"""Prompt assembly, token-budget fitting and needle placement.

The assembler builds the serialized retrieval prompt for a case, fits its token
count to the requested target with a bounded, deterministic loop, and records
the actual needle token offsets. Token counts always come from a tokenizer;
character/word heuristics are used only for provisional planning estimates and
are never reported as exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Awaitable, Callable

from llm_benchkit.context.dataset import DatasetGenerator
from llm_benchkit.context.models import (
    ContextCase,
    PositionVerification,
    RetrievalMode,
)

Tokenizer = Callable[[str], Awaitable[list[int] | None]]

_INSTRUCTIONS = (
    "You are an assistant that retrieves facts from a provided context. "
    "Answer the following question using only the provided context."
)

# Separators between prompt sections. Kept explicit so the token overhead is
# accounted for when the tokenizer is available.
_SECTION_SEPARATOR = "\n\n"

MAX_FITTING_ITERATIONS = 8

ESTIMATE_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Return a provisional token estimate for planning only.

    This is a documented character-based heuristic, never an exact count.
    """
    if not text:
        return 0
    return max(1, len(text) // ESTIMATE_CHARS_PER_TOKEN)


def target_record_text(needle_texts: list[str]) -> str:
    """Render the target record block inserted into the context."""
    return "\n".join(needle_texts)


def needle_record_text(project: str, identifier: str) -> str:
    """Render a single target record sentence."""
    return f"The verification identifier for project {project} is {identifier}."


@dataclass
class AssembledPrompt:
    """A fully assembled prompt with token-budget and placement metadata."""

    prompt: str
    needle_start_token: int | None
    needle_end_token: int | None
    actual_prompt_tokens: int | None
    estimated_prompt_tokens: int
    tokenizer_available: bool
    exact_tokenization: bool
    fitting_iterations: int
    fitting_success: bool
    actual_normalized_position: float | None
    placement_deviation: float | None
    position_verification: PositionVerification
    fitting_error: str | None = None


class PromptAssembler:
    """Assemble and fit prompts for a deterministic dataset generator."""

    def __init__(
        self,
        generator: DatasetGenerator,
        token_tolerance: int,
        tokenizer: Tokenizer | None = None,
    ):
        self.generator = generator
        self.token_tolerance = token_tolerance
        self.tokenizer = tokenizer

    async def _tokenize(self, text: str) -> list[int] | None:
        if self.tokenizer is None:
            return None
        return await self.tokenizer(text)

    def _needle_texts(self, case: ContextCase) -> list[str]:
        return [needle_record_text(n.project, n.identifier) for n in case.needles]

    async def assemble(self, case: ContextCase) -> AssembledPrompt:
        needle_texts = self._needle_texts(case)
        needles_block = target_record_text(needle_texts)
        question = case.question

        fixed_prefix = _INSTRUCTIONS
        fixed_text = (
            _INSTRUCTIONS + _SECTION_SEPARATOR + _SECTION_SEPARATOR + question
        )

        prefix_tokens = await self._tokenize(fixed_prefix)
        question_tokens = await self._tokenize(question)
        needles_tokens = await self._tokenize(needles_block)

        if prefix_tokens is None or question_tokens is None or needles_tokens is None:
            return self._assemble_estimated(case, needle_texts, needles_block, question)

        return await self._assemble_exact(
            case, needle_texts, needles_block, question, fixed_text,
            len(prefix_tokens), len(question_tokens), len(needles_tokens),
        )

    # ------------------------------------------------------------------
    # Tokenizer-unavailable path: provisional assembly, never exact.
    # ------------------------------------------------------------------
    def _assemble_estimated(
        self,
        case: ContextCase,
        needle_texts: list[str],
        needles_block: str,
        question: str,
    ) -> AssembledPrompt:
        target = case.target_prompt_tokens
        prompt = self._render_prompt(case, needle_texts, needles_block, question, [], [])
        return AssembledPrompt(
            prompt=prompt,
            needle_start_token=None,
            needle_end_token=None,
            actual_prompt_tokens=None,
            estimated_prompt_tokens=estimate_tokens(prompt),
            tokenizer_available=False,
            exact_tokenization=False,
            fitting_iterations=0,
            fitting_success=False,
            actual_normalized_position=None,
            placement_deviation=None,
            position_verification=PositionVerification.UNAVAILABLE,
            fitting_error="tokenizer unavailable; token budget not verified",
        )

    # ------------------------------------------------------------------
    # Tokenizer-available path: bounded fitting and placement.
    # ------------------------------------------------------------------
    async def _assemble_exact(
        self,
        case: ContextCase,
        needle_texts: list[str],
        needles_block: str,
        question: str,
        fixed_text: str,
        instructions_tokens: int,
        question_tokens: int,
        needles_tokens: int,
    ) -> AssembledPrompt:
        target = case.target_prompt_tokens
        stream = self.generator.filler_words(case.case_id)

        # Fixed token budget excluding filler.
        fixed_tokens = instructions_tokens + question_tokens + needles_tokens
        filler_budget = target - fixed_tokens - 2  # two section separators
        if filler_budget <= 0:
            return AssembledPrompt(
                prompt=self._render_prompt(
                    case, needle_texts, needles_block, question, [], []
                ),
                needle_start_token=None,
                needle_end_token=None,
                actual_prompt_tokens=None,
                estimated_prompt_tokens=estimate_tokens(
                    self._render_prompt(case, needle_texts, needles_block, question, [], [])
                ),
                tokenizer_available=True,
                exact_tokenization=True,
                fitting_iterations=0,
                fitting_success=False,
                actual_normalized_position=None,
                placement_deviation=None,
                position_verification=PositionVerification.UNAVAILABLE,
                fitting_error="fixed prompt sections exceed the token target",
            )

        # Requested needle start token within the full prompt.
        requested_start = round(case.needle_position * target)
        before_budget = max(0, requested_start - instructions_tokens - 1)
        after_budget = max(0, filler_budget - before_budget)

        per_sentence = stream.approximate_sentence_tokens()
        n_before = max(0, before_budget // per_sentence)
        n_after = max(0, after_budget // per_sentence)

        before = stream.sentences(n_before)
        after = stream.sentences(n_after)

        prompt = self._render_prompt(case, needle_texts, needles_block, question, before, after)
        actual_tokens = await self._tokenize(prompt)
        actual_count = len(actual_tokens) if actual_tokens is not None else None

        # Bounded deterministic fitting loop.
        iterations = 0
        while (
            actual_count is not None
            and iterations < MAX_FITTING_ITERATIONS
            and abs(actual_count - target) > self.token_tolerance
        ):
            delta = target - actual_count
            adjust = max(1, abs(delta) // per_sentence)
            if delta > 0:
                before = before + stream.sentences(adjust)
            else:
                remove = min(adjust, len(before) + len(after))
                after = after[:-max(0, remove - len(before))] if remove > len(before) else after
                before = before[: max(0, len(before) - remove)]
            prompt = self._render_prompt(
                case, needle_texts, needles_block, question, before, after
            )
            actual_tokens = await self._tokenize(prompt)
            actual_count = len(actual_tokens) if actual_tokens is not None else None
            iterations += 1

        fitting_success = actual_count is not None and abs(actual_count - target) <= self.token_tolerance

        start_token, end_token = await self._needle_offsets(
            _INSTRUCTIONS, before, needles_block
        )
        actual_normalized = None
        deviation = None
        if actual_count and start_token is not None:
            actual_normalized = start_token / actual_count
            deviation = abs(actual_normalized - case.needle_position)

        return AssembledPrompt(
            prompt=prompt,
            needle_start_token=start_token,
            needle_end_token=end_token,
            actual_prompt_tokens=actual_count,
            estimated_prompt_tokens=estimate_tokens(prompt),
            tokenizer_available=True,
            exact_tokenization=True,
            fitting_iterations=iterations,
            fitting_success=fitting_success,
            actual_normalized_position=actual_normalized,
            placement_deviation=deviation,
            position_verification=(
                PositionVerification.DERIVED if start_token is not None
                else PositionVerification.UNAVAILABLE
            ),
            fitting_error=None,
        )

    async def _needle_offsets(
        self, instructions: str, before: list[str], needles_block: str
    ) -> tuple[int | None, int | None]:
        """Compute needle token offsets from the separately tokenized prefix.

        Boundary uncertainty: the prefix is tokenized as a whole and the needle
        block is tokenized separately, so a token that spans the boundary is
        attributed to the prefix. This is recorded as DERIVED verification.
        """
        prefix_text = _INSTRUCTIONS + _SECTION_SEPARATOR + _SECTION_SEPARATOR
        if before:
            prefix_text = prefix_text + " ".join(before) + " "
        prefix_tokens = await self._tokenize(prefix_text)
        needle_tokens = await self._tokenize(needles_block)
        if prefix_tokens is None or needle_tokens is None:
            return None, None
        start = len(prefix_tokens)
        return start, start + len(needle_tokens)

    def _render_prompt(
        self,
        case: ContextCase,
        needle_texts: list[str],
        needles_block: str,
        question: str,
        before: list[str],
        after: list[str],
    ) -> str:
        filler_before = " ".join(before)
        filler_after = " ".join(after)
        parts = [_INSTRUCTIONS, _SECTION_SEPARATOR]
        if filler_before:
            parts.append(filler_before + " ")
        parts.append(needles_block)
        if filler_after:
            parts.append(" " + filler_after)
        parts.append(_SECTION_SEPARATOR)
        parts.append(question)
        return "".join(parts)


__all__ = [
    "MAX_FITTING_ITERATIONS",
    "AssembledPrompt",
    "PromptAssembler",
    "Tokenizer",
    "estimate_tokens",
    "needle_record_text",
    "target_record_text",
]
