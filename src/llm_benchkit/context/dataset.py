"""Deterministic synthetic context dataset generation.

The generator produces filler prose and target records locally from an explicit
seed. It never downloads data, calls an external API or uses an LLM. It uses a
dedicated :class:`random.Random` instance instead of mutating global random
state, and it never relies on Python's process-randomized hash function.

Uniqueness guarantee: filler prose is built from lowercase alphabetic words
only, so uppercase project names and ``XXXX-XXXX`` identifiers can never
accidentally occur in the filler content.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from llm_benchkit.context.models import (
    DATASET_GENERATOR_VERSION,
    ContextCase,
    Needle,
    RetrievalMode,
    stable_fingerprint,
)

# Curated uppercase project codenames used as unambiguous target labels. The
# list is long enough to serve multi-needle cases without reuse.
PROJECT_NAMES: tuple[str, ...] = (
    "ORION",
    "ATLAS",
    "NOVA",
    "VEGA",
    "LYRA",
    "TITAN",
    "AURORA",
    "PHOENIX",
    "COMET",
    "DRACO",
    "HELIOS",
    "KRAKEN",
    "MERIDIAN",
    "OBSIDIAN",
    "PULSAR",
    "QUASAR",
    "RIGEL",
    "SIRIUS",
    "TALON",
    "UMBRA",
    "VORTEX",
    "WYVERN",
    "ZEPHYR",
    "CYGNUS",
    "DENEB",
    "ERIDANUS",
    "FUJIN",
    "GARUDA",
    "HYDRA",
    "INDIGO",
    "JANUS",
    "KESTREL",
)

# Identifier alphabet excludes visually ambiguous characters (0, O, 1, I, l).
_IDENTIFIER_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"

# Filler vocabulary: lowercase alphabetic words only, so it cannot contain
# uppercase project names or dashed identifiers.
_FILLER_WORDS: tuple[str, ...] = (
    "the",
    "a",
    "an",
    "system",
    "process",
    "record",
    "data",
    "local",
    "benchmark",
    "evaluation",
    "pipeline",
    "module",
    "service",
    "index",
    "cache",
    "stream",
    "buffer",
    "segment",
    "metric",
    "sample",
    "window",
    "cycle",
    "queue",
    "store",
    "layer",
    "node",
    "worker",
    "task",
    "batch",
    "frame",
    "field",
    "value",
    "entry",
    "source",
    "target",
    "region",
    "state",
    "model",
    "token",
    "context",
    "memory",
    "thread",
    "signal",
    "event",
    "trace",
    "check",
    "verify",
    "report",
    "output",
    "input",
    "logic",
    "routine",
    "schedule",
    "threshold",
    "offset",
    "length",
    "weight",
    "score",
    "level",
    "range",
    "group",
    "order",
    "step",
    "phase",
    "unit",
    "section",
    "block",
    "path",
    "line",
    "point",
    "mark",
)

_FILLER_STARTERS: tuple[str, ...] = (
    "The",
    "A",
    "Each",
    "This",
    "An",
    "Every",
    "One",
    "No",
    "Several",
    "Many",
)


@dataclass
class DatasetManifest:
    """Deterministic dataset identity and generator metadata."""

    generator_version: str
    dataset_seed: int
    dataset_fingerprint: str
    project_names: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "generator_version": self.generator_version,
            "dataset_seed": self.dataset_seed,
            "dataset_fingerprint": self.dataset_fingerprint,
            "project_names": list(self.project_names),
        }


class DatasetGenerator:
    """Deterministic synthetic context dataset generator."""

    def __init__(self, seed: int, generator_version: str = DATASET_GENERATOR_VERSION):
        self.seed = seed
        self.generator_version = generator_version
        self._manifest = DatasetManifest(
            generator_version=generator_version,
            dataset_seed=seed,
            dataset_fingerprint=stable_fingerprint(
                {"generator_version": generator_version, "dataset_seed": seed}
            ),
            project_names=PROJECT_NAMES,
        )

    @property
    def dataset_fingerprint(self) -> str:
        return self._manifest.dataset_fingerprint

    def manifest(self) -> DatasetManifest:
        return self._manifest

    # ------------------------------------------------------------------
    # Logical case identity
    # ------------------------------------------------------------------
    def case_id(
        self,
        target_prompt_tokens: int,
        needle_position: float,
        retrieval_mode: RetrievalMode,
        repetition: int,
        multi_needle_count: int,
    ) -> str:
        """Return a stable logical case identity, independent of execution."""
        return stable_fingerprint(
            {
                "dataset_fingerprint": self.dataset_fingerprint,
                "target_prompt_tokens": target_prompt_tokens,
                "needle_position": needle_position,
                "retrieval_mode": retrieval_mode.value,
                "repetition": repetition,
                "multi_needle_count": multi_needle_count,
            }
        )

    # ------------------------------------------------------------------
    # Target records
    # ------------------------------------------------------------------
    def generate_targets(self, case_id: str, count: int) -> list[Needle]:
        """Generate ``count`` unique target records deterministically."""
        if count > len(PROJECT_NAMES):
            raise ValueError(
                f"requested {count} targets but only {len(PROJECT_NAMES)} project names available"
            )
        rng = random.Random(self._derive_seed(case_id))
        projects = rng.sample(PROJECT_NAMES, count)
        used_identifiers: set[str] = set()
        needles: list[Needle] = []
        for project in projects:
            identifier = self._unique_identifier(rng, used_identifiers)
            used_identifiers.add(identifier)
            needles.append(Needle(project=project, identifier=identifier))
        return needles

    @staticmethod
    def _unique_identifier(rng: random.Random, used: set[str]) -> str:
        while True:
            part1 = "".join(rng.choice(_IDENTIFIER_ALPHABET) for _ in range(4))
            part2 = "".join(rng.choice(_IDENTIFIER_ALPHABET) for _ in range(4))
            identifier = f"{part1}-{part2}"
            if identifier not in used:
                return identifier

    @staticmethod
    def _derive_seed(case_id: str) -> int:
        return int(stable_fingerprint({"case_id": case_id})[:16], 16)

    # ------------------------------------------------------------------
    # Questions and expected answers
    # ------------------------------------------------------------------
    @staticmethod
    def build_question(mode: RetrievalMode, needles: list[Needle]) -> str:
        if mode == RetrievalMode.SINGLE:
            project = needles[0].project
            return (
                f"What is the verification identifier for project {project}?\n"
                "Return only the identifier."
            )
        projects = ", ".join(n.project for n in needles)
        return (
            f"What are the verification identifiers for the following projects: {projects}?\n"
            "Return a JSON object mapping each project name to its identifier."
        )

    @staticmethod
    def expected_answers(needles: list[Needle]) -> dict[str, str]:
        return {n.project: n.identifier for n in needles}

    # ------------------------------------------------------------------
    # Filler prose
    # ------------------------------------------------------------------
    def filler_words(self, case_id: str) -> FillerStream:
        """Return a deterministic filler word stream for a case."""
        rng = random.Random(self._derive_seed(case_id) ^ 0x5DEECE66D)
        return FillerStream(rng)

    def make_case(
        self,
        target_prompt_tokens: int,
        needle_position: float,
        retrieval_mode: RetrievalMode,
        repetition: int,
        multi_needle_count: int,
    ) -> ContextCase:
        """Build a fully-specified logical case."""
        case_id = self.case_id(
            target_prompt_tokens,
            needle_position,
            retrieval_mode,
            repetition,
            multi_needle_count,
        )
        count = 1 if retrieval_mode == RetrievalMode.SINGLE else multi_needle_count
        needles = self.generate_targets(case_id, count)
        question = self.build_question(retrieval_mode, needles)
        expected = self.expected_answers(needles)
        return ContextCase(
            case_id=case_id,
            target_prompt_tokens=target_prompt_tokens,
            needle_position=needle_position,
            retrieval_mode=retrieval_mode,
            repetition=repetition,
            needles=needles,
            question=question,
            expected=expected,
        )


class FillerStream:
    """Deterministic filler word stream.

    Yields words indefinitely; the caller consumes as many as the token budget
    requires. Sentence boundaries are derived from the word sequence so the
    assembled prompt is reproducible from the same case id.
    """

    def __init__(self, rng: random.Random):
        self._rng = rng

    def sentences(self, count: int) -> list[str]:
        """Return ``count`` filler sentences."""
        sentences: list[str] = []
        for _ in range(count):
            length = self._rng.randint(6, 14)
            starter = self._rng.choice(_FILLER_STARTERS)
            words = [starter] + [self._rng.choice(_FILLER_WORDS) for _ in range(length - 1)]
            # Reject instruction-like filler by construction: filler is prose
            # with no imperative framing of the retrieval task.
            sentences.append(" ".join(words).lower() + ".")
        return sentences

    def approximate_sentence_tokens(self) -> int:
        """Return a rough tokens-per-sentence estimate for planning."""
        return 12


__all__ = [
    "PROJECT_NAMES",
    "DatasetGenerator",
    "DatasetManifest",
    "FillerStream",
]
