"""Shared output destination safety for generated results artifacts.

The ``export``, ``report`` and ``chart`` commands all write generated files.
This module centralizes destination validation so that none of them can
overwrite the active SQLite database, its sidecar files, or original evidence
files. The three commands share this single implementation; they do not each
carry their own copy of the protection rules.

Protection covers:

- the active database file and its ``-wal``/``-shm``/``-journal`` sidecars,
- original evidence files and the evidence directories they live in,
- destinations that resolve to a protected file through a symlink,
- hard links to protected files where the platform supports detection,
- existing ordinary output files (rejected unless ``--overwrite`` is given),
- directory destinations.

``--overwrite`` authorizes replacing an ordinary existing output file only; it
never authorizes overwriting a database, sidecar or source evidence file.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path


class OutputProtectionError(ValueError):
    """Raised when a generated output destination is not safe to write."""


def _sqlite_sidecars(db_path: Path) -> tuple[Path, ...]:
    """Return the WAL, SHM and journal sidecar paths for a database path."""
    name = str(db_path)
    return (
        Path(name + "-wal"),
        Path(name + "-shm"),
        Path(name + "-journal"),
    )


def protected_database_paths(db_path: str | Path) -> frozenset[Path]:
    """Return the resolved database path plus its sidecar paths."""
    resolved = Path(db_path).expanduser().resolve()
    return frozenset((resolved, *_sqlite_sidecars(resolved)))


def _is_within(path: Path, directory: Path) -> bool:
    """Return True when ``path`` is ``directory`` or a descendant of it."""
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def _same_existing_file(left: Path, right: Path) -> bool:
    """Return True when two existing paths refer to the same file.

    ``Path.samefile`` follows symlinks and compares device/inode, so it
    detects both symlink aliases and hard links.
    """
    try:
        if left.exists() and right.exists():
            return left.samefile(right)
    except OSError:
        return False
    return False


def _is_hard_link_within(path: Path, directory: Path) -> bool:
    """Return True when ``path`` is a hard link to a regular file under ``directory``.

    Hard-link detection walks the source root. It is skipped (returning False)
    when the directory is not walkable; this is a documented best-effort check.
    """
    if not path.exists() or not directory.is_dir():
        return False
    try:
        for root, _dirs, files in os.walk(directory):
            for name in files:
                candidate = Path(root) / name
                try:
                    if path.samefile(candidate):
                        return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def resolve_output_target(
    output: str | Path,
    *,
    db_path: str | Path | None = None,
    source_roots: Iterable[str | Path] = (),
    overwrite: bool = False,
) -> Path:
    """Validate a generated output destination and return its resolved path.

    Raises:
        OutputProtectionError: When the destination is a directory, resolves
            to a protected database/sidecar/evidence file, or is an existing
            ordinary file without overwrite authorization.
    """
    resolved = Path(output).expanduser().resolve()

    if resolved.exists() and resolved.is_dir():
        raise OutputProtectionError(f"Refusing to write to a directory: {output}")

    # The active database and its sidecars are always protected. This applies
    # even when --overwrite is given.
    if db_path is not None:
        for protected in protected_database_paths(db_path):
            if resolved == protected or _same_existing_file(resolved, protected):
                raise OutputProtectionError(
                    f"Refusing to overwrite results database or sidecar file: {output}"
                )

    # Known evidence directories are protected. No generated output may be
    # written inside a source root, and an existing evidence file must not be
    # replaced (including through a symlink or hard link).
    for root in source_roots:
        root_resolved = Path(root).expanduser().resolve()
        if _is_within(resolved, root_resolved):
            raise OutputProtectionError(
                f"Refusing to write generated output into evidence directory: {root}"
            )
        if _is_hard_link_within(resolved, root_resolved):
            raise OutputProtectionError(f"Refusing to overwrite original evidence file: {output}")

    # Ordinary existing output files require explicit overwrite authorization.
    if resolved.exists() and not overwrite:
        raise OutputProtectionError(
            f"Output file already exists (pass --overwrite to replace): {output}"
        )

    return resolved


__all__ = [
    "OutputProtectionError",
    "protected_database_paths",
    "resolve_output_target",
]
