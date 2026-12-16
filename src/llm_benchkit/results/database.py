"""SQLite database access, migration and transaction management."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from llm_benchkit.results.migrations import MIGRATIONS, SCHEMA_VERSION
from llm_benchkit.results.models import DEFAULT_DB_PATH

BUSY_TIMEOUT_MS = 5000


class DatabaseError(Exception):
    """Base exception for results database errors."""


class DatabaseNotFoundError(DatabaseError):
    """Raised when a query command targets a database that does not exist."""


class UnsupportedSchemaVersionError(DatabaseError):
    """Raised when the database schema is newer than this build supports."""


class Database:
    """A versioned SQLite results database."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._connection: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    def exists(self) -> bool:
        """Return True when the database file already exists."""
        return self.path.exists()

    @property
    def connection(self) -> sqlite3.Connection:
        """Return the open connection, connecting and migrating if needed."""
        if self._connection is None:
            self.connect()
        return self._connection

    def connect(self, *, create: bool = True) -> sqlite3.Connection:
        """Open a connection and apply the configured pragmas.

        When ``create`` is False the database file must already exist.
        """
        if not create and not self.path.exists():
            raise DatabaseNotFoundError(f"Results database not found: {self.path}")
        if create and not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)

        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        # Autocommit mode: each statement commits immediately, so individual
        # repository upserts persist without an explicit commit. Explicit
        # transactions (migrations) are managed manually via BEGIN/COMMIT.
        connection.isolation_level = None
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        self._connection = connection
        return connection

    def close(self) -> None:
        """Close the connection if open."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema management
    # ------------------------------------------------------------------
    def initialize(self) -> None:
        """Create and migrate the schema. Idempotent."""
        self.connect(create=True)
        self.migrate()

    def schema_version(self) -> int:
        """Return the recorded schema version (0 for an empty database)."""
        return self.connection.execute("PRAGMA user_version").fetchone()[0]

    def migrate(self) -> None:
        """Apply pending migrations transactionally."""
        current = self.schema_version()
        if current > SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(
                f"Database schema version {current} is newer than the supported "
                f"version {SCHEMA_VERSION}; refusing to modify the database."
            )
        now = datetime.now(UTC).isoformat()
        for migration in MIGRATIONS:
            if migration.version <= current:
                continue
            with self.transaction() as connection:
                for statement in _split_statements(migration.sql):
                    connection.execute(statement)
                connection.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (migration.version, now),
                )
            self.connection.execute(f"PRAGMA user_version = {int(migration.version)}")

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a connection inside an explicit transaction.

        The transaction commits on a clean exit and rolls back on any
        exception.
        """
        connection = self.connection
        connection.execute("BEGIN")
        try:
            yield connection
        except Exception:
            connection.execute("ROLLBACK")
            raise
        else:
            connection.execute("COMMIT")


def _split_statements(sql: str) -> list[str]:
    """Split a migration script into individual SQL statements.

    The migration SQL is plain DDL with no semicolons inside string literals,
    so a simple semicolon split is safe and keeps migrations transactional.
    """
    return [statement.strip() for statement in sql.split(";") if statement.strip()]


def is_database_file(path: str | Path) -> bool:
    """Best-effort check that a path is a SQLite database file.

    Used to prevent exporters from overwriting the results database.
    """
    try:
        with Path(path).open("rb") as handle:
            return handle.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


__all__ = [
    "BUSY_TIMEOUT_MS",
    "DEFAULT_DB_PATH",
    "Database",
    "DatabaseError",
    "DatabaseNotFoundError",
    "UnsupportedSchemaVersionError",
    "is_database_file",
]
