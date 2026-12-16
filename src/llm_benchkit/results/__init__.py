"""Results storage, import, query, comparison, export and reporting."""

from llm_benchkit.results.comparison import (
    ComparisonError,
    ComparisonResult,
    MetricComparison,
    compare_records,
)
from llm_benchkit.results.database import (
    Database,
    DatabaseError,
    DatabaseNotFoundError,
    UnsupportedSchemaVersionError,
)
from llm_benchkit.results.importer import Importer, ImportError, ImportReport
from llm_benchkit.results.models import (
    SCHEMA_VERSION,
    ComparisonStatus,
    EntityStatus,
    ImportStatus,
)
from llm_benchkit.results.repository import (
    AmbiguousRunError,
    Repository,
    RunNotFoundError,
)

__all__ = [
    "SCHEMA_VERSION",
    "AmbiguousRunError",
    "ComparisonError",
    "ComparisonResult",
    "ComparisonStatus",
    "Database",
    "DatabaseError",
    "DatabaseNotFoundError",
    "EntityStatus",
    "ImportError",
    "ImportReport",
    "ImportStatus",
    "Importer",
    "MetricComparison",
    "Repository",
    "RunNotFoundError",
    "UnsupportedSchemaVersionError",
    "compare_records",
]
