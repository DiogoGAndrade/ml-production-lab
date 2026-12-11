"""SQLite access shared by tracking, registry, retraining and the prediction log."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def connect(path: Path, schema_sql: str = "") -> Iterator[sqlite3.Connection]:
    """One transaction per block: committed on success, rolled back on error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        if schema_sql:
            connection.executescript(schema_sql)
        with connection:
            yield connection
    finally:
        connection.close()
