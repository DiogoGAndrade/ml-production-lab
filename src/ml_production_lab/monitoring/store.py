"""SQLite log of predictions, later labels and rejected requests.

Only machine readings, scores and outcomes are stored: no client address,
headers or free text.
"""

import json
import logging
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ml_production_lab import schema
from ml_production_lab.db import connect, now

SLOW_WRITE_SECONDS = 1.0
logger = logging.getLogger("mlpl.api")

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    model_id TEXT NOT NULL,
    type TEXT NOT NULL,
    air_temperature_k REAL NOT NULL,
    process_temperature_k REAL NOT NULL,
    rotational_speed_rpm REAL NOT NULL,
    torque_nm REAL NOT NULL,
    tool_wear_min REAL NOT NULL,
    probability REAL NOT NULL,
    threshold REAL NOT NULL,
    label INTEGER CHECK (label IN (0, 1)),
    labelled_at TEXT
);
CREATE TABLE IF NOT EXISTS rejections (
    created_at TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    kinds TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Window:
    ids: list[str]
    features: pd.DataFrame
    probabilities: np.ndarray
    labels: np.ndarray  # NaN where the outcome is not yet known


class PredictionLog:
    """Writes go through one long-lived connection.

    Opening and closing a connection per prediction forced a WAL checkpoint each
    time and dominated request latency.
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        with connect(self.db_path, SCHEMA):
            pass
        self._lock = threading.Lock()
        self._writer: sqlite3.Connection | None = None

    def _write(self, statement: str, values: list[tuple]) -> None:
        started = time.perf_counter()
        with self._lock:
            if self._writer is None:
                self._writer = sqlite3.connect(self.db_path, timeout=10, check_same_thread=False)
                self._writer.execute("PRAGMA synchronous=NORMAL")
            acquired = time.perf_counter()
            with self._writer:
                self._writer.executemany(statement, values)
        finished = time.perf_counter()
        if finished - started >= SLOW_WRITE_SECONDS:
            logger.warning(
                json.dumps(
                    {
                        "event": "slow_log_write",
                        "waited_for_lock_ms": round(1000 * (acquired - started)),
                        "write_ms": round(1000 * (finished - acquired)),
                    }
                )
            )

    def close(self) -> None:
        with self._lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None

    def record(
        self, request_id: str, model_id: str, rows: pd.DataFrame, probabilities, threshold: float
    ) -> list[str]:
        ids = [f"{request_id}:{i}" for i in range(len(rows))]
        stamp = now()
        values = [
            (ids[i], stamp, model_id, *row, float(probabilities[i]), float(threshold))
            for i, row in enumerate(rows[schema.FEATURES].itertuples(index=False, name=None))
        ]
        columns = ", ".join(
            [
                "prediction_id",
                "created_at",
                "model_id",
                *schema.FEATURES,
                "probability",
                "threshold",
            ]
        )
        marks = ", ".join("?" * (len(schema.FEATURES) + 5))
        self._write(f"INSERT INTO predictions ({columns}) VALUES ({marks})", values)
        return ids

    def attach_labels(self, labels: dict[str, int]) -> int:
        """Join outcomes that arrive later. Returns how many predictions matched."""
        if any(value not in (0, 1) for value in labels.values()):
            raise ValueError("labels must be 0 or 1")
        stamp = now()
        with connect(self.db_path) as db:
            before = db.total_changes
            db.executemany(
                "UPDATE predictions SET label=?, labelled_at=? WHERE prediction_id=?",
                [(int(value), stamp, key) for key, value in labels.items()],
            )
            return db.total_changes - before

    def record_rejection(self, endpoint: str, kinds: list[str]) -> None:
        self._write(
            "INSERT INTO rejections VALUES (?, ?, ?)",
            [(now(), endpoint, json.dumps(sorted(set(kinds))))],
        )

    def window(self, size: int, model_id: str | None = None) -> Window:
        """The most recent ``size`` predictions, oldest first."""
        clause = "WHERE model_id=?" if model_id else ""
        parameters = (model_id, size) if model_id else (size,)
        with connect(self.db_path) as db:
            rows = db.execute(
                f"SELECT rowid, * FROM predictions {clause} ORDER BY rowid DESC LIMIT ?",
                parameters,
            ).fetchall()
        rows = rows[::-1]
        return Window(
            ids=[row["prediction_id"] for row in rows],
            features=pd.DataFrame(
                [[row[name] for name in schema.FEATURES] for row in rows], columns=schema.FEATURES
            ),
            probabilities=np.array([row["probability"] for row in rows], dtype=float),
            labels=np.array(
                [np.nan if row["label"] is None else row["label"] for row in rows], dtype=float
            ),
        )

    def totals(self) -> dict:
        with connect(self.db_path) as db:
            predictions = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            rejected = db.execute("SELECT kinds FROM rejections").fetchall()
        kinds = Counter(kind for row in rejected for kind in json.loads(row["kinds"]))
        return {
            "predictions": predictions,
            "rejected_requests": len(rejected),
            "rejections_by_kind": dict(sorted(kinds.items())),
        }
