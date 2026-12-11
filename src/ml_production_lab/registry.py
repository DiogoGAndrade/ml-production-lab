"""Local model registry: candidates, one active model, archive and history.

Artifacts are joblib (pickle) files, so loading one executes code. The registry
therefore only loads files it wrote itself, inside its own model folder, whose
SHA-256 still equals the value recorded at registration. There is no upload path.
"""

import io
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import joblib

from ml_production_lab.data import sha256_bytes, sha256_file
from ml_production_lab.db import connect, now

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('candidate', 'active', 'archived', 'rejected')),
    run_id TEXT NOT NULL,
    artifact_relpath TEXT NOT NULL,
    artifact_sha256 TEXT NOT NULL,
    metadata TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_model ON models (status) WHERE status = 'active';
CREATE TABLE IF NOT EXISTS registry_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    event TEXT NOT NULL,
    model_id TEXT NOT NULL REFERENCES models (model_id),
    previous_model_id TEXT,
    reason TEXT NOT NULL
);
"""


class RegistryError(RuntimeError):
    """The requested state change is not allowed."""


class ArtifactIntegrityError(RuntimeError):
    """An artifact is missing, has changed, or lies outside the model folder."""


@dataclass(frozen=True)
class ModelRecord:
    model_id: str
    created_at: str
    status: str
    run_id: str
    artifact_relpath: str
    artifact_sha256: str
    metadata: dict


class Registry:
    def __init__(self, db_path: Path, models_dir: Path):
        self.db_path = Path(db_path)
        self.models_dir = Path(models_dir)
        self._schema_ready = False
        self._reader: sqlite3.Connection | None = None
        self._reader_lock = threading.Lock()

    def _connect(self):
        if not self._schema_ready:  # once per instance: the API reads on every request
            with connect(self.db_path, SCHEMA):
                self._schema_ready = True
        return connect(self.db_path)

    def register(self, artifact: object, metadata: dict, run_id: str) -> str:
        model_id = f"model-{uuid.uuid4().hex[:10]}"
        relpath = f"{model_id}/model.joblib"
        target = self.models_dir / relpath
        target.parent.mkdir(parents=True, exist_ok=False)
        joblib.dump(artifact, target)
        digest = sha256_file(target)
        (target.parent / "metadata.json").write_text(
            json.dumps({**metadata, "model_id": model_id, "artifact_sha256": digest}, indent=2),
            encoding="utf-8",
        )
        with self._connect() as db:
            db.execute(
                "INSERT INTO models VALUES (?, ?, 'candidate', ?, ?, ?, ?)",
                (model_id, now(), run_id, relpath, digest, json.dumps(metadata)),
            )
            self._event(db, "register", model_id, None, "registered as candidate")
        return model_id

    def get(self, model_id: str) -> ModelRecord:
        with self._connect() as db:
            return self._get(db, model_id)

    def active(self) -> ModelRecord | None:
        """Read on every API request, so it keeps one connection open for this query."""
        with self._reader_lock:
            if self._reader is None:
                with self._connect():
                    pass
                self._reader = sqlite3.connect(self.db_path, timeout=10, check_same_thread=False)
                self._reader.row_factory = sqlite3.Row
            # No explicit transaction, so each call sees the latest committed state.
            # fetchall exhausts the statement, so no read snapshot is left open.
            rows = self._reader.execute("SELECT * FROM models WHERE status='active'").fetchall()
        return _record(rows[0]) if rows else None

    def close(self) -> None:
        with self._reader_lock:
            if self._reader is not None:
                self._reader.close()
                self._reader = None

    def list_models(self) -> list[ModelRecord]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM models ORDER BY rowid").fetchall()
        return [_record(row) for row in rows]

    def history(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM registry_events ORDER BY event_id").fetchall()
        return [dict(row) for row in rows]

    def promote(self, model_id: str, reason: str) -> ModelRecord:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            candidate = self._get(db, model_id)
            if candidate.status != "candidate":
                raise RegistryError(f"cannot promote a model that is {candidate.status}")
            self._verify(candidate)
            previous = self._swap_active(db, model_id)
            self._event(db, "promote", model_id, previous, reason)
        return self.get(model_id)

    def reject(self, model_id: str, reason: str) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            record = self._get(db, model_id)
            if record.status != "candidate":
                raise RegistryError(f"cannot reject a model that is {record.status}")
            db.execute("UPDATE models SET status='rejected' WHERE model_id=?", (model_id,))
            self._event(db, "reject", model_id, None, reason)

    def rollback(self, reason: str) -> ModelRecord:
        """Restore the model that was active before the current one was promoted."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT model_id FROM models WHERE status='active'").fetchone()
            if current is None:
                raise RegistryError("there is no active model to roll back")
            promoted = db.execute(
                "SELECT previous_model_id FROM registry_events "
                "WHERE event='promote' AND model_id=? ORDER BY event_id DESC LIMIT 1",
                (current["model_id"],),
            ).fetchone()
            if promoted is None or promoted["previous_model_id"] is None:
                raise RegistryError("there is no previous model to roll back to")
            target = self._get(db, promoted["previous_model_id"])
            self._verify(target)
            replaced = self._swap_active(db, target.model_id)
            self._event(db, "rollback", target.model_id, replaced, reason)
        return self.get(target.model_id)

    def artifact_path(self, model_id: str) -> Path:
        return self._resolve(self.get(model_id))

    def load(self, model_id: str) -> object:
        """Deserialise exactly the bytes whose SHA-256 was checked, never a second read."""
        record = self.get(model_id)
        path = self._verify_location(record)
        payload = path.read_bytes()
        if sha256_bytes(payload) != record.artifact_sha256:
            raise ArtifactIntegrityError(f"SHA-256 mismatch for {record.model_id}")
        return joblib.load(io.BytesIO(payload))

    def _resolve(self, record: ModelRecord) -> Path:
        root = self.models_dir.resolve()
        path = (root / record.artifact_relpath).resolve()
        if not path.is_relative_to(root):
            raise ArtifactIntegrityError(f"artifact path is outside {root}")
        return path

    def _verify_location(self, record: ModelRecord) -> Path:
        path = self._resolve(record)
        if not path.is_file():
            raise ArtifactIntegrityError(f"artifact is missing for {record.model_id}")
        return path

    def _verify(self, record: ModelRecord) -> Path:
        path = self._verify_location(record)
        if sha256_file(path) != record.artifact_sha256:
            raise ArtifactIntegrityError(f"SHA-256 mismatch for {record.model_id}")
        return path

    @staticmethod
    def _get(db, model_id: str) -> ModelRecord:
        row = db.execute("SELECT * FROM models WHERE model_id=?", (model_id,)).fetchone()
        if row is None:
            raise RegistryError(f"unknown model {model_id}")
        return _record(row)

    @staticmethod
    def _swap_active(db, model_id: str) -> str | None:
        current = db.execute("SELECT model_id FROM models WHERE status='active'").fetchone()
        db.execute("UPDATE models SET status='archived' WHERE status='active'")
        db.execute("UPDATE models SET status='active' WHERE model_id=?", (model_id,))
        return current["model_id"] if current else None

    @staticmethod
    def _event(db, event: str, model_id: str, previous: str | None, reason: str) -> None:
        db.execute(
            "INSERT INTO registry_events "
            "(created_at, event, model_id, previous_model_id, reason) VALUES (?, ?, ?, ?, ?)",
            (now(), event, model_id, previous, reason),
        )


def _record(row) -> ModelRecord:
    return ModelRecord(**{**dict(row), "metadata": json.loads(row["metadata"])})
