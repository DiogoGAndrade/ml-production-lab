"""Local experiment tracking in SQLite.

MLflow was not adopted: this project needs one run table and an artifact hash,
and MLflow would add a large dependency tree to a disk-constrained machine.
"""

import json
import platform
import subprocess
import uuid
from importlib import metadata
from pathlib import Path

from ml_production_lab.db import connect, now

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    record TEXT NOT NULL
);
"""

REQUIRED_FIELDS = (
    "dataset_sha256",
    "code_version",
    "hyperparameters",
    "metrics",
    "threshold",
    "feature_schema",
    "artifact_sha256",
    "dependency_versions",
)

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "joblib",
    "pandera",
    "pydantic",
    "fastapi",
)


def new_run_id() -> str:
    return f"run-{uuid.uuid4().hex[:12]}"


def log_run(db_path: Path, record: dict, run_id: str | None = None) -> str:
    missing = [field for field in REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"run record is missing: {', '.join(missing)}")
    run_id = run_id or new_run_id()
    with connect(db_path, SCHEMA) as db:
        db.execute("INSERT INTO runs VALUES (?, ?, ?)", (run_id, now(), json.dumps(record)))
    return run_id


def get_run(db_path: Path, run_id: str) -> dict:
    with connect(db_path, SCHEMA) as db:
        row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(run_id)
    return {**dict(row), "record": json.loads(row["record"])}


def list_runs(db_path: Path) -> list[dict]:
    with connect(db_path, SCHEMA) as db:
        rows = db.execute("SELECT * FROM runs ORDER BY rowid").fetchall()
    return [{**dict(row), "record": json.loads(row["record"])} for row in rows]


def code_version(root: Path) -> dict:
    """Git commit of the code that produced a run, and whether it had local edits."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}  # e.g. inside a container image without .git


def dependency_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions
