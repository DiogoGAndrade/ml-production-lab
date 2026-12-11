"""Idempotent, fingerprint-checked ingestion of the UCI AI4I 2020 dataset."""

import hashlib
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ml_production_lab import schema, validation

CSV_MEMBER = "ai4i2020.csv"
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024


class IntegrityError(RuntimeError):
    """Downloaded or cached bytes do not match the pinned fingerprint."""


@dataclass(frozen=True)
class IngestResult:
    csv_path: Path
    manifest_path: Path
    sha256: str
    rows: int
    downloaded: bool


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonicalise(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=schema.RAW_COLUMN_MAP)


def load_processed(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ml-production-lab/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(payload) > MAX_DOWNLOAD_BYTES:
        raise IntegrityError("download exceeds the size limit")
    return payload


def ingest(data_dir: Path, url: str, sha256: str, provenance: dict | None = None) -> IngestResult:
    """Download (once), verify, validate and normalise the dataset.

    The cached zip is trusted only if its SHA-256 equals the pinned value, and the
    processed CSV is rewritten only when its content would change.
    """
    data_dir = Path(data_dir)
    raw_path = data_dir / "raw" / "ai4i2020.zip"
    csv_path = data_dir / "processed" / "ai4i2020.csv"
    manifest_path = data_dir / "processed" / "manifest.json"

    downloaded = not (raw_path.exists() and sha256_file(raw_path) == sha256)
    payload = _fetch(url) if downloaded else raw_path.read_bytes()
    actual = sha256_bytes(payload)
    if actual != sha256:
        raise IntegrityError(f"SHA-256 mismatch: expected {sha256}, got {actual}")
    if downloaded:
        _write_if_changed(raw_path, payload)

    # Read one named member into memory; nothing is extracted to arbitrary paths.
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        member = archive.read(CSV_MEMBER)
    frame = validation.validate_dataset(canonicalise(pd.read_csv(io.BytesIO(member))))

    _write_if_changed(csv_path, frame.to_csv(index=False, lineterminator="\n").encode())
    manifest = {
        **(provenance or {}),
        "source_url": url,
        "archive_sha256": sha256,
        "csv_member": CSV_MEMBER,
        "csv_member_sha256": sha256_bytes(member),
        "processed_sha256": sha256_file(csv_path),
        "rows": len(frame),
        "columns": list(frame.columns),
    }
    _write_if_changed(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode())
    return IngestResult(csv_path, manifest_path, sha256, len(frame), downloaded)


def _write_if_changed(path: Path, payload: bytes) -> None:
    if path.exists() and path.read_bytes() == payload:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)
