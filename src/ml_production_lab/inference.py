"""Serving the active registry model."""

import threading
from dataclasses import dataclass

import pandas as pd

from ml_production_lab import schema, training
from ml_production_lab.registry import (
    ArtifactIntegrityError,
    ModelRecord,
    Registry,
)


class ModelUnavailable(RuntimeError):
    """There is no active model that can safely be served."""


@dataclass(frozen=True)
class LoadedModel:
    record: ModelRecord
    artifact: dict

    @property
    def model_id(self) -> str:
        return self.record.model_id

    @property
    def threshold(self) -> float:
        return self.artifact["threshold"]


class ModelService:
    """Loads the active model once, and again when the registry's choice changes."""

    def __init__(self, registry: Registry):
        self.registry = registry
        self._loaded: LoadedModel | None = None
        self._lock = threading.Lock()

    def current(self) -> LoadedModel:
        record = self.registry.active()
        if record is None:
            raise ModelUnavailable("no active model; run the bootstrap command")
        loaded = self._loaded
        if loaded is not None and loaded.model_id == record.model_id:
            return loaded
        with self._lock:
            try:
                artifact = self.registry.load(record.model_id)  # verifies the SHA-256
            except ArtifactIntegrityError as error:
                raise ModelUnavailable(str(error)) from error
            self._loaded = LoadedModel(record, artifact)
        return self._loaded


def score(model: LoadedModel, rows: pd.DataFrame):
    return training.predict(model.artifact["pipeline"], rows)


def range_warnings(model: LoadedModel, rows: pd.DataFrame) -> list[list[dict]]:
    """Per row, the readings that fall outside what the model saw in training.

    This checks one feature at a time, so an unusual combination of individually
    ordinary values is not detected.
    """
    ranges = model.artifact["training_ranges"]
    warnings: list[list[dict]] = [[] for _ in range(len(rows))]
    for name in schema.NUMERIC_FEATURES:
        low, high = ranges[name]["min"], ranges[name]["max"]
        values = rows[name].to_numpy()
        for index in ((values < low) | (values > high)).nonzero()[0]:
            warnings[index].append(
                {
                    "feature": name,
                    "value": float(values[index]),
                    "training_range": [low, high],
                    "message": "outside the training range; the estimate is less reliable",
                }
            )
    return warnings
