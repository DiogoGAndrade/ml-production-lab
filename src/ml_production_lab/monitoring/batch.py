"""Run every monitor over one batch of operational data."""

import numpy as np
import pandas as pd

from ml_production_lab import evaluation, schema, training, validation
from ml_production_lab.monitoring import drift, performance


def _usable_rows(rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows that pass the data contract, and the mask that selected them."""
    keep = ~validation.invalid_rows(rows).to_numpy()
    if not keep.any():
        return pd.DataFrame(columns=schema.FEATURES), keep
    usable = rows.loc[keep, schema.FEATURES].copy()
    usable[schema.NUMERIC_FEATURES] = usable[schema.NUMERIC_FEATURES].astype(float)
    return usable, keep


def monitor_batch(
    artifact: dict, rows: pd.DataFrame, labels, baseline: dict, criteria: dict
) -> dict:
    quality = validation.quality_report(rows)
    quality["invalid_share"] = quality["invalid_rows"] / len(rows) if len(rows) else 0.0
    schema_changed = bool(quality["missing_columns"] or quality["unexpected_columns"])
    too_many = quality["invalid_share"] > criteria["quality"]["max_invalid_share"]
    quality["status"] = "alert" if schema_changed or too_many else "ok"

    usable, keep = _usable_rows(rows)
    probabilities = training.predict(artifact["pipeline"], usable) if len(usable) else np.array([])
    reference = artifact["reference"]
    report = {
        "rows": len(rows),
        "data_quality": quality,
        "feature_drift": drift.feature_drift(reference["features"], usable, criteria),
        "prediction_drift": drift.prediction_drift(
            reference["probabilities"], probabilities, artifact["threshold"], criteria
        ),
        "performance": {"status": "no_labels"},
    }
    if labels is not None and len(usable):
        known = np.asarray(labels, dtype=float)[keep]
        if not np.isnan(known).all():
            report["performance"] = performance.assess(
                known, probabilities, artifact["threshold"], baseline, criteria
            )
            scored = ~np.isnan(known)
            if known[scored].sum() > 0:
                report["observed"] = evaluation.evaluate(
                    known[scored], probabilities[scored], artifact["threshold"]
                )
    report["alerts"] = [
        name
        for name in ("data_quality", "feature_drift", "prediction_drift", "performance")
        if report[name]["status"] == "alert"
    ]
    return report
