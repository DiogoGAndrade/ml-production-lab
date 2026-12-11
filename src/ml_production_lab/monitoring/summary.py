"""The live monitoring summary for the model that is currently active."""

from ml_production_lab.monitoring import drift, performance
from ml_production_lab.monitoring.store import PredictionLog


def build_summary(
    log: PredictionLog, model_id: str, artifact: dict, baseline: dict, criteria: dict, size: int
) -> dict:
    window = log.window(size, model_id=model_id)
    totals = log.totals()
    reference = artifact["reference"]
    return {
        "model_version": model_id,
        "window": len(window.ids),
        "predictions_logged": totals["predictions"],
        "data_quality": {
            "rejected_requests": totals["rejected_requests"],
            "rejections_by_kind": totals["rejections_by_kind"],
        },
        "feature_drift": drift.feature_drift(reference["features"], window.features, criteria),
        "prediction_drift": drift.prediction_drift(
            reference["probabilities"], window.probabilities, artifact["threshold"], criteria
        ),
        "performance": performance.assess(
            window.labels, window.probabilities, artifact["threshold"], baseline, criteria
        ),
        "note": "Drift is not evidence of degraded performance; only labels can show that.",
    }
