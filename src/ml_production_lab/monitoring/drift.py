"""Feature and prediction drift against a model's own reference snapshot.

Drift describes a change in inputs or scores. On its own it is not evidence that
performance has degraded; only labelled outcomes can show that.
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ml_production_lab import schema

EPSILON = 1e-4  # keeps the PSI finite when a bin is empty


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two vectors of proportions."""
    expected = np.clip(expected, EPSILON, None)
    actual = np.clip(actual, EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def quantile_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    return np.concatenate([[-np.inf], inner, [np.inf]])


def binned_psi(reference: np.ndarray, current: np.ndarray, bins: int) -> float:
    edges = quantile_edges(reference, bins)
    expected = np.histogram(reference, edges)[0] / len(reference)
    actual = np.histogram(current, edges)[0] / len(current)
    return psi(expected, actual)


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, criteria: dict) -> dict:
    result = {
        "status": "insufficient_sample",
        "sample_size": len(current),
        "min_sample": criteria["min_sample"],
        "drifted": [],
        "features": {},
    }
    if len(current) < criteria["min_sample"]:
        return result
    numeric = criteria["numeric"]
    for name in schema.NUMERIC_FEATURES:
        before = reference[name].dropna().to_numpy(dtype=float)
        after = current[name].dropna().to_numpy(dtype=float)
        index = binned_psi(before, after, numeric["bins"])
        distance = float(ks_2samp(before, after).statistic)
        result["features"][name] = {
            "psi": index,
            "ks": distance,
            "reference_mean": float(before.mean()),
            "current_mean": float(after.mean()),
            "alert": index >= numeric["psi_alert"] or distance >= numeric["ks_alert"],
        }
    for name in schema.CATEGORICAL_FEATURES:
        categories = schema.TYPE_CATEGORIES
        before = reference[name].value_counts(normalize=True).reindex(categories, fill_value=0)
        after = current[name].value_counts(normalize=True).reindex(categories, fill_value=0)
        index = psi(before.to_numpy(), after.to_numpy())
        result["features"][name] = {
            "psi": index,
            "reference_shares": before.to_dict(),
            "current_shares": after.to_dict(),
            "alert": index >= criteria["categorical"]["psi_alert"],
        }
    result["drifted"] = [name for name, values in result["features"].items() if values["alert"]]
    result["status"] = "alert" if result["drifted"] else "ok"
    return result


def prediction_drift(
    reference: np.ndarray, current: np.ndarray, threshold: float, criteria: dict
) -> dict:
    result = {
        "status": "insufficient_sample",
        "sample_size": len(current),
        "min_sample": criteria["min_sample"],
    }
    if len(current) < criteria["min_sample"]:
        return result
    limits = criteria["prediction"]
    index = binned_psi(np.asarray(reference), np.asarray(current), 10)
    before = float(np.mean(np.asarray(reference) >= threshold))
    after = float(np.mean(np.asarray(current) >= threshold))
    alert = index >= limits["psi_alert"] or abs(after - before) >= limits["alert_rate_change"]
    return {
        **result,
        "status": "alert" if alert else "ok",
        "psi": index,
        "alert_rate_reference": before,
        "alert_rate_current": after,
        "mean_probability_reference": float(np.mean(reference)),
        "mean_probability_current": float(np.mean(current)),
    }
