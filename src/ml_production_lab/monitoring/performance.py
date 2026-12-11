"""Performance monitoring, only when enough labels have actually arrived."""

import numpy as np

from ml_production_lab import evaluation


def assess(labels, probabilities, threshold: float, baseline: dict, criteria: dict) -> dict:
    """``labels`` holds 0, 1 or NaN (not yet known).

    A partly labelled window is not scored: failures tend to be confirmed before
    healthy runs, so metrics on the labelled subset would be biased.
    """
    limits = criteria["performance"]
    labels = np.asarray(labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    known = ~np.isnan(labels)
    positives = int(np.sum(labels[known] == 1))
    result = {
        "status": "insufficient_labels",
        "predictions": len(labels),
        "labelled": int(known.sum()),
        "labelled_fraction": float(known.mean()) if len(labels) else 0.0,
        "labelled_failures": positives,
        "required_labelled_fraction": limits["min_labelled_fraction"],
        "required_failures": limits["min_positives"],
    }
    if result["labelled_fraction"] < limits["min_labelled_fraction"]:
        return result
    if positives < limits["min_positives"]:
        return result
    scored = evaluation.evaluate(labels[known], probabilities[known], threshold)
    breaches = [
        name
        for name in ("recall", "precision")
        if scored[name] < baseline[name] - limits[f"{name}_drop"]
    ]
    return {
        **result,
        "status": "alert" if breaches else "ok",
        "breaches": breaches,
        "precision": scored["precision"],
        "recall": scored["recall"],
        "average_precision": scored["average_precision"],
        "brier": scored["brier"],
        "confusion_matrix": scored["confusion_matrix"],
        "baseline": {name: baseline[name] for name in ("precision", "recall")},
    }
