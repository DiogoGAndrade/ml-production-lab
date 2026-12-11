"""Metrics, cost-based threshold selection, calibration and block bootstrap intervals."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

CALIBRATION_EDGES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0)


def confusion(y: np.ndarray, alerts: np.ndarray) -> dict[str, int]:
    return {
        "tn": int(np.sum((y == 0) & ~alerts)),
        "fp": int(np.sum((y == 0) & alerts)),
        "fn": int(np.sum((y == 1) & ~alerts)),
        "tp": int(np.sum((y == 1) & alerts)),
    }


def evaluate(y, p, threshold: float) -> dict:
    """All metrics for probabilities ``p``; an alert is raised when p >= threshold."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    alerts = p >= threshold
    counts = confusion(y, alerts)
    predicted, actual = counts["tp"] + counts["fp"], counts["tp"] + counts["fn"]
    precision = counts["tp"] / predicted if predicted else 0.0
    recall = counts["tp"] / actual if actual else 0.0
    both_classes = 0 < actual < len(y)
    return {
        "n": len(y),
        "positives": actual,
        "prevalence": actual / len(y),
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y, p)) if actual else None,
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else None,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "confusion_matrix": counts,
        "brier": float(brier_score_loss(y, p)),
        "alert_rate": float(alerts.mean()),
    }


def expected_cost(counts: dict, cost_false_negative: float, cost_false_positive: float) -> float:
    """Cost per 1,000 observations, in the same arbitrary units as the two costs."""
    total = sum(counts.values())
    cost = counts["fn"] * cost_false_negative + counts["fp"] * cost_false_positive
    return 1000.0 * cost / total


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    cost_per_1000: float


def select_threshold(
    y, p, cost_false_negative: float, cost_false_positive: float
) -> ThresholdChoice:
    """Lowest expected cost on the supplied (validation) data. Never pass test data."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    levels = np.unique(p)
    middles = (levels[:-1] + levels[1:]) / 2
    candidates = np.unique(np.concatenate([[levels[0]], middles, [np.nextafter(levels[-1], 2.0)]]))
    costs = [
        expected_cost(confusion(y, p >= t), cost_false_negative, cost_false_positive)
        for t in candidates
    ]
    # Ties go to the higher threshold, which raises fewer alerts for the same cost.
    best = len(costs) - 1 - int(np.argmin(costs[::-1]))
    return ThresholdChoice(float(candidates[best]), float(costs[best]))


def calibration_table(y, p, edges=CALIBRATION_EDGES) -> list[dict]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    positions = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    table = []
    for i in range(len(edges) - 1):
        members = positions == i
        if members.any():
            table.append(
                {
                    "from": edges[i],
                    "to": edges[i + 1],
                    "n": int(members.sum()),
                    "mean_predicted": float(p[members].mean()),
                    "observed_rate": float(y[members].mean()),
                }
            )
    return table


def expected_calibration_error(y, p) -> float:
    table = calibration_table(y, p)
    total = sum(row["n"] for row in table)
    return float(
        sum(row["n"] * abs(row["mean_predicted"] - row["observed_rate"]) for row in table) / total
    )


def _block_resamples(blocks, resamples: int, seed: int):
    """Row indices of bootstrap samples drawn block by block."""
    blocks = np.asarray(blocks)
    members = [np.flatnonzero(blocks == block) for block in np.unique(blocks)]
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        yield np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])


def paired_gain_interval(y, p_old, p_new, blocks, resamples: int, seed: int) -> tuple[float, float]:
    """95% interval for the average-precision gain of ``p_new`` over ``p_old``."""
    y = np.asarray(y, dtype=int)
    p_old, p_new = np.asarray(p_old, dtype=float), np.asarray(p_new, dtype=float)
    gains = [
        average_precision_score(y[i], p_new[i]) - average_precision_score(y[i], p_old[i])
        for i in _block_resamples(blocks, resamples, seed)
        if y[i].sum() > 0
    ]
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(low), float(high)


def block_bootstrap_interval(
    y, p, blocks, metric: str, threshold: float, resamples: int, seed: int
) -> tuple[float, float]:
    """95% percentile interval, resampling whole row blocks rather than single rows."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    values = []
    for chosen in _block_resamples(blocks, resamples, seed):
        if 0 < y[chosen].sum() < len(chosen):
            values.append(evaluate(y[chosen], p[chosen], threshold)[metric])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
