import numpy as np
import pytest

from ml_production_lab import data, features, schema, simulation
from ml_production_lab.monitoring import drift, performance
from ml_production_lab.monitoring.store import PredictionLog

CRITERIA = {
    "min_sample": 500,
    "numeric": {"psi_alert": 0.2, "ks_alert": 0.1, "bins": 10},
    "categorical": {"psi_alert": 0.1},
    "prediction": {"psi_alert": 0.2, "alert_rate_change": 0.025},
    "performance": {
        "min_positives": 30,
        "min_labelled_fraction": 0.95,
        "recall_drop": 0.1,
        "precision_drop": 0.15,
    },
}


@pytest.fixture(scope="module")
def reference():
    from conftest import make_raw_frame

    return features.select_features(data.canonicalise(make_raw_frame(n=6000, seed=4)))


def _sample(reference, n=2000, seed=1):
    return simulation.Simulator(reference, seed=seed).sample(n)


def test_same_distribution_raises_no_feature_alert(reference):
    result = drift.feature_drift(reference, _sample(reference), CRITERIA)

    assert result["status"] == "ok"
    assert result["drifted"] == []


def test_a_shifted_numeric_feature_is_named(reference):
    current = _sample(reference)
    current["torque_nm"] = current["torque_nm"] + 6

    result = drift.feature_drift(reference, current, CRITERIA)

    assert result["status"] == "alert"
    assert result["drifted"] == ["torque_nm"]


def test_a_changed_category_mix_is_named(reference):
    current = _sample(reference)
    current.loc[: len(current) // 2, "type"] = "H"

    assert drift.feature_drift(reference, current, CRITERIA)["drifted"] == ["type"]


def test_small_batches_get_no_drift_verdict(reference):
    current = _sample(reference, n=499)
    current["torque_nm"] += 30

    result = drift.feature_drift(reference, current, CRITERIA)

    assert result["status"] == "insufficient_sample"
    assert result["drifted"] == []


def test_alert_threshold_is_applied_as_configured(reference):
    current = _sample(reference)
    current["torque_nm"] += 6
    lax = {**CRITERIA, "numeric": {"psi_alert": 99, "ks_alert": 1.0, "bins": 10}}

    assert drift.feature_drift(reference, current, lax)["status"] == "ok"


def test_prediction_drift_watches_alert_rate():
    rng = np.random.default_rng(0)
    reference = rng.beta(0.3, 8, 2000)
    same = rng.beta(0.3, 8, 2000)
    higher = np.concatenate([same[:1800], np.full(200, 0.9)])

    assert drift.prediction_drift(reference, same, 0.2, CRITERIA)["status"] == "ok"
    shifted = drift.prediction_drift(reference, higher, 0.2, CRITERIA)
    assert shifted["status"] == "alert"
    assert shifted["alert_rate_current"] > shifted["alert_rate_reference"]


def _labelled(recall_hits: int, positives: int = 60, n: int = 2000):
    y = np.zeros(n)
    p = np.zeros(n)
    y[:positives] = 1
    p[:recall_hits] = 0.9
    return y, p


BASELINE = {"precision": 0.9, "recall": 0.8}


def test_performance_alert_needs_enough_labelled_failures():
    y, p = _labelled(recall_hits=0, positives=10)

    result = performance.assess(y, p, 0.5, BASELINE, CRITERIA)

    assert result["status"] == "insufficient_labels"


def test_recall_drop_raises_a_performance_alert():
    healthy = performance.assess(*_labelled(48), 0.5, BASELINE, CRITERIA)
    degraded = performance.assess(*_labelled(30), 0.5, BASELINE, CRITERIA)

    assert healthy["status"] == "ok"
    assert degraded["status"] == "alert"
    assert "recall" in degraded["breaches"]


def test_unlabelled_predictions_are_never_counted_as_negatives():
    y, p = _labelled(48)
    y[100:] = np.nan  # failures are confirmed first, healthy runs are still open

    result = performance.assess(y, p, 0.5, BASELINE, CRITERIA)

    assert result["status"] == "insufficient_labels"
    assert result["labelled_fraction"] == pytest.approx(0.05)
    assert "precision" not in result


def test_prediction_log_attaches_delayed_labels(tmp_path, reference):
    log = PredictionLog(tmp_path / "mlpl.db")
    rows = reference.head(3).reset_index(drop=True)
    ids = log.record("req-1", "model-x", rows, np.array([0.1, 0.9, 0.2]), threshold=0.5)

    assert log.attach_labels({ids[1]: 1}) == 1
    window = log.window(10)

    assert list(window.features.columns) == schema.FEATURES
    assert np.isnan(window.labels[0]) and window.labels[1] == 1
    assert window.probabilities.tolist() == [0.1, 0.9, 0.2]


def test_prediction_log_refuses_unknown_ids_and_bad_labels(tmp_path):
    log = PredictionLog(tmp_path / "mlpl.db")

    assert log.attach_labels({"nope:0": 1}) == 0
    with pytest.raises(ValueError, match="0 or 1"):
        log.attach_labels({"req:0": 2})
