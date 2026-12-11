import numpy as np
import pytest

from ml_production_lab import data, features, schema, splits, tracking, training
from ml_production_lab.registry import Registry

CONFIG = {
    "seed": 3,
    "block_size": 100,
    "folds": 5,
    "bootstrap_resamples": 50,
    "selection_metric": "average_precision",
    "costs": {"false_negative": 10.0, "false_positive": 1.0},
    "models": {
        "dummy": {},
        "logistic_regression": {"C": 1.0, "max_iter": 2000},
        "random_forest": {"n_estimators": 20, "min_samples_leaf": 3},
        "hist_gradient_boosting": {"max_iter": 30, "early_stopping": False},
    },
}


@pytest.fixture(scope="module")
def frame():
    from conftest import make_raw_frame

    return data.canonicalise(make_raw_frame(n=4000, seed=1))


def _train(frame, root, config=CONFIG):
    registry = Registry(root / "mlpl.db", root / "models")
    result = training.run_training(
        frame, config, registry=registry, dataset_sha256="abc", repo_root=root
    )
    return registry, result


@pytest.fixture(scope="module")
def trained(frame, tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    registry, result = _train(frame, root)
    return root, registry, result


def test_selects_a_real_model_over_the_prevalence_baseline(trained):
    report = trained[2].report
    scores = {
        name: c["validation"]["average_precision"] for name, c in report["candidates"].items()
    }

    assert report["selected"] != "dummy"
    assert scores[report["selected"]] == max(scores.values())
    assert scores[report["selected"]] > scores["dummy"] * 3


def test_test_labels_influence_neither_selection_nor_threshold(frame, trained, tmp_path):
    _, _, honest = trained
    test_rows = splits.blocked_split(frame, 100, 5, CONFIG["seed"]).indices["test"]
    tampered = frame.copy()
    # Flip a random half of the test labels; the split itself must be recomputed on
    # the true labels, so pass the honest split in.
    column = tampered.columns.get_loc(schema.TARGET)
    tampered.iloc[test_rows[::2], column] = 1 - tampered.iloc[test_rows[::2], column]
    registry = Registry(tmp_path / "mlpl.db", tmp_path / "models")

    other = training.run_training(
        tampered,
        CONFIG,
        registry=registry,
        dataset_sha256="abc",
        repo_root=tmp_path,
        split=splits.blocked_split(frame, 100, 5, CONFIG["seed"]),
    )

    assert other.report["selected"] == honest.report["selected"]
    assert other.report["threshold"] == honest.report["threshold"]
    assert other.report["test"] != honest.report["test"]


def test_training_is_reproducible(frame, trained, tmp_path):
    _, registry, first = trained
    other_registry, second = _train(frame, tmp_path)
    inputs = features.select_features(frame)

    a = registry.load(first.model_id)["pipeline"].predict_proba(inputs)
    b = other_registry.load(second.model_id)["pipeline"].predict_proba(inputs)

    np.testing.assert_allclose(a, b)
    assert first.report["threshold"] == second.report["threshold"]


def test_run_is_tracked_with_artifact_hash_and_dataset_fingerprint(trained):
    root, registry, result = trained
    record = tracking.get_run(root / "mlpl.db", result.run_id)["record"]

    assert record["dataset_sha256"] == "abc"
    assert record["artifact_sha256"] == registry.get(result.model_id).artifact_sha256
    assert record["threshold"] == result.report["threshold"]
    assert record["feature_schema"]["features"] == schema.FEATURES


def test_training_registers_a_candidate_without_activating_it(trained):
    _, registry, result = trained

    assert registry.get(result.model_id).status == "candidate"
    assert registry.active() is None


def test_artifact_carries_reference_data_for_monitoring(trained):
    _, registry, result = trained
    artifact = registry.load(result.model_id)
    reference = artifact["reference"]

    assert list(reference["features"].columns) == schema.FEATURES
    assert len(reference["probabilities"]) == result.report["split"]["validation"]["rows"]
    assert (
        artifact["training_ranges"]["torque_nm"]["min"]
        <= artifact["training_ranges"]["torque_nm"]["max"]
    )


def test_row_order_investigation_uses_development_rows_only(frame):
    split = splits.blocked_split(frame, 100, 5, CONFIG["seed"])
    tampered = frame.copy()
    tampered.loc[split.indices["test"], "torque_nm"] = 199.0

    a = training.row_order_investigation(frame, split, CONFIG, family="logistic_regression")
    b = training.row_order_investigation(tampered, split, CONFIG, family="logistic_regression")

    assert a["cross_validation"] == b["cross_validation"]
    assert set(a["cross_validation"]) == {"random_rows", "blocked", "contiguous_segments"}
