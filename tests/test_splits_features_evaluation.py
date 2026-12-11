import numpy as np
import pytest

from ml_production_lab import data, evaluation, features, schema, splits


@pytest.fixture
def frame(raw_frame):
    return data.canonicalise(raw_frame)


def _split(frame, seed=7):
    return splits.blocked_split(frame, block_size=100, n_folds=5, seed=seed)


def test_split_is_deterministic_and_covers_every_row_once(frame):
    first, second = _split(frame), _split(frame)

    for name in ("train", "validation", "test"):
        np.testing.assert_array_equal(first.indices[name], second.indices[name])
    joined = np.concatenate([first.indices[n] for n in ("train", "validation", "test")])
    np.testing.assert_array_equal(np.sort(joined), np.arange(len(frame)))


def test_split_never_cuts_a_block_across_partitions(frame):
    split = _split(frame)
    blocks = {name: set(split.blocks[index]) for name, index in split.indices.items()}

    assert not blocks["train"] & blocks["test"]
    assert not blocks["train"] & blocks["validation"]
    assert not blocks["validation"] & blocks["test"]


def test_each_partition_contains_failures(frame):
    for index in _split(frame).indices.values():
        assert frame[schema.TARGET].to_numpy()[index].sum() > 0


def test_model_inputs_exclude_ids_and_failure_modes(frame):
    inputs = features.select_features(frame)

    assert list(inputs.columns) == schema.FEATURES
    assert not set(inputs.columns) & schema.FORBIDDEN_FEATURES


@pytest.mark.parametrize("column", ["udi", "product_id", "twf", "hdf", "rnf", "machine_failure"])
def test_leaky_columns_are_refused(column):
    with pytest.raises(features.LeakageError, match=column):
        features.assert_no_leakage([*schema.FEATURES, column])


def test_changing_leaky_columns_cannot_change_model_inputs(frame):
    tampered = frame.copy()
    tampered["hdf"] = 1 - tampered["hdf"]
    tampered["udi"] = tampered["udi"][::-1].to_numpy()
    tampered["machine_failure"] = 1

    assert features.select_features(tampered).equals(features.select_features(frame))


def test_preprocessor_imputes_missing_values(frame):
    inputs = features.select_features(frame)
    prepared = features.build_preprocessor(scale=True).fit(inputs)
    holes = inputs.head(3).copy()
    holes.loc[0, "torque_nm"] = np.nan

    assert np.isfinite(prepared.transform(holes)).all()


def test_metrics_match_a_hand_worked_example():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.2, 0.9, 0.3])

    result = evaluation.evaluate(y, p, threshold=0.5)

    assert result["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["roc_auc"] == pytest.approx(5 / 6)
    assert result["brier"] == pytest.approx((0.01 + 0.36 + 0.04 + 0.01 + 0.49) / 5)
    assert result["alert_rate"] == pytest.approx(0.4)


def test_threshold_minimises_the_stated_cost():
    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0.0, 0.3, 90), np.linspace(0.25, 0.9, 10)])

    cheap_misses = evaluation.select_threshold(y, p, cost_false_negative=1, cost_false_positive=10)
    dear_misses = evaluation.select_threshold(y, p, cost_false_negative=100, cost_false_positive=1)

    assert dear_misses.threshold < cheap_misses.threshold
    assert evaluation.evaluate(y, p, dear_misses.threshold)["recall"] == 1.0


def test_block_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    p = np.clip(y * 0.4 + rng.random(600) * 0.6, 0, 1)
    blocks = np.arange(600) // 50

    low, high = evaluation.block_bootstrap_interval(
        y, p, blocks, metric="average_precision", threshold=0.5, resamples=200, seed=1
    )

    point = evaluation.evaluate(y, p, 0.5)["average_precision"]
    assert low <= point <= high
