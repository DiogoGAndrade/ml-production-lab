import numpy as np
import pytest

from ml_production_lab import data, features, schema, simulation, training
from ml_production_lab.monitoring import batch as batch_monitor
from ml_production_lab.monitoring import scenarios

CRITERIA = {
    "min_sample": 500,
    "quality": {"max_invalid_share": 0.01},
    "numeric": {"psi_alert": 0.1, "ks_alert": 0.08, "bins": 10},
    "categorical": {"psi_alert": 0.05},
    "prediction": {"psi_alert": 0.1, "alert_rate_change": 0.02},
    "performance": {
        "min_positives": 30,
        "min_labelled_fraction": 0.95,
        "recall_drop": 0.1,
        "precision_drop": 0.15,
    },
}


@pytest.fixture(scope="module")
def world():
    from conftest import make_raw_frame

    frame = data.canonicalise(make_raw_frame(n=6000, seed=6))
    pipeline = training.fit(
        "random_forest", {"n_estimators": 30, "min_samples_leaf": 3}, 1, frame.iloc[:4000]
    )
    held_out = training.predict(pipeline, frame.iloc[4000:])
    artifact = training.make_artifact(pipeline, "random_forest", 0.3, frame.iloc[:4000], held_out)
    scored = training.evaluation.evaluate(frame.iloc[4000:][schema.TARGET], held_out, 0.3)
    return artifact, {"precision": scored["precision"], "recall": scored["recall"]}


def _monitor(world, rows, labels=None):
    artifact, baseline = world
    return batch_monitor.monitor_batch(artifact, rows, labels, baseline, CRITERIA)


def _source(world):
    return world[0]["reference"]["features"]


def test_clean_labelled_batch_raises_nothing(world):
    rows = simulation.Simulator(_source(world), seed=2).sample(2000)
    # The fixture's training data has no tool-wear failures, so neither may this batch.
    rules = simulation.Rules(twf_probability=0.0)
    labels = simulation.label(rows, rules, np.random.default_rng(2))

    report = _monitor(world, rows, labels)

    assert report["alerts"] == []


def test_corrupted_rows_alert_and_are_kept_out_of_the_model(world):
    rows = simulation.Simulator(_source(world), seed=2).sample(1000)
    rows.loc[:49, "torque_nm"] = np.nan

    report = _monitor(world, rows)

    assert "data_quality" in report["alerts"]
    assert report["data_quality"]["invalid_rows"] == 50
    assert report["prediction_drift"]["sample_size"] == 950
    assert report["performance"]["status"] == "no_labels"


def test_schema_change_alerts_and_nothing_is_scored(world):
    rows = simulation.Simulator(_source(world), seed=2).sample(1000)

    report = _monitor(world, rows.rename(columns={"torque_nm": "torque"}))

    assert report["alerts"] == ["data_quality"]
    assert report["data_quality"]["missing_columns"] == ["torque_nm"]
    assert report["feature_drift"]["status"] == "insufficient_sample"


def _generate(world, name, seed=11, n=2000):
    scenario = scenarios.SCENARIOS[name]
    return scenarios.generate(scenario, _source(world), 0.05, n, seed)


def test_scenarios_are_reproducible(world):
    first, second = _generate(world, "covariate_load"), _generate(world, "covariate_load")

    assert first[0].equals(second[0])
    np.testing.assert_array_equal(first[1], second[1])


def test_concept_shift_changes_outcomes_but_not_inputs(world):
    stable_rows, stable_labels = _generate(world, "stable")
    shifted_rows, shifted_labels = _generate(world, "concept_shift")

    assert shifted_rows.equals(stable_rows)
    assert shifted_labels.sum() > stable_labels.sum()


def test_ambient_shift_moves_temperatures_only(world):
    stable_rows, _ = _generate(world, "stable")
    hot_rows, _ = _generate(world, "covariate_ambient")

    changed = [c for c in schema.FEATURES if not hot_rows[c].equals(stable_rows[c])]

    assert changed == ["air_temperature_k", "process_temperature_k"]


def test_every_scenario_states_whether_it_changes_inputs_or_the_relationship():
    kinds = {scenario.kind for scenario in scenarios.SCENARIOS.values()}

    assert kinds == {"stable", "covariate", "data_quality", "concept"}
    assert all(scenario.description for scenario in scenarios.SCENARIOS.values())


def test_labels_become_known_failures_first_healthy_rows_later():
    labels = np.array([1, 0, 1, 0])

    assert np.isnan(scenarios.known_labels(labels, age=0)).all()
    early = scenarios.known_labels(labels, age=scenarios.FAILURE_DELAY)
    assert early[0] == 1 and np.isnan(early[1])
    np.testing.assert_array_equal(
        scenarios.known_labels(labels, age=scenarios.HEALTHY_DELAY), labels
    )


def test_delayed_label_replay_only_scores_matured_batches(world):
    replay = scenarios.delayed_label_replay(
        _source(world), 0.05, world[0], world[1], CRITERIA, seed=3
    )
    steps = replay["steps"]

    assert steps[0]["matured_batches"] == []
    assert steps[0]["matured"]["status"] == "no_labels"
    for step in steps:
        assert all(step["step"] - b >= scenarios.HEALTHY_DELAY for b in step["matured_batches"])
    partial = [s for s in steps if s["naive_on_partial_labels"] is not None]
    assert partial and all(
        s["naive_on_partial_labels"]["labelled_fraction"] < 1 for s in partial[:1]
    )


def test_features_never_include_labels(world):
    rows, _ = _generate(world, "stable")

    assert features.select_features(rows).equals(rows)
