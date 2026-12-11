import numpy as np
import pytest

from ml_production_lab import data, features, schema, simulation


@pytest.fixture
def frame(raw_frame):
    return data.canonicalise(raw_frame)


def test_documented_rules_are_checked_against_the_flags(frame):
    clean = simulation.audit(frame)
    frame.loc[0, "hdf"] = 1 - frame.loc[0, "hdf"]

    dirty = simulation.audit(frame)

    assert clean["deterministic_rules"]["hdf"]["mismatches"] == 0
    assert dirty["deterministic_rules"]["hdf"]["mismatches"] == 1


@pytest.mark.parametrize(
    ("row", "flag"),
    [
        (
            dict(air_temperature_k=300.0, process_temperature_k=308.0, rotational_speed_rpm=1300),
            "hdf",
        ),
        (dict(torque_nm=70.0, rotational_speed_rpm=1500), "pwf"),
        (dict(torque_nm=10.0, rotational_speed_rpm=1300), "pwf"),
        (dict(type="L", tool_wear_min=200, torque_nm=56.0), "osf"),
    ],
)
def test_each_published_rule_fires(row, flag):
    normal = dict(
        type="L",
        air_temperature_k=300.0,
        process_temperature_k=310.0,
        rotational_speed_rpm=1500,
        torque_nm=40.0,
        tool_wear_min=50,
    )

    assert not simulation.rule_flags(simulation.one_row(normal)).any(axis=None)
    assert simulation.rule_flags(simulation.one_row({**normal, **row}))[flag].iloc[0]


def test_simulator_is_reproducible_and_valid(frame):
    inputs = features.select_features(frame)

    first = simulation.Simulator(inputs, seed=5).sample(500)
    second = simulation.Simulator(inputs, seed=5).sample(500)

    assert first.equals(second)
    assert list(first.columns) == schema.FEATURES
    assert set(first["type"]) <= set(schema.TYPE_CATEGORIES)
    assert first["torque_nm"].min() >= 0


def test_simulator_does_not_replay_source_rows(frame):
    inputs = features.select_features(frame)

    sample = simulation.Simulator(inputs, seed=5).sample(1000)

    copies = sample.merge(inputs.drop_duplicates(), on=schema.FEATURES)
    assert len(copies) < 10


def test_altering_a_rule_changes_labels_but_not_inputs(frame):
    inputs = features.select_features(frame)
    batch = simulation.Simulator(inputs, seed=5).sample(3000)
    before = batch.copy()

    usual = simulation.label(batch, simulation.Rules(), np.random.default_rng(0))
    altered = simulation.label(batch, simulation.Rules(osf_scale=0.7), np.random.default_rng(0))

    assert batch.equals(before)
    assert altered.sum() > usual.sum()
    assert (altered >= usual).all()


def test_tool_wear_failure_probability_is_estimated_from_given_rows(frame):
    frame["twf"] = 0
    worn = frame.index[frame["tool_wear_min"] >= simulation.Rules().twf_wear_min]
    frame.loc[worn[: len(worn) // 10], "twf"] = 1

    assert simulation.estimate_twf_probability(frame) == pytest.approx(0.1, abs=0.01)


def test_simulator_keeps_the_joint_temperature_distribution(frame):
    # In the real file the process-temperature offset is anti-correlated with air
    # temperature, so the two cannot be resampled independently.
    rng = np.random.default_rng(0)
    air = 300 + rng.normal(0, 2, len(frame))
    inputs = features.select_features(frame)
    inputs["air_temperature_k"] = air.round(1)
    inputs["process_temperature_k"] = (
        310 + 0.6 * (air - 300) + rng.normal(0, 0.8, len(frame))
    ).round(1)

    sample = simulation.Simulator(inputs, seed=5).sample(20000)

    for name in ("air_temperature_k", "process_temperature_k"):
        assert sample[name].std() == pytest.approx(inputs[name].std(), rel=0.05)
    assert sample["air_temperature_k"].corr(sample["process_temperature_k"]) == pytest.approx(
        inputs["air_temperature_k"].corr(inputs["process_temperature_k"]), abs=0.03
    )
