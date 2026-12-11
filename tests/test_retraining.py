import numpy as np
import pytest

from ml_production_lab import data, evaluation, schema, simulation, splits, tracking, training
from ml_production_lab.registry import Registry
from ml_production_lab.retraining import RetrainingError, RetrainingWorkflow

TRAINING = {
    "seed": 3,
    "block_size": 100,
    "folds": 5,
    "bootstrap_resamples": 20,
    "selection_metric": "average_precision",
    "costs": {"false_negative": 10.0, "false_positive": 1.0},
    "models": {"dummy": {}, "random_forest": {"n_estimators": 40, "min_samples_leaf": 3}},
}
PROMOTION = {
    "holdout_fraction": 0.4,
    "validation_fraction": 0.2,
    "block_size": 50,
    "bootstrap_resamples": 100,
    "max_invalid_share": 0.01,
    "criteria": {
        "min_holdout_failures": 30,
        "min_average_precision_gain": 0.05,
        "gain_interval_must_exclude_zero": True,
        "max_cost_increase": 0.0,
        "max_recall_loss": 0.02,
        "max_reference_average_precision_loss": 0.5,
        # Loose here so that the tests of the decision flow do not depend on them;
        # the guards themselves are tested with fixed numbers below.
        "max_reference_recall_loss": 1.0,
        "max_reference_cost_increase": 1e9,
    },
}
STRICT = {
    **PROMOTION["criteria"],
    "max_reference_recall_loss": 0.05,
    "max_reference_cost_increase": 10.0,
}
SHIFTED = simulation.Rules(
    hdf_max_temperature_difference_k=10.0, osf_scale=0.6, twf_probability=0.0
)
UNSHIFTED = simulation.Rules(twf_probability=0.0)


@pytest.fixture(scope="module")
def base():
    from conftest import make_raw_frame

    frame = data.canonicalise(make_raw_frame(n=6000, seed=8))
    split = splits.blocked_split(frame, 100, 5, 3)
    return frame, frame.iloc[split.indices["train"]], frame.iloc[split.indices["validation"]]


@pytest.fixture
def workflow(base, tmp_path):
    frame, train, validation = base
    registry = Registry(tmp_path / "mlpl.db", tmp_path / "models")
    result = training.run_training(
        frame, TRAINING, registry=registry, dataset_sha256="base", repo_root=tmp_path
    )
    registry.promote(result.model_id, reason="initial")
    return RetrainingWorkflow(
        registry,
        base_train=train,
        base_validation=validation,
        base_sha256="base",
        training_config=TRAINING,
        promotion_config=PROMOTION,
        repo_root=tmp_path,
    )


def _labelled(base, rules, n=8000, seed=21):
    rows = simulation.Simulator(base[1], seed=seed).sample(n)
    rows[schema.TARGET] = simulation.label(rows, rules, np.random.default_rng(seed))
    return rows


def _run(workflow, base, rules, **options):
    request_id = workflow.request(reason="test", trigger={"alerts": ["performance"]})
    return request_id, workflow.evaluate(request_id, _labelled(base, rules, **options))


def test_a_request_changes_nothing_but_the_request_list(workflow):
    active = workflow.registry.active().model_id

    request_id = workflow.request(reason="drift alert", trigger={"alerts": ["feature_drift"]})

    assert workflow.registry.active().model_id == active
    assert len(workflow.registry.list_models()) == 1
    assert workflow.get(request_id)["status"] == "open"


def test_better_candidate_is_approved_but_not_activated(workflow, base):
    incumbent = workflow.registry.active().model_id

    request_id, decision = _run(workflow, base, SHIFTED)

    assert decision["approved"], decision["checks"]
    assert workflow.get(request_id)["status"] == "approved"
    assert workflow.registry.active().model_id == incumbent
    assert workflow.registry.get(decision["candidate_model_id"]).status == "candidate"


def test_candidate_without_a_real_gain_is_rejected(workflow, base):
    incumbent = workflow.registry.active().model_id

    request_id, decision = _run(workflow, base, UNSHIFTED)

    assert not decision["approved"]
    assert not decision["checks"]["average_precision_gain"]["passed"]
    assert workflow.registry.get(decision["candidate_model_id"]).status == "rejected"
    assert workflow.registry.active().model_id == incumbent
    with pytest.raises(RetrainingError, match="rejected"):
        workflow.promote(request_id)


def test_too_few_labelled_failures_cannot_approve_anything(workflow, base):
    _, decision = _run(workflow, base, SHIFTED, n=150)

    assert not decision["approved"]
    assert not decision["checks"]["holdout_failures"]["passed"]


def test_promotion_then_rollback(workflow, base):
    incumbent = workflow.registry.active().model_id
    request_id, decision = _run(workflow, base, SHIFTED)

    workflow.promote(request_id)

    assert workflow.registry.active().model_id == decision["candidate_model_id"]
    with pytest.raises(RetrainingError, match="promoted"):
        workflow.promote(request_id)
    workflow.registry.rollback(reason="demo")
    assert workflow.registry.active().model_id == incumbent


def test_promotion_interrupted_after_the_registry_switch_can_be_completed(workflow, base):
    request_id, decision = _run(workflow, base, SHIFTED)
    candidate = decision["candidate_model_id"]
    # The registry switched, then the process stopped before the request row was updated.
    workflow.registry.promote(candidate, reason="simulated interruption")
    assert workflow.get(request_id)["status"] == "approved"

    assert workflow.promote(request_id) == candidate

    assert workflow.get(request_id)["status"] == "promoted"
    assert workflow.registry.active().model_id == candidate
    promotions = [e for e in workflow.registry.history() if e["event"] == "promote"]
    assert [e["model_id"] for e in promotions].count(candidate) == 1


def test_labelled_rows_without_the_outcome_column_are_refused_clearly(workflow, base):
    rows = _labelled(base, SHIFTED, n=1000).drop(columns=[schema.TARGET])
    request_id = workflow.request(reason="test", trigger={})

    with pytest.raises(RetrainingError, match=schema.TARGET):
        workflow.evaluate(request_id, rows)

    assert workflow.get(request_id)["status"] == "open"


def test_a_decision_against_a_replaced_incumbent_is_stale(workflow, base):
    first, _ = _run(workflow, base, SHIFTED)
    second, _ = _run(workflow, base, SHIFTED, seed=22)
    workflow.promote(first)

    with pytest.raises(RetrainingError, match="incumbent changed"):
        workflow.promote(second)


def test_corrupted_batches_are_not_trained_on(workflow, base):
    rows = _labelled(base, SHIFTED, n=1000)
    rows.loc[:99, "torque_nm"] = np.nan
    request_id = workflow.request(reason="test", trigger={})

    with pytest.raises(RetrainingError, match="data quality"):
        workflow.evaluate(request_id, rows)

    assert workflow.get(request_id)["status"] == "open"


def test_holdout_rows_are_never_used_for_fitting(workflow, base):
    parts = workflow.partition(_labelled(base, SHIFTED, n=2000))

    assert set(parts) == {"train", "validation", "holdout"}
    assert not set(parts["holdout"].index) & set(parts["train"].index)
    assert not set(parts["holdout"].index) & set(parts["validation"].index)
    assert sum(len(p) for p in parts.values()) == 2000


def test_decision_is_reproducible_and_tracked(workflow, base):
    _, first = _run(workflow, base, SHIFTED)
    _, second = _run(workflow, base, SHIFTED)

    assert first["holdout"] == second["holdout"]
    record = tracking.get_run(workflow.registry.db_path, first["run_id"])["record"]
    assert record["kind"] == "retraining"
    assert record["dataset_sha256"] != "base"


def _guards(workflow, *, recall_loss=0.0, cost_increase=0.0):
    """Run the checks with a candidate that is better on new data, and worse on old as given."""
    workflow.promotion_config = {**PROMOTION, "criteria": STRICT}
    rng = np.random.default_rng(0)
    holdout = _labelled_frame(rng)
    probabilities = rng.random(len(holdout))
    incumbent = {"positives": 100, "average_precision": 0.6, "cost_per_1000": 100.0, "recall": 0.8}
    candidate = {**incumbent, "average_precision": 0.9, "cost_per_1000": 90.0}
    reference = {"average_precision": 0.7, "recall": 0.8, "cost_per_1000": 70.0}
    reference_candidate = {
        "average_precision": 0.7,
        "recall": 0.8 - recall_loss,
        "cost_per_1000": 70.0 + cost_increase,
    }
    return workflow._checks(
        incumbent, candidate, reference, reference_candidate, holdout, probabilities, probabilities
    )


def _labelled_frame(rng):
    import pandas as pd

    return pd.DataFrame({schema.TARGET: (rng.random(400) < 0.2).astype(int)})


def test_decisions_always_report_the_guards_on_original_data(workflow, base):
    _, decision = _run(workflow, base, SHIFTED)

    assert {"reference_recall", "reference_cost"} <= set(decision["checks"])


@pytest.mark.parametrize(("loss", "passes"), [(0.04, True), (0.049, True), (0.108, False)])
def test_recall_lost_on_original_data_beyond_the_tolerance_blocks_approval(workflow, loss, passes):
    checks = _guards(workflow, recall_loss=loss)

    assert checks["reference_recall"]["passed"] is passes
    assert checks["reference_cost"]["passed"]


@pytest.mark.parametrize(("extra", "passes"), [(-4.0, True), (10.0, True), (21.5, False)])
def test_cost_added_on_original_data_beyond_the_tolerance_blocks_approval(workflow, extra, passes):
    checks = _guards(workflow, cost_increase=extra)

    assert checks["reference_cost"]["passed"] is passes
    assert checks["reference_recall"]["passed"]


def test_paired_bootstrap_separates_a_better_ranking_from_a_worse_one():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    worse = rng.random(2000)
    better = np.clip(y * 0.5 + rng.random(2000) * 0.6, 0, 1)
    blocks = np.arange(2000) // 50

    low, high = evaluation.paired_gain_interval(y, worse, better, blocks, resamples=200, seed=1)
    same = evaluation.paired_gain_interval(y, better, better, blocks, resamples=50, seed=1)

    assert 0 < low <= high
    assert same == (0.0, 0.0)
