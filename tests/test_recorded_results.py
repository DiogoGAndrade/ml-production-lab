"""The numbers written in the documentation must be the numbers in the recorded results."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"


def _load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _table_rows(text: str, header: str) -> dict[str, list[str]]:
    """Rows of the markdown table whose header row starts with `header`, by first cell."""
    rows: dict[str, list[str]] = {}
    inside = False
    for line in text.splitlines():
        if line.startswith(f"| {header}"):
            inside = True
        elif inside and not line.startswith("|"):
            break
        elif inside and not line.startswith("| ---"):
            cells = [cell.strip().replace("*", "") for cell in line.strip("|").split("|")]
            rows[cells[0]] = cells
    assert rows, header
    return rows


def test_dataset_facts_in_the_readme_match_the_audit():
    training = _load("training")
    manifest = _load("dataset_manifest")

    assert manifest["rows"] == 10000
    assert training["data_audit"]["failures"] == 339
    assert training["split"]["test"]["rows"] == 2000
    assert training["split"]["test"]["positives"] == 60
    assert manifest["archive_sha256"] == training["dataset_sha256"]
    assert training["dataset_sha256"] in _text("docs/data_provenance.md")
    assert manifest["csv_member_sha256"] in _text("docs/data_provenance.md")


def test_readme_model_table_matches_the_test_metrics():
    training = _load("training")
    readme = _text("README.md")
    names = {
        "Prevalence only": "dummy",
        "Logistic regression": "logistic_regression",
        "Random forest": "random_forest",
        "Gradient boosting": "hist_gradient_boosting",
    }
    rows = _table_rows(readme, "Model")

    for label, family in names.items():
        score = training["test"][family]
        cells = rows[label]
        assert cells[1] == f"{score['average_precision']:.3f}", label
        assert cells[2] == f"{score['roc_auc']:.3f}", label
        assert cells[3] == f"{score['precision']:.2f}", label
        assert cells[4] == f"{score['recall']:.2f}", label
        assert cells[5] == f"{score['f1']:.2f}", label
        assert cells[6] == f"{score['brier']:.4f}", label
    assert training["selected"] == "hist_gradient_boosting"
    assert f"threshold {training['threshold']:.3f}" in readme
    matrix = training["test"]["hist_gradient_boosting"]["confusion_matrix"]
    expected = (
        f"{matrix['tn']} true negatives, {matrix['fp']} false alarms, "
        f"{matrix['fn']} missed failures, {matrix['tp']} caught"
    )
    assert expected in _flat(readme)
    intervals = training["test_intervals_95"]
    for key, label in (
        ("average_precision", "PR AUC"),
        ("precision", "precision"),
        ("recall", "recall"),
    ):
        low, high = intervals[key]
        assert f"{label} {low:.2f} to {high:.2f}" in _flat(readme), label


def test_readme_latency_table_matches_the_recorded_load_test():
    load = _load("load-test")["scenarios"]
    rows = _table_rows(_text("README.md"), "Load | p50")
    single, many, batch = (
        load["single, 1 client"],
        load["single, 16 clients"],
        load["batch of 100, 1 client"],
    )

    cells = rows["Single, 1 client"]
    assert cells[1:] == [
        f"{single['latency_ms']['p50']:.1f} ms",
        f"{single['latency_ms']['p95']:.1f} ms",
        f"{single['latency_ms']['p99']:.1f} ms",
        f"{single['requests_per_second']:.0f} requests/s",
    ]
    cells = rows["Single, 16 clients"]
    assert cells[1:] == [
        f"{many['latency_ms']['p50']:.0f} ms",
        f"{many['latency_ms']['p95']:.0f} ms",
        f"{many['latency_ms']['p99']:.0f} ms",
        f"{many['requests_per_second']:.0f} requests/s",
    ]
    cells = rows["Batch of 100, 1 client"]
    assert cells[1:] == [
        f"{batch['latency_ms']['p50']:.1f} ms",
        f"{batch['latency_ms']['p95']:.1f} ms",
        f"{batch['latency_ms']['p99']:.1f} ms",
        f"{batch['rows_per_second']:,.0f} rows/s",
    ]
    assert all(s["errors"] == 0 for s in load.values())


def test_monitoring_scenario_table_matches_the_recorded_scenarios():
    scenarios = _load("scenarios")["scenarios"]
    rows = _table_rows(_text("docs/monitoring.md"), "Scenario | What changes")
    monitors = ("data_quality", "feature_drift", "prediction_drift", "performance")

    for name, scenario in scenarios.items():
        cells = rows[name]
        for monitor, cell in zip(monitors, cells[2:6], strict=True):
            assert cell == f"{round(100 * scenario['alert_rate'][monitor])}%", (name, monitor)
        observed = scenario["mean_observed"]
        if observed["recall"] is None:
            assert cells[6:] == ["not scored", "not scored"], name
        else:
            assert cells[6:] == [f"{observed['recall']:.2f}", f"{observed['precision']:.2f}"], name


def test_monitoring_delayed_label_text_matches_the_recorded_replay():
    delayed = _load("scenarios")["delayed_labels"]
    text = _flat(_text("docs/monitoring.md"))

    assert f"Rules change at step {delayed['shift_starts_at_step']}" in text
    assert (
        f"first performance alert is at **step {delayed['first_performance_alert_step']}**" in text
    )
    assert "Failures are confirmed one step after scoring, healthy runs three steps after" in text
    assert delayed["failure_label_delay_steps"] == 1
    assert delayed["healthy_label_delay_steps"] == 3


def test_monitoring_retraining_table_matches_the_recorded_decisions():
    recorded = _load("retraining")
    rows = _table_rows(_text("docs/monitoring.md"), "Case")

    for name, case in recorded["cases"].items():
        decision = case["decision"]
        cells = rows[name]
        assert cells[1] == ("approved" if decision["approved"] else "rejected"), name
        holdout, reference = decision["holdout"], decision["reference_validation"]
        pair = lambda part, key, digits: (  # noqa: E731
            f"{part['incumbent'][key]:.{digits}f} → {part['candidate'][key]:.{digits}f}"
        )
        assert cells[2] == pair(holdout, "average_precision", 3), name
        assert cells[3] == pair(reference, "average_precision", 3), name
        assert cells[4] == pair(reference, "recall", 3), name
        assert cells[5] == pair(reference, "cost_per_1000", 1), name
        failed = [c for c, r in decision["checks"].items() if not r["passed"]]
        assert cells[6] == (
            ", ".join(c.replace("_", " ").replace("average precision", "PR AUC") for c in failed)
            or "none"
        ), name
    assert recorded["active_model_before"] == recorded["active_model_after"]


def test_first_demonstration_is_kept_and_differs_only_in_its_decisions():
    first, now = _load("retraining_initial_criteria"), _load("retraining")

    assert "note" in first
    assert [c["decision"]["approved"] for c in first["cases"].values()] == [True, True, True, False]
    assert "max_reference_recall_loss" not in first["criteria"]
    assert "max_reference_recall_loss" in now["criteria"]
    assert list(first["cases"]) == list(now["cases"])


@pytest.mark.parametrize("name", ["training", "scenarios", "retraining", "load-test"])
def test_recorded_results_hold_no_local_paths_or_addresses(name):
    text = (RESULTS / f"{name}.json").read_text(encoding="utf-8")

    assert not re.search(r"[A-Za-z]:[\\/]", text)
    assert "/home/" not in text
    assert "@" not in text
