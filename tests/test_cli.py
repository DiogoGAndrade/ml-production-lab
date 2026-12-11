import json
import shutil
from pathlib import Path

import pytest

from conftest import make_raw_frame
from ml_production_lab import cli, data, schema
from ml_production_lab.config import Paths
from ml_production_lab.registry import Registry

TRAINING_TOML = """
seed = 3
block_size = 100
folds = 5
bootstrap_resamples = 20
selection_metric = "average_precision"
[costs]
false_negative = 10.0
false_positive = 1.0
[models.dummy]
[models.logistic_regression]
C = 1.0
[models.random_forest]
n_estimators = 10
"""


@pytest.fixture
def root(tmp_path, source, monkeypatch):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "data.toml").write_text(
        f'url = "{source["url"]}"\nsha256 = "{source["sha256"]}"\n', encoding="utf-8"
    )
    (configs / "training.toml").write_text(TRAINING_TOML, encoding="utf-8")
    monkeypatch.setenv("MLPL_ROOT", str(tmp_path))
    return tmp_path


def test_bootstrap_ingests_trains_and_activates_the_first_model(root):
    assert cli.main(["bootstrap"]) == 0

    paths = Paths.from_environment()
    active = Registry(paths.db, paths.models).active()
    assert active is not None
    report = json.loads((paths.reports / "training.json").read_text(encoding="utf-8"))
    assert report["model_id"] == active.model_id
    assert report["data_audit"]["rows"] == 3000
    assert "row_order" in report


def test_retraining_from_the_command_line_does_not_replace_the_active_model(root):
    cli.main(["bootstrap"])
    paths = Paths.from_environment()
    registry = Registry(paths.db, paths.models)
    first = registry.active().model_id

    assert cli.main(["train"]) == 0

    assert registry.active().model_id == first
    assert len(registry.list_models()) == 2


def test_rollback_without_history_fails_with_a_message(root, capsys):
    cli.main(["bootstrap"])

    assert cli.main(["registry", "rollback", "--reason", "test"]) == 1
    assert "no previous model" in capsys.readouterr().err


def test_a_labels_file_without_the_expected_columns_fails_with_a_message(root, capsys, tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("id,outcome\nabc,1\n", encoding="utf-8")

    assert cli.main(["labels", str(path)]) == 1
    assert "prediction_id" in capsys.readouterr().err


def test_monitoring_with_a_missing_label_column_fails_with_a_message(root, capsys, tmp_path):
    path = tmp_path / "batch.csv"
    path.write_text("Type,Torque [Nm]\nL,40\n", encoding="utf-8")

    assert cli.main(["monitor", str(path), "--labels", "outcome"]) == 1
    assert "outcome" in capsys.readouterr().err


def _copy_repository_configs(root):
    repository = Path(__file__).resolve().parents[1] / "configs"
    for name in ("monitoring.toml", "promotion.toml"):
        shutil.copy(repository / name, root / "configs" / name)


def test_retraining_demo_records_decisions_and_restores_the_first_model(root):
    _copy_repository_configs(root)
    cli.main(["bootstrap"])
    paths = Paths.from_environment()
    registry = Registry(paths.db, paths.models)
    first = registry.active().model_id

    assert cli.main(["retrain", "demo"]) == 0

    report = json.loads((paths.reports / "retraining.json").read_text(encoding="utf-8"))
    cases = report["cases"]
    assert set(cases) == {"stable", "covariate_load", "covariate_ambient", "concept_shift"}
    assert report["active_model_before"] == report["active_model_after"] == first
    assert registry.active().model_id == first
    promoted = [c for c in cases.values() if c["decision"]["approved"]]
    events = [e["event"] for e in registry.history()]
    assert events.count("rollback") == len(promoted)
    assert all(c["served_after_promotion"] == c["decision"]["candidate_model_id"] for c in promoted)


def test_retraining_from_a_csv_needs_a_separate_promote_command(root, capsys):
    _copy_repository_configs(root)
    cli.main(["bootstrap"])
    paths = Paths.from_environment()
    registry = Registry(paths.db, paths.models)
    first = registry.active().model_id
    frame = data.canonicalise(make_raw_frame(n=4000, seed=9))
    frame[[*schema.FEATURES, schema.TARGET]].to_csv(root / "new.csv", index=False)
    capsys.readouterr()

    assert cli.main(["retrain", "request", "--reason", "new data arrived"]) == 0
    request_id = json.loads(capsys.readouterr().out)["request_id"]
    assert cli.main(["retrain", "evaluate", request_id, str(root / "new.csv")]) == 0

    assert registry.active().model_id == first


def test_export_builds_the_dashboard_from_recorded_runs(root, capsys):
    _copy_repository_configs(root)
    cli.main(["bootstrap"])

    assert cli.main(["export"]) == 1  # nothing recorded yet
    assert "run `mlpl scenarios`" in capsys.readouterr().err
    assert cli.main(["scenarios", "--repetitions", "2"]) == 0
    assert cli.main(["retrain", "demo"]) == 0
    assert cli.main(["export"]) == 0

    text = (root / "site" / "data" / "dashboard.js").read_text(encoding="utf-8")
    exported = json.loads(text.removeprefix("window.DASHBOARD = ").rstrip().removesuffix(";"))
    assert exported["simulated"] is True
    assert set(exported["scenarios"]["scenarios"]) >= {"stable", "concept_shift"}
    assert exported["retraining"]["cases"]
    assert str(root) not in text
