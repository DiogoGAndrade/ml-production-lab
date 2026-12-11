import sqlite3
from pathlib import Path

import pytest

from ml_production_lab import tracking
from ml_production_lab.registry import ArtifactIntegrityError, Registry, RegistryError


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "mlpl.db", tmp_path / "models")


def _register(registry, tag):
    return registry.register({"tag": tag}, metadata={"tag": tag}, run_id=f"run-{tag}")


def test_new_model_is_a_candidate_and_nothing_is_active(registry):
    model_id = _register(registry, "a")

    assert registry.get(model_id).status == "candidate"
    assert registry.active() is None


def test_promotion_archives_the_previous_model(registry):
    first, second = _register(registry, "a"), _register(registry, "b")

    registry.promote(first, reason="initial")
    registry.promote(second, reason="better")

    assert registry.active().model_id == second
    assert registry.get(first).status == "archived"
    assert [m.status for m in registry.list_models()].count("active") == 1


def test_database_refuses_a_second_active_model(registry, tmp_path):
    first, second = _register(registry, "a"), _register(registry, "b")
    registry.promote(first, reason="initial")

    with pytest.raises(sqlite3.IntegrityError), sqlite3.connect(tmp_path / "mlpl.db") as db:
        db.execute("UPDATE models SET status='active' WHERE model_id=?", (second,))


def test_rejected_candidate_cannot_be_promoted(registry):
    model_id = _register(registry, "a")
    registry.reject(model_id, reason="worse")

    with pytest.raises(RegistryError, match="rejected"):
        registry.promote(model_id, reason="changed my mind")


def test_rollback_walks_back_through_promotions(registry):
    a, b, c = (_register(registry, tag) for tag in "abc")
    for model_id in (a, b, c):
        registry.promote(model_id, reason="next")

    assert registry.rollback(reason="c misbehaves").model_id == b
    assert registry.rollback(reason="b too").model_id == a
    with pytest.raises(RegistryError, match="no previous"):
        registry.rollback(reason="nothing left")


def test_history_records_promotions_and_rollbacks(registry):
    a, b = _register(registry, "a"), _register(registry, "b")
    registry.promote(a, reason="initial")
    registry.promote(b, reason="better")
    registry.rollback(reason="incident 12")

    events = [(e["event"], e["model_id"], e["previous_model_id"]) for e in registry.history()]

    assert events == [
        ("register", a, None),
        ("register", b, None),
        ("promote", a, None),
        ("promote", b, a),
        ("rollback", a, b),
    ]
    assert registry.history()[-1]["reason"] == "incident 12"


def test_load_returns_the_registered_object(registry):
    model_id = _register(registry, "a")

    assert registry.load(model_id) == {"tag": "a"}


def test_load_deserialises_the_bytes_that_were_hashed(registry, monkeypatch):
    """A file read twice (hash, then load) could be swapped in between the two reads."""
    import joblib

    model_id = _register(registry, "a")
    sources = []
    real_load = joblib.load
    monkeypatch.setattr(
        "ml_production_lab.registry.joblib.load",
        lambda source: sources.append(source) or real_load(source),
    )

    assert registry.load(model_id) == {"tag": "a"}
    assert not isinstance(sources[0], str | Path)


def test_tampered_artifact_is_never_deserialised(registry):
    model_id = _register(registry, "a")
    registry.artifact_path(model_id).write_bytes(b"not the registered bytes")

    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        registry.load(model_id)


def test_artifact_path_outside_the_model_folder_is_refused(registry, tmp_path):
    model_id = _register(registry, "a")
    with sqlite3.connect(tmp_path / "mlpl.db") as db:
        db.execute("UPDATE models SET artifact_relpath='../../elsewhere.joblib'")

    with pytest.raises(ArtifactIntegrityError, match="outside"):
        registry.load(model_id)


def test_run_roundtrip_keeps_every_required_field(tmp_path):
    record = {field: f"value-{field}" for field in tracking.REQUIRED_FIELDS}

    run_id = tracking.log_run(tmp_path / "mlpl.db", record)

    assert tracking.get_run(tmp_path / "mlpl.db", run_id)["record"] == record


def test_incomplete_run_is_refused(tmp_path):
    with pytest.raises(ValueError, match="dataset_sha256"):
        tracking.log_run(tmp_path / "mlpl.db", {"hyperparameters": {}})


def test_dependency_versions_name_the_ml_stack():
    versions = tracking.dependency_versions()

    assert {"python", "numpy", "scikit-learn", "joblib"} <= set(versions)
