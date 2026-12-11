import logging
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_production_lab import pipeline, training
from ml_production_lab.api.app import create_app
from ml_production_lab.config import Paths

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
[models.random_forest]
n_estimators = 15
"""

NORMAL = {
    "type": "L",
    "air_temperature_k": 300.1,
    "process_temperature_k": 310.2,
    "rotational_speed_rpm": 1500,
    "torque_nm": 40.2,
    "tool_wear_min": 50,
}


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    from conftest import make_raw_frame, zip_bytes
    from ml_production_lab.data import sha256_bytes

    root = tmp_path_factory.mktemp("api")
    (root / "configs").mkdir()
    payload = zip_bytes(make_raw_frame(n=3000, seed=2))
    (root / "upstream.zip").write_bytes(payload)
    (root / "configs" / "data.toml").write_text(
        f'url = "{(root / "upstream.zip").as_uri()}"\nsha256 = "{sha256_bytes(payload)}"\n',
        encoding="utf-8",
    )
    (root / "configs" / "training.toml").write_text(TRAINING_TOML, encoding="utf-8")
    repository = Paths(Path(__file__).resolve().parents[1])
    shutil.copy(repository.configs / "monitoring.toml", root / "configs" / "monitoring.toml")
    paths = Paths(root)
    pipeline.bootstrap(paths)
    return paths


@pytest.fixture
def client(paths):
    with TestClient(create_app(paths)) as client:
        yield client


def test_health_and_readiness(client):
    assert client.get("/v1/health").json()["status"] == "ok"
    ready = client.get("/v1/ready")
    assert ready.status_code == 200
    assert ready.json()["model_version"].startswith("model-")


def test_without_a_model_the_service_is_alive_but_not_ready(tmp_path):
    with TestClient(create_app(Paths(tmp_path))) as client:
        assert client.get("/v1/health").status_code == 200
        assert client.get("/v1/ready").status_code == 503
        assert client.get("/v1/model").status_code == 503
        assert client.post("/v1/predictions", json=NORMAL).status_code == 503


def test_model_metadata_names_version_threshold_and_features(client, paths):
    body = client.get("/v1/model").json()

    assert body["model_version"] == pipeline.registry_for(paths).active().model_id
    assert 0 < body["decision_threshold"] < 1
    assert body["feature_schema"]["features"][0] == "type"
    assert body["dataset_sha256"]


def test_single_prediction_contract(client, paths):
    response = client.post("/v1/predictions", json=NORMAL)

    body = response.json()
    assert response.status_code == 200
    assert body["request_id"] == response.headers["x-request-id"]
    assert body["classification"] == (
        "alert" if body["risk_estimate"] >= body["decision_threshold"] else "no_alert"
    )
    assert body["warnings"] == []
    registry = pipeline.registry_for(paths)
    artifact = registry.load(registry.active().model_id)
    expected = training.predict(artifact["pipeline"], pd.DataFrame([NORMAL]))[0]
    assert body["risk_estimate"] == pytest.approx(expected)


def test_batch_prediction_keeps_order(client):
    risky = {**NORMAL, "torque_nm": 70, "tool_wear_min": 230}

    body = client.post("/v1/predictions/batch", json={"records": [NORMAL, risky]}).json()

    assert body["count"] == 2
    assert [p["index"] for p in body["predictions"]] == [0, 1]
    assert body["predictions"][1]["risk_estimate"] > body["predictions"][0]["risk_estimate"]


@pytest.mark.parametrize("records", [[], [NORMAL] * 1001])
def test_batch_size_is_bounded(client, records):
    assert client.post("/v1/predictions/batch", json={"records": records}).status_code == 422


def test_out_of_training_range_is_answered_with_a_warning(client):
    body = client.post("/v1/predictions", json={**NORMAL, "torque_nm": 150}).json()

    assert [w["feature"] for w in body["warnings"]] == ["torque_nm"]


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({k: v for k, v in NORMAL.items() if k != "torque_nm"}, "torque_nm"),
        ({**NORMAL, "torque_nm": None}, "torque_nm"),
        ({**NORMAL, "torque_nm": "40"}, "torque_nm"),
        ({**NORMAL, "torque_nm": -3}, "torque_nm"),
        ({**NORMAL, "torque_nm": True}, "torque_nm"),
        ({**NORMAL, "air_temperature_k": 27.0}, "air_temperature_k"),
        ({**NORMAL, "type": "X"}, "type"),
        ({**NORMAL, "hdf": 1}, "hdf"),
        ({**NORMAL, "udi": 7}, "udi"),
    ],
)
def test_invalid_input_is_refused_with_the_field_name(client, payload, field):
    response = client.post("/v1/predictions", json=payload)

    assert response.status_code == 422
    assert field in [error["field"] for error in response.json()["errors"]]


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "1e999"])
def test_non_finite_numbers_are_refused_not_crashed_on(client, raw):
    text = (
        '{"type":"L","air_temperature_k":300,"process_temperature_k":310,'
        f'"rotational_speed_rpm":1500,"torque_nm":{raw},"tool_wear_min":5}}'
    )

    response = client.post(
        "/v1/predictions", content=text, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422


def test_malformed_json_and_oversized_bodies_are_refused(client):
    bad = client.post(
        "/v1/predictions", content="{not json", headers={"content-type": "application/json"}
    )
    huge = client.post(
        "/v1/predictions",
        content=b"x" * (3 * 1024 * 1024),
        headers={"content-type": "application/json"},
    )

    assert bad.status_code == 422
    assert huge.status_code == 413


def test_request_log_is_structured_and_holds_no_readings(client, caplog):
    with caplog.at_level(logging.INFO, logger="mlpl.api"):
        client.post("/v1/predictions", json={**NORMAL, "torque_nm": 43.21})

    messages = [r.getMessage() for r in caplog.records if r.name == "mlpl.api"]
    assert any('"status": 200' in m and '"request_id"' in m for m in messages)
    assert not any("43.21" in m for m in messages)


def test_monitoring_summary_counts_traffic_and_rejections(client):
    before = client.get("/v1/monitoring/summary").json()
    client.post("/v1/predictions", json=NORMAL)
    client.post("/v1/predictions", json={**NORMAL, "type": "X"})

    after = client.get("/v1/monitoring/summary").json()

    assert after["predictions_logged"] == before["predictions_logged"] + 1
    assert after["data_quality"]["rejected_requests"] == (
        before["data_quality"]["rejected_requests"] + 1
    )
    assert after["data_quality"]["rejections_by_kind"]["unknown_category"] >= 1
    assert after["feature_drift"]["status"] == "insufficient_sample"
    assert after["performance"]["status"] == "insufficient_labels"


def test_promotion_is_served_without_a_restart(client, paths):
    registry = pipeline.registry_for(paths)
    previous = registry.active().model_id
    candidate = pipeline.train(paths).model_id

    registry.promote(candidate, reason="test")
    try:
        assert client.post("/v1/predictions", json=NORMAL).json()["model_version"] == candidate
    finally:
        registry.rollback(reason="restore")
    assert client.get("/v1/ready").json()["model_version"] == previous
