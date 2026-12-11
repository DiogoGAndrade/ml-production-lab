import numpy as np
import pytest

from ml_production_lab import data, schema, validation


def test_ingest_verifies_and_writes_canonical_csv(tmp_path, source):
    result = data.ingest(tmp_path / "data", url=source["url"], sha256=source["sha256"])

    assert result.downloaded
    assert result.sha256 == source["sha256"]
    frame = data.load_processed(result.csv_path)
    assert result.rows == len(frame) == 3000
    assert set(schema.FEATURES) | {schema.TARGET} <= set(frame.columns)


def test_ingest_is_idempotent(tmp_path, source):
    first = data.ingest(tmp_path / "data", url=source["url"], sha256=source["sha256"])
    stamp = first.csv_path.stat().st_mtime_ns
    source["path"].unlink()  # a second run must not need the upstream at all

    second = data.ingest(tmp_path / "data", url=source["url"], sha256=source["sha256"])

    assert not second.downloaded
    assert second.csv_path.stat().st_mtime_ns == stamp


def test_ingest_refuses_wrong_fingerprint(tmp_path, source):
    with pytest.raises(data.IntegrityError):
        data.ingest(tmp_path / "data", url=source["url"], sha256="0" * 64)

    assert not list((tmp_path / "data").rglob("*.csv"))
    assert not list((tmp_path / "data").rglob("*.zip"))


def test_valid_dataset_passes(raw_frame):
    validation.validate_dataset(data.canonicalise(raw_frame))


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("torque_nm", -1.0),
        ("air_temperature_k", 27.0),
        ("rotational_speed_rpm", 0),
        ("type", "X"),
        ("machine_failure", 2),
        ("tool_wear_min", np.nan),
    ],
)
def test_invalid_values_are_rejected(raw_frame, column, value):
    frame = data.canonicalise(raw_frame)
    frame[column] = frame[column].astype(object if isinstance(value, str) else float)
    frame.loc[0, column] = value

    with pytest.raises(validation.DataValidationError, match=column):
        validation.validate_dataset(frame)


def test_schema_change_is_rejected(raw_frame):
    frame = data.canonicalise(raw_frame).drop(columns=["torque_nm"])

    with pytest.raises(validation.DataValidationError, match="torque_nm"):
        validation.validate_dataset(frame)


def test_quality_report_counts_each_problem(raw_frame):
    frame = data.canonicalise(raw_frame).head(100)[schema.FEATURES].copy()
    frame.loc[0, "torque_nm"] = np.nan
    frame.loc[1, "air_temperature_k"] = 30.0
    frame.loc[2, "type"] = "X"
    frame = frame.rename(columns={"tool_wear_min": "wear"})

    report = validation.quality_report(frame)

    assert report["rows"] == 100
    assert report["missing"] == {"torque_nm": 1}
    assert report["out_of_range"] == {"air_temperature_k": 1}
    assert report["unknown_categories"] == {"type": 1}
    assert report["missing_columns"] == ["tool_wear_min"]
    assert report["unexpected_columns"] == ["wear"]


def test_quality_report_flags_invalid_rows(raw_frame):
    frame = data.canonicalise(raw_frame).head(10)[schema.FEATURES].copy()
    frame.loc[3, "torque_nm"] = -5.0

    mask = validation.invalid_rows(frame)

    assert mask.tolist() == [i == 3 for i in range(10)]


def test_text_in_numeric_column_is_invalid(raw_frame):
    frame = data.canonicalise(raw_frame).head(5)[schema.FEATURES].copy()
    frame["torque_nm"] = frame["torque_nm"].astype(object)
    frame.loc[0, "torque_nm"] = "forty"

    assert validation.invalid_rows(frame).tolist()[0]
