"""Request and response contracts for API version 1."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ml_production_lab import schema

MAX_BATCH = 1000


def _reading(name: str):
    low, high = schema.LIMITS[name]
    return Field(ge=low, le=high, allow_inf_nan=False)


class Reading(BaseModel):
    """One set of operating conditions. Strict: no strings, nulls or extra fields."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        json_schema_extra={
            "examples": [
                {
                    "type": "L",
                    "air_temperature_k": 300.1,
                    "process_temperature_k": 310.2,
                    "rotational_speed_rpm": 1500,
                    "torque_nm": 40.2,
                    "tool_wear_min": 50,
                }
            ]
        },
    )

    type: Literal["L", "M", "H"]
    air_temperature_k: float = _reading("air_temperature_k")
    process_temperature_k: float = _reading("process_temperature_k")
    rotational_speed_rpm: float = _reading("rotational_speed_rpm")
    torque_nm: float = _reading("torque_nm")
    tool_wear_min: float = _reading("tool_wear_min")


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[Reading] = Field(min_length=1, max_length=MAX_BATCH)


class RangeWarning(BaseModel):
    feature: str
    value: float
    training_range: list[float]
    message: str


class Prediction(BaseModel):
    risk_estimate: float
    classification: Literal["alert", "no_alert"]
    warnings: list[RangeWarning]


class SingleResponse(Prediction):
    request_id: str
    model_version: str
    decision_threshold: float
    note: str


class BatchItem(Prediction):
    index: int


class BatchResponse(BaseModel):
    request_id: str
    model_version: str
    decision_threshold: float
    count: int
    predictions: list[BatchItem]
    note: str
