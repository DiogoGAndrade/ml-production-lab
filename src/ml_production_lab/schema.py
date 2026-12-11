"""Single source of truth for column names, feature roles and physical limits."""

RAW_COLUMN_MAP = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

TARGET = "machine_failure"
ID_COLUMNS = ["udi", "product_id"]
FAILURE_MODES = ["twf", "hdf", "pwf", "osf", "rnf"]  # derived from the outcome
FORBIDDEN_FEATURES = frozenset([*ID_COLUMNS, *FAILURE_MODES, TARGET])

CATEGORICAL_FEATURES = ["type"]
NUMERIC_FEATURES = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TYPE_CATEGORIES = ["L", "M", "H"]

# Physical plausibility limits (inclusive), deliberately wider than the training data.
# Values inside the limits but outside the training range raise an
# out-of-distribution warning instead of being rejected.
LIMITS: dict[str, tuple[float, float]] = {
    "air_temperature_k": (250.0, 350.0),
    "process_temperature_k": (250.0, 370.0),
    "rotational_speed_rpm": (1.0, 10000.0),
    "torque_nm": (0.0, 200.0),
    "tool_wear_min": (0.0, 1000.0),
}
