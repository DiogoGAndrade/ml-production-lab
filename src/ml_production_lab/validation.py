"""Data validation: a strict Pandera contract plus a per-problem quality report."""

import numpy as np
import pandas as pd
import pandera.pandas as pa

from ml_production_lab import schema


class DataValidationError(ValueError):
    """The dataset does not satisfy the data contract."""


def _numeric_column(name: str) -> pa.Column:
    low, high = schema.LIMITS[name]
    return pa.Column(float, pa.Check.in_range(low, high), coerce=True, nullable=False)


DATASET_SCHEMA = pa.DataFrameSchema(
    {
        "type": pa.Column(str, pa.Check.isin(schema.TYPE_CATEGORIES), nullable=False),
        **{name: _numeric_column(name) for name in schema.NUMERIC_FEATURES},
        schema.TARGET: pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
    },
    strict=False,  # identifiers and failure-mode flags are kept for auditing
)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a labelled dataset, reporting every failure at once."""
    try:
        return DATASET_SCHEMA.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases
        lines = sorted(
            {f"{case.column or case.failure_case}: {case.check}" for case in cases.itertuples()}
        )
        raise DataValidationError("; ".join(lines)) from error


def _cell_problems(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Boolean tables (rows x features) of missing, out-of-range and unknown cells."""
    present = [name for name in schema.FEATURES if name in frame.columns]
    missing = frame[present].isna()
    out_of_range = pd.DataFrame(False, index=frame.index, columns=present)
    unknown = pd.DataFrame(False, index=frame.index, columns=present)
    for name in present:
        if name in schema.NUMERIC_FEATURES:
            values = pd.to_numeric(frame[name], errors="coerce").astype(float)
            low, high = schema.LIMITS[name]
            bad = ~np.isfinite(values) | (values < low) | (values > high)
            out_of_range[name] = bad & ~missing[name]
        else:
            unknown[name] = ~frame[name].isin(schema.TYPE_CATEGORIES) & ~missing[name]
    return {"missing": missing, "out_of_range": out_of_range, "unknown_categories": unknown}


def invalid_rows(frame: pd.DataFrame) -> pd.Series:
    """Rows that must not reach the model. A missing column invalidates every row."""
    if any(name not in frame.columns for name in schema.FEATURES):
        return pd.Series(True, index=frame.index)
    tables = _cell_problems(frame)
    mask = pd.Series(False, index=frame.index)
    for table in tables.values():
        mask |= table.any(axis=1)
    return mask


def quality_report(frame: pd.DataFrame) -> dict:
    """Summarise missing values, invalid ranges, unknown categories and schema changes."""
    report: dict = {"rows": len(frame)}
    for problem, table in _cell_problems(frame).items():
        counts = table.sum()
        report[problem] = {name: int(n) for name, n in counts.items() if n}
    known = set(schema.RAW_COLUMN_MAP.values())
    report["missing_columns"] = [c for c in schema.FEATURES if c not in frame.columns]
    report["unexpected_columns"] = sorted(str(c) for c in frame.columns if c not in known)
    report["invalid_rows"] = int(invalid_rows(frame).sum())
    return report
