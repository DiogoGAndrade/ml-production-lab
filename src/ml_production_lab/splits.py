"""Deterministic blocked splitting and row-order diagnostics.

Row order has no verified time meaning, so nothing here is a temporal holdout.
Contiguous blocks are kept together because neighbouring rows are strongly
correlated (the generator drew temperatures as random walks).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ml_production_lab import schema


@dataclass(frozen=True)
class Split:
    indices: dict[str, np.ndarray]  # train / validation / test -> row positions
    blocks: np.ndarray  # block id of every row


def block_ids(rows: int, block_size: int) -> np.ndarray:
    return np.arange(rows) // block_size


def blocked_split(frame: pd.DataFrame, block_size: int, n_folds: int, seed: int) -> Split:
    """Fold 0 is the locked test set, fold 1 validation, the rest training."""
    blocks = block_ids(len(frame), block_size)
    target = frame[schema.TARGET].to_numpy()
    folder = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [held for _, held in folder.split(frame, target, groups=blocks)]
    return Split(
        indices={
            "test": np.sort(folds[0]),
            "validation": np.sort(folds[1]),
            "train": np.sort(np.concatenate(folds[2:])),
        },
        blocks=blocks,
    )


def autocorrelation(frame: pd.DataFrame, lags: tuple[int, ...] = (1, 10, 100, 500)) -> dict:
    """Row-order autocorrelation of numeric features and the target."""
    columns = [*schema.NUMERIC_FEATURES, schema.TARGET]
    return {
        column: {str(lag): round(float(frame[column].autocorr(lag)), 3) for lag in lags}
        for column in columns
        if len(frame) > max(lags)
    }
