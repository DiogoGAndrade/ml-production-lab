"""Reproducible training, validation-only model selection and final evaluation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from ml_production_lab import evaluation, features, schema, splits, tracking
from ml_production_lab.registry import Registry

ESTIMATORS = {
    "dummy": (DummyClassifier, {"strategy": "prior"}),
    "logistic_regression": (LogisticRegression, {}),
    "random_forest": (RandomForestClassifier, {}),
    "hist_gradient_boosting": (HistGradientBoostingClassifier, {}),
}
SEEDED = {"logistic_regression", "random_forest", "hist_gradient_boosting"}
SENSITIVITY_RATIOS = (1.0, 5.0, 10.0, 20.0, 50.0)


@dataclass(frozen=True)
class TrainingResult:
    model_id: str
    run_id: str
    report: dict


def build_model(family: str, params: dict, seed: int) -> Pipeline:
    estimator, defaults = ESTIMATORS[family]
    arguments = {**defaults, **params}
    if family in SEEDED:
        arguments["random_state"] = seed
    return Pipeline(
        [
            ("prepare", features.build_preprocessor(scale=family == "logistic_regression")),
            ("model", estimator(**arguments)),
        ]
    )


def fit(family: str, params: dict, seed: int, rows: pd.DataFrame) -> Pipeline:
    return build_model(family, params, seed).fit(
        features.select_features(rows), rows[schema.TARGET]
    )


def predict(pipeline: Pipeline, rows: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(features.select_features(rows))[:, 1]


def training_ranges(rows: pd.DataFrame) -> dict:
    return {
        name: {
            "min": float(rows[name].min()),
            "max": float(rows[name].max()),
            "p005": float(rows[name].quantile(0.005)),
            "p995": float(rows[name].quantile(0.995)),
        }
        for name in schema.NUMERIC_FEATURES
    }


def make_artifact(
    pipeline: Pipeline,
    family: str,
    threshold: float,
    train: pd.DataFrame,
    reference_probs,
    reference_rows: pd.DataFrame | None = None,
) -> dict:
    """Everything inference and monitoring need, in one hash-checked file.

    ``reference_rows`` describes the conditions drift is measured against; it
    defaults to the training rows.
    """
    reference_rows = train if reference_rows is None else reference_rows
    return {
        "pipeline": pipeline,
        "family": family,
        "threshold": float(threshold),
        "features": list(schema.FEATURES),
        "training_ranges": training_ranges(train),
        "reference": {
            # Training inputs describe the feature reference; predictions on data the
            # model never fitted describe the prediction reference.
            "features": features.select_features(reference_rows).reset_index(drop=True),
            "probabilities": np.asarray(reference_probs, dtype=float),
        },
    }


def feature_schema() -> dict:
    return {
        "features": list(schema.FEATURES),
        "categorical": {"type": schema.TYPE_CATEGORIES},
        "numeric_limits": {k: list(v) for k, v in schema.LIMITS.items()},
        "excluded": sorted(schema.FORBIDDEN_FEATURES),
    }


def _partition_summary(frame: pd.DataFrame, split: splits.Split, name: str) -> dict:
    index = split.indices[name]
    positives = int(frame[schema.TARGET].to_numpy()[index].sum())
    return {
        "rows": len(index),
        "positives": positives,
        "prevalence": positives / len(index),
        "blocks": len(np.unique(split.blocks[index])),
    }


def run_training(
    frame: pd.DataFrame,
    config: dict,
    registry: Registry,
    dataset_sha256: str,
    repo_root: Path,
    split: splits.Split | None = None,
) -> TrainingResult:
    """Fit candidates on train, choose on validation, then score the locked test set."""
    seed = config["seed"]
    costs = config["costs"]
    split = split or splits.blocked_split(frame, config["block_size"], config["folds"], seed)
    train = frame.iloc[split.indices["train"]]
    validation = frame.iloc[split.indices["validation"]]

    # --- Selection: training and validation rows only. ---
    pipelines, candidates, validation_probs = {}, {}, {}
    for family, params in config["models"].items():
        pipelines[family] = fit(family, params, seed, train)
        probs = predict(pipelines[family], validation)
        validation_probs[family] = probs
        choice = evaluation.select_threshold(
            validation[schema.TARGET], probs, costs["false_negative"], costs["false_positive"]
        )
        candidates[family] = {
            "hyperparameters": params,
            "threshold": choice.threshold,
            "validation": evaluation.evaluate(validation[schema.TARGET], probs, choice.threshold),
        }
    metric = config["selection_metric"]
    selected = max(candidates, key=lambda name: candidates[name]["validation"][metric])
    threshold = candidates[selected]["threshold"]
    sensitivity = []
    for ratio in SENSITIVITY_RATIOS:
        choice = evaluation.select_threshold(
            validation[schema.TARGET], validation_probs[selected], ratio, 1.0
        )
        scored = evaluation.evaluate(
            validation[schema.TARGET], validation_probs[selected], choice.threshold
        )
        sensitivity.append(
            {
                "cost_ratio_fn_to_fp": ratio,
                "threshold": choice.threshold,
                "precision": scored["precision"],
                "recall": scored["recall"],
                "alert_rate": scored["alert_rate"],
            }
        )

    # --- Final evaluation: everything above is frozen before test labels are read. ---
    test = frame.iloc[split.indices["test"]]
    test_probs = {name: predict(pipelines[name], test) for name in pipelines}
    test_scores = {
        name: evaluation.evaluate(
            test[schema.TARGET], test_probs[name], candidates[name]["threshold"]
        )
        for name in pipelines
    }
    intervals = {
        name: evaluation.block_bootstrap_interval(
            test[schema.TARGET],
            test_probs[selected],
            split.blocks[split.indices["test"]],
            metric=name,
            threshold=threshold,
            resamples=config["bootstrap_resamples"],
            seed=seed,
        )
        for name in ("average_precision", "roc_auc", "precision", "recall", "f1", "brier")
    }

    report = {
        "dataset_sha256": dataset_sha256,
        "protocol": {
            "split": "stratified grouped folds over contiguous row blocks (not temporal)",
            "seed": seed,
            "block_size": config["block_size"],
            "folds": config["folds"],
            "selection_metric": metric,
            "selection_data": "validation",
            "costs": costs,
        },
        "split": {name: _partition_summary(frame, split, name) for name in split.indices},
        "candidates": candidates,
        "selected": selected,
        "threshold": threshold,
        "threshold_sensitivity": sensitivity,
        "test": test_scores,
        "test_intervals_95": intervals,
        "calibration": {
            part: {
                "table": evaluation.calibration_table(rows[schema.TARGET], probs),
                "expected_calibration_error": evaluation.expected_calibration_error(
                    rows[schema.TARGET], probs
                ),
            }
            for part, rows, probs in (
                ("validation", validation, validation_probs[selected]),
                ("test", test, test_probs[selected]),
            )
        },
    }

    artifact = make_artifact(
        pipelines[selected], selected, threshold, train, validation_probs[selected]
    )
    run_id = tracking.new_run_id()
    metadata = {
        "family": selected,
        "threshold": threshold,
        "run_id": run_id,
        "dataset_sha256": dataset_sha256,
        "feature_schema": feature_schema(),
        "training_rows": len(train),
        "validation_metrics": candidates[selected]["validation"],
        "test_metrics": test_scores[selected],
        "intended_use": "Demonstration on synthetic data. Not validated on real machines.",
    }
    model_id = registry.register(artifact, metadata, run_id)
    tracking.log_run(
        registry.db_path,
        {
            "dataset_sha256": dataset_sha256,
            "code_version": tracking.code_version(repo_root),
            "hyperparameters": {"family": selected, **config["models"][selected], "seed": seed},
            "metrics": {
                "validation": candidates[selected]["validation"],
                "test": test_scores[selected],
            },
            "threshold": threshold,
            "feature_schema": feature_schema(),
            "artifact_sha256": registry.get(model_id).artifact_sha256,
            "dependency_versions": tracking.dependency_versions(),
            "model_id": model_id,
            "kind": "training",
        },
        run_id=run_id,
    )
    report["model_id"], report["run_id"] = model_id, run_id
    return TrainingResult(model_id, run_id, report)


def row_order_investigation(
    frame: pd.DataFrame, split: splits.Split, config: dict, family: str
) -> dict:
    """Compare validation schemes on development rows to see what row order does."""
    seed = config["seed"]
    dev_index = np.sort(np.concatenate([split.indices["train"], split.indices["validation"]]))
    dev = frame.iloc[dev_index]
    target = dev[schema.TARGET].to_numpy()
    segments = dev_index * 5 // len(frame)
    schemes = {
        "random_rows": StratifiedKFold(5, shuffle=True, random_state=seed).split(dev, target),
        "blocked": StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
            dev, target, groups=split.blocks[dev_index]
        ),
        "contiguous_segments": GroupKFold(5).split(dev, target, groups=segments),
    }
    results = {}
    for name, folds in schemes.items():
        scores, pooled = [], np.zeros(len(dev))
        for fit_rows, held_rows in folds:
            model = fit(family, config["models"][family], seed, dev.iloc[fit_rows])
            pooled[held_rows] = predict(model, dev.iloc[held_rows])
            if target[held_rows].sum():
                scores.append(float(average_precision_score(target[held_rows], pooled[held_rows])))
        results[name] = {
            "pooled_average_precision": float(average_precision_score(target, pooled)),
            "fold_min": min(scores),
            "fold_max": max(scores),
        }
    return {"family": family, "rows": len(dev), "cross_validation": results}
