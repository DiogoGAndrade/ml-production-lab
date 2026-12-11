"""Export recorded runs for the static dashboard.

The dashboard is a replay: no server stands behind it. The one thing computed
live in the browser is inference with a copy of the model's trees, which a test
checks against scikit-learn.
"""

import json

import numpy as np
import pandas as pd

from ml_production_lab import pipeline, schema, training
from ml_production_lab.config import Paths
from ml_production_lab.db import now


class ExportError(RuntimeError):
    """The recorded reports are missing or describe different models."""


def browser_model(artifact: dict) -> dict | None:
    """Trees of a gradient boosting model as plain lists; None for other families.

    Reads private scikit-learn attributes. The parity test and the pinned
    version are what make that safe.
    """
    if artifact["family"] != "hist_gradient_boosting":
        return None
    model = artifact["pipeline"].named_steps["model"]
    trees = []
    for (predictor,) in model._predictors:
        nodes = []
        for node in predictor.nodes:
            if node["is_leaf"]:
                nodes.append([float(node["value"])])
            else:
                threshold = float(min(node["num_threshold"], np.finfo(float).max))
                nodes.append(
                    [int(node["feature_idx"]), threshold, int(node["left"]), int(node["right"])]
                )
        trees.append(nodes)
    return {
        "threshold": artifact["threshold"],
        "baseline": float(np.ravel(model._baseline_prediction)[0]),
        "type_categories": schema.TYPE_CATEGORIES,
        "numeric_features": schema.NUMERIC_FEATURES,
        "training_ranges": artifact["training_ranges"],
        "trees": trees,
    }


def _parity_inputs() -> list[dict]:
    """Fixed readings: ordinary, strained, poor heat removal, and the edges of the ranges."""
    base = {
        "air_temperature_k": 300.1,
        "process_temperature_k": 310.2,
        "rotational_speed_rpm": 1500.0,
        "torque_nm": 40.2,
        "tool_wear_min": 50.0,
    }
    variants = [
        {},
        {"rotational_speed_rpm": 1300.0, "torque_nm": 65.0, "tool_wear_min": 215.0},
        {
            "air_temperature_k": 302.0,
            "process_temperature_k": 310.0,
            "rotational_speed_rpm": 1320.0,
            "torque_nm": 40.0,
            "tool_wear_min": 100.0,
        },
    ]
    rows = [
        {"type": kind, **base, **variant} for kind in schema.TYPE_CATEGORIES for variant in variants
    ]
    for kind, air, process, speed, torque, wear in (
        ("L", 300.0, 310.0, 2700.0, 12.0, 100.0),  # very high speed
        ("M", 298.0, 308.0, 1200.0, 70.0, 230.0),  # slow and heavily loaded
        ("H", 300.0, 310.0, 1500.0, 40.0, 0.0),  # new tool
        ("L", 300.0, 310.0, 1500.0, 40.0, 253.0),  # most worn tool
        ("M", 296.0, 306.0, 1500.0, 40.0, 10.0),  # cold
        ("H", 304.0, 314.0, 1500.0, 40.0, 10.0),  # warm
        ("L", 300.0, 310.0, 2000.0, 25.0, 120.0),
        ("H", 300.0, 310.0, 1100.0, 75.0, 240.0),
        ("L", 300.0, 310.0, 1500.0, 95.0, 50.0),  # torque above anything in training
    ):
        rows.append(
            {
                "type": kind,
                "air_temperature_k": air,
                "process_temperature_k": process,
                "rotational_speed_rpm": speed,
                "torque_nm": torque,
                "tool_wear_min": wear,
            }
        )
    return rows


PARITY_INPUTS = _parity_inputs()


def parity_cases(artifact: dict) -> dict:
    """What the Python model says for fixed inputs; the browser must reproduce it."""
    scores = training.predict(artifact["pipeline"], pd.DataFrame(PARITY_INPUTS))
    return {"inputs": PARITY_INPUTS, "python_probabilities": [float(score) for score in scores]}


def initial_criteria_summary(path) -> dict | None:
    """Outcome of the first demonstration, from before the guards on original data existed."""
    if not path.exists():
        return None
    recorded = json.loads(path.read_text(encoding="utf-8"))
    return {
        name: {
            "approved": case["decision"]["approved"],
            "reference_recall": [
                case["decision"]["reference_validation"][who]["recall"]
                for who in ("incumbent", "candidate")
            ],
            "reference_cost": [
                case["decision"]["reference_validation"][who]["cost_per_1000"]
                for who in ("incumbent", "candidate")
            ],
        }
        for name, case in recorded["cases"].items()
    }


def training_support(reference, bins: int = 28) -> dict:
    """Where training rows exist in the torque/speed plane, for the simulator map."""
    counts, torque_edges, speed_edges = np.histogram2d(
        reference["torque_nm"], reference["rotational_speed_rpm"], bins=bins
    )
    return {
        "torque_edges": np.round(torque_edges, 2).tolist(),
        "speed_edges": np.round(speed_edges, 1).tolist(),
        "occupied": (counts > 0).astype(int).tolist(),  # [torque bin][speed bin]
    }


def _report(paths: Paths, name: str, command: str) -> dict:
    path = paths.reports / f"{name}.json"
    if not path.exists():
        raise ExportError(f"missing {name} report; run `{command}` first")
    return json.loads(path.read_text(encoding="utf-8"))


def export(paths: Paths) -> dict:
    """Write site/data/dashboard.js and the committed summaries in docs/results."""
    training_report = _report(paths, "training", "mlpl train")
    scenarios = _report(paths, "scenarios", "mlpl scenarios")
    retraining = _report(paths, "retraining", "mlpl retrain demo")
    registry = pipeline.registry_for(paths)
    active = registry.active()
    if active is None:
        raise ExportError("no active model")
    ids = {active.model_id, training_report["model_id"], scenarios["model_id"]}
    ids.add(retraining["active_model_after"])
    if len(ids) != 1:
        raise ExportError(f"reports describe different models: {sorted(ids)}")

    load_path = paths.reports / "load-test.json"
    load = json.loads(load_path.read_text(encoding="utf-8")) if load_path.exists() else None
    provenance = paths.config("data").get("provenance", {})
    artifact = registry.load(active.model_id)
    dashboard = {
        "simulated": True,
        "exported_at": now(),
        "dataset": {**provenance, "sha256": training_report["dataset_sha256"]},
        "training": training_report,
        "browser_model": browser_model(artifact),
        "support": training_support(artifact["reference"]["features"]),
        "parity": parity_cases(artifact),
        "scenarios": scenarios,
        "retraining": retraining,
        "retraining_initial_criteria": initial_criteria_summary(
            paths.root / "docs" / "results" / "retraining_initial_criteria.json"
        ),
        "load_test": load,
    }
    target = paths.root / "site" / "data" / "dashboard.js"
    target.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(dashboard, separators=(",", ":"), allow_nan=False)
    target.write_text(f"window.DASHBOARD = {body};\n", encoding="utf-8", newline="\n")

    results = paths.root / "docs" / "results"
    for name, payload in (
        ("training", training_report),
        ("scenarios", scenarios),
        ("retraining", retraining),
    ):
        pipeline.write_json(results / f"{name}.json", payload)
    if load:
        pipeline.write_json(results / "load-test.json", load)
    manifest = paths.data / "processed" / "manifest.json"
    if manifest.exists():  # source URL, hashes, columns: no local paths
        pipeline.write_json(
            results / "dataset_manifest.json", json.loads(manifest.read_text(encoding="utf-8"))
        )
    return dashboard
