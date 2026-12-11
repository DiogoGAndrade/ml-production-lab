"""End-to-end steps shared by the command line, the container and the demos."""

import json
from pathlib import Path

import pandas as pd

from ml_production_lab import data, simulation, splits, training
from ml_production_lab.config import Paths
from ml_production_lab.inference import LoadedModel, ModelService
from ml_production_lab.monitoring import scenarios
from ml_production_lab.monitoring.batch import monitor_batch
from ml_production_lab.registry import Registry
from ml_production_lab.retraining import RetrainingWorkflow
from ml_production_lab.validation import DataValidationError


def registry_for(paths: Paths) -> Registry:
    return Registry(paths.db, paths.models)


def write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def ingest(paths: Paths) -> data.IngestResult:
    settings = paths.config("data")
    return data.ingest(
        paths.data,
        url=settings["url"],
        sha256=settings["sha256"],
        provenance=settings.get("provenance"),
    )


def load_dataset(paths: Paths) -> tuple[pd.DataFrame, str]:
    """The verified dataset and the fingerprint of the archive it came from."""
    result = ingest(paths)
    return data.load_processed(result.csv_path), result.sha256


def train(paths: Paths) -> training.TrainingResult:
    """Train and register a candidate. The active model is never changed here."""
    frame, fingerprint = load_dataset(paths)
    settings = paths.config("training")
    result = training.run_training(
        frame,
        settings,
        registry=registry_for(paths),
        dataset_sha256=fingerprint,
        repo_root=paths.root,
    )
    split = splits.blocked_split(frame, settings["block_size"], settings["folds"], settings["seed"])
    result.report["data_audit"] = simulation.audit(frame)
    result.report["row_order"] = {
        "autocorrelation_by_row_lag": splits.autocorrelation(frame),
        **training.row_order_investigation(
            frame, split, settings, family=result.report["selected"]
        ),
    }
    write_json(paths.reports / f"training-{result.run_id}.json", result.report)
    write_json(paths.reports / "training.json", result.report)
    return result


def bootstrap(paths: Paths) -> str:
    """Make sure a model is serving: train and activate one only if there is none."""
    registry = registry_for(paths)
    current = registry.active()
    if current:
        return current.model_id
    result = train(paths)
    registry.promote(result.model_id, reason="initial model for an empty registry")
    return result.model_id


def active_model(paths: Paths) -> LoadedModel:
    return ModelService(registry_for(paths)).current()


def training_rows(paths: Paths, frame: pd.DataFrame) -> pd.DataFrame:
    settings = paths.config("training")
    split = splits.blocked_split(frame, settings["block_size"], settings["folds"], settings["seed"])
    return frame.iloc[split.indices["train"]]


def run_scenarios(paths: Paths, repetitions: int) -> dict:
    """Simulated operating conditions, judged against the frozen alert criteria."""
    frame, _ = load_dataset(paths)
    twf_probability = simulation.estimate_twf_probability(training_rows(paths, frame))
    model = active_model(paths)
    source = model.artifact["reference"]["features"]
    baseline = model.record.metadata["validation_metrics"]
    criteria = paths.config("monitoring")
    report = scenarios.run_scenarios(
        source, twf_probability, model.artifact, baseline, criteria, repetitions
    )
    report["model_id"] = model.model_id
    report["tool_wear_failure_probability"] = twf_probability
    report["delayed_labels"] = scenarios.delayed_label_replay(
        source, twf_probability, model.artifact, baseline, criteria, seed=9000
    )
    write_json(paths.reports / "scenarios.json", report)
    return report


def monitor_file(paths: Paths, csv_path: Path, label_column: str | None = None) -> dict:
    rows = data.canonicalise(pd.read_csv(csv_path))
    if label_column and label_column not in rows.columns:
        raise DataValidationError(f"the file has no column named {label_column!r}")
    labels = rows.pop(label_column) if label_column else None
    model = active_model(paths)
    return monitor_batch(
        model.artifact,
        rows,
        labels,
        model.record.metadata["validation_metrics"],
        paths.config("monitoring"),
    )


DEMO_CASES = ("stable", "covariate_load", "covariate_ambient", "concept_shift")
DEMO_NEW_ROWS = 8000


def retraining_workflow(paths: Paths) -> RetrainingWorkflow:
    frame, fingerprint = load_dataset(paths)
    settings = paths.config("training")
    split = splits.blocked_split(frame, settings["block_size"], settings["folds"], settings["seed"])
    return RetrainingWorkflow(
        registry_for(paths),
        base_train=frame.iloc[split.indices["train"]],
        base_validation=frame.iloc[split.indices["validation"]],
        base_sha256=fingerprint,
        training_config=settings,
        promotion_config=paths.config("promotion"),
        repo_root=paths.root,
    )


def retraining_demo(paths: Paths) -> dict:
    """Four simulated retraining requests against the same incumbent.

    Approved candidates are promoted and then rolled back, so every case starts
    from the same model and the registry ends where it began.
    """
    workflow = retraining_workflow(paths)
    registry = workflow.registry
    original = registry.active()
    if original is None:
        raise RuntimeError("no active model; run bootstrap first")
    frame, _ = load_dataset(paths)
    twf_probability = simulation.estimate_twf_probability(training_rows(paths, frame))
    source = registry.load(original.model_id)["reference"]["features"]
    criteria = paths.config("monitoring")

    def batch(name: str, rows: int, seed: int) -> tuple[pd.DataFrame, object]:
        scenario = scenarios.SCENARIOS[name]
        return scenarios.generate(scenario, source, twf_probability, rows, seed)

    def watch(name: str) -> dict:
        record = registry.active()
        rows, labels = batch(name, scenarios.BATCH_ROWS, seed=8100)
        report = monitor_batch(
            registry.load(record.model_id),
            rows,
            labels,
            record.metadata["validation_metrics"],
            criteria,
        )
        return {
            "model_id": record.model_id,
            "alerts": report["alerts"],
            "observed": report.get("observed"),
        }

    cases = {}
    for name in DEMO_CASES:
        before = watch(name)
        request_id = workflow.request(
            reason=f"simulated scenario '{name}'", trigger={"alerts": before["alerts"]}
        )
        rows, labels = batch(name, DEMO_NEW_ROWS, seed=7000)
        decision = workflow.evaluate(request_id, rows.assign(machine_failure=labels))
        case = {
            "description": scenarios.SCENARIOS[name].description,
            "request_id": request_id,
            "incumbent_on_new_batch": before,
            "decision": decision,
        }
        if decision["approved"]:
            workflow.promote(request_id)
            case["served_after_promotion"] = registry.active().model_id
            case["candidate_on_same_batch"] = watch(name)
            registry.rollback(reason=f"end of demo case '{name}'")
            case["served_after_rollback"] = registry.active().model_id
        cases[name] = case

    report = {
        "simulated": True,
        "new_rows_per_case": DEMO_NEW_ROWS,
        "criteria": workflow.promotion_config["criteria"],
        "active_model_before": original.model_id,
        "active_model_after": registry.active().model_id,
        "cases": cases,
        "history": registry.history(),
    }
    write_json(paths.reports / "retraining.json", report)
    return report
