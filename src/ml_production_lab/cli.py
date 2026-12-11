"""Command line: ``python -m ml_production_lab <command>`` (or ``mlpl <command>``)."""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from ml_production_lab import data, pipeline, site_export
from ml_production_lab.config import Paths
from ml_production_lab.monitoring.store import PredictionLog
from ml_production_lab.registry import ArtifactIntegrityError, RegistryError
from ml_production_lab.retraining import RetrainingError
from ml_production_lab.validation import DataValidationError


def _print(payload: object) -> None:
    print(json.dumps(payload, indent=2))


def _ingest(paths: Paths, _args) -> None:
    result = pipeline.ingest(paths)
    _print({"rows": result.rows, "sha256": result.sha256, "downloaded": result.downloaded})


def _train(paths: Paths, _args) -> None:
    report = pipeline.train(paths).report
    _print(
        {
            "model_id": report["model_id"],
            "run_id": report["run_id"],
            "selected": report["selected"],
            "threshold": report["threshold"],
            "validation": report["candidates"][report["selected"]]["validation"],
            "test": report["test"][report["selected"]],
        }
    )


def _bootstrap(paths: Paths, _args) -> None:
    _print({"active_model": pipeline.bootstrap(paths)})


def _registry(paths: Paths, args) -> None:
    registry = pipeline.registry_for(paths)
    if args.action == "list":
        _print(
            [
                {"model_id": m.model_id, "status": m.status, "family": m.metadata.get("family")}
                for m in registry.list_models()
            ]
        )
    elif args.action == "history":
        _print(registry.history())
    elif args.action == "promote":
        _print({"active_model": registry.promote(args.model_id, args.reason).model_id})
    elif args.action == "reject":
        registry.reject(args.model_id, args.reason)
        _print({"rejected": args.model_id})
    else:
        _print({"active_model": registry.rollback(args.reason).model_id})


def _serve(paths: Paths, args) -> None:
    import uvicorn

    from ml_production_lab.api.app import create_app

    # One JSON object per line on stdout; uvicorn's own access log would duplicate it.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    uvicorn.run(create_app(paths), host=args.host, port=args.port, access_log=False)


def _labels(paths: Paths, args) -> None:
    frame = pd.read_csv(args.csv)
    missing = [name for name in ("prediction_id", "label") if name not in frame.columns]
    if missing:
        raise DataValidationError(
            f"the labels file needs the columns prediction_id and label; missing {missing}"
        )
    log = PredictionLog(paths.db)
    labels = dict(zip(frame["prediction_id"], frame["label"], strict=True))
    _print({"rows": len(frame), "matched": log.attach_labels(labels)})


def _scenarios(paths: Paths, args) -> None:
    report = pipeline.run_scenarios(paths, args.repetitions)
    _print(
        {
            name: {"alert_rate": s["alert_rate"], "mean_observed": s["mean_observed"]}
            for name, s in report["scenarios"].items()
        }
    )


def _monitor(paths: Paths, args) -> None:
    _print(pipeline.monitor_file(paths, args.csv, args.labels))


def _retrain(paths: Paths, args) -> None:
    if args.action == "demo":
        report = pipeline.retraining_demo(paths)
        _print(
            {
                name: {
                    "approved": case["decision"]["approved"],
                    "failed_checks": [
                        k for k, v in case["decision"]["checks"].items() if not v["passed"]
                    ],
                }
                for name, case in report["cases"].items()
            }
        )
        return
    workflow = pipeline.retraining_workflow(paths)
    if args.action == "request":
        _print({"request_id": workflow.request(args.reason, trigger={"source": "manual"})})
    elif args.action == "evaluate":
        rows = data.canonicalise(pd.read_csv(args.csv))
        decision = workflow.evaluate(args.request_id, rows)
        _print({k: decision[k] for k in ("approved", "candidate_model_id", "checks")})
    else:
        _print({"active_model": workflow.promote(args.request_id)})


def _export(paths: Paths, _args) -> None:
    dashboard = site_export.export(paths)
    _print({"model_id": dashboard["training"]["model_id"], "written": "site/data/dashboard.js"})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mlpl", description="ML Production Lab")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler, text in (
        ("ingest", _ingest, "download once, verify and validate the dataset"),
        ("train", _train, "train and register a candidate model"),
        ("bootstrap", _bootstrap, "train and activate a model if none is active"),
        ("export", _export, "write the static dashboard data from recorded runs"),
    ):
        commands.add_parser(name, help=text).set_defaults(handler=handler)

    serve = commands.add_parser("serve", help="run the inference API")
    serve.set_defaults(handler=_serve)
    serve.add_argument("--host", default="127.0.0.1", help="localhost unless you override it")
    serve.add_argument("--port", type=int, default=8000)

    labels = commands.add_parser("labels", help="attach outcomes that arrived later")
    labels.set_defaults(handler=_labels)
    labels.add_argument("csv", type=Path, help="CSV with prediction_id,label columns")

    scenarios = commands.add_parser("scenarios", help="run the simulated monitoring scenarios")
    scenarios.set_defaults(handler=_scenarios)
    scenarios.add_argument("--repetitions", type=int, default=100)

    monitor = commands.add_parser("monitor", help="run every monitor over a CSV batch")
    monitor.set_defaults(handler=_monitor)
    monitor.add_argument("csv", type=Path)
    monitor.add_argument("--labels", help="name of a 0/1 outcome column in the CSV")

    retrain = commands.add_parser("retrain", help="controlled model updates")
    retrain.set_defaults(handler=_retrain)
    steps = retrain.add_subparsers(dest="action", required=True)
    steps.add_parser("demo", help="four simulated requests, with promotion and rollback")
    steps.add_parser("request").add_argument("--reason", required=True)
    evaluate = steps.add_parser("evaluate")
    evaluate.add_argument("request_id")
    evaluate.add_argument("csv", type=Path, help="labelled rows with a machine_failure column")
    steps.add_parser("promote").add_argument("request_id")

    registry = commands.add_parser("registry", help="inspect and change the model registry")
    registry.set_defaults(handler=_registry)
    actions = registry.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("history")
    for name in ("promote", "reject"):
        action = actions.add_parser(name)
        action.add_argument("model_id")
        action.add_argument("--reason", required=True)
    actions.add_parser("rollback").add_argument("--reason", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.handler(Paths.from_environment(), args)
    except (
        ArtifactIntegrityError,
        DataValidationError,
        RegistryError,
        RetrainingError,
        data.IntegrityError,
        site_export.ExportError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
