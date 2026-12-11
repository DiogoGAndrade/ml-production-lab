"""Controlled model updates: request, train, compare, decide, then promote by hand.

Nothing here runs by itself. A drift alert can at most lead someone to file a
request; the active model changes only through ``promote`` on an approved one.
"""

import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from ml_production_lab import data, evaluation, schema, tracking, training, validation
from ml_production_lab.db import connect, now
from ml_production_lab.registry import Registry

SCHEMA = """
CREATE TABLE IF NOT EXISTS retraining_requests (
    request_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'approved', 'rejected', 'promoted')),
    reason TEXT NOT NULL,
    trigger TEXT NOT NULL,
    incumbent_model_id TEXT NOT NULL,
    decision TEXT,
    decided_at TEXT,
    promoted_at TEXT
);
"""


class RetrainingError(RuntimeError):
    """The requested retraining step is not allowed."""


class RetrainingWorkflow:
    def __init__(
        self,
        registry: Registry,
        base_train: pd.DataFrame,
        base_validation: pd.DataFrame,
        base_sha256: str,
        training_config: dict,
        promotion_config: dict,
        repo_root: Path,
    ):
        self.registry = registry
        self.base_train = base_train
        self.base_validation = base_validation
        self.base_sha256 = base_sha256
        self.training_config = training_config
        self.promotion_config = promotion_config
        self.repo_root = repo_root

    def _connect(self):
        return connect(self.registry.db_path, SCHEMA)

    def request(self, reason: str, trigger: dict) -> str:
        incumbent = self.registry.active()
        if incumbent is None:
            raise RetrainingError("there is no active model to retrain")
        request_id = f"retrain-{uuid.uuid4().hex[:10]}"
        with self._connect() as db:
            db.execute(
                "INSERT INTO retraining_requests (request_id, created_at, status, reason, "
                "trigger, incumbent_model_id) VALUES (?, ?, 'open', ?, ?, ?)",
                (request_id, now(), reason, json.dumps(trigger), incumbent.model_id),
            )
        return request_id

    def get(self, request_id: str) -> dict:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM retraining_requests WHERE request_id=?", (request_id,)
            ).fetchone()
        if row is None:
            raise RetrainingError(f"unknown retraining request {request_id}")
        record = dict(row)
        record["trigger"] = json.loads(record["trigger"])
        record["decision"] = json.loads(record["decision"]) if record["decision"] else None
        return record

    def partition(self, rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Deal whole row blocks into holdout, validation and training parts."""
        settings = self.promotion_config
        blocks = np.arange(len(rows)) // settings["block_size"]
        order = np.random.default_rng(self.training_config["seed"]).permutation(blocks.max() + 1)
        holdout_end = round(settings["holdout_fraction"] * len(order))
        validation_end = holdout_end + round(settings["validation_fraction"] * len(order))
        chosen = {
            "holdout": order[:holdout_end],
            "validation": order[holdout_end:validation_end],
            "train": order[validation_end:],
        }
        return {name: rows[np.isin(blocks, ids)] for name, ids in chosen.items()}

    def _clean(self, rows: pd.DataFrame) -> pd.DataFrame:
        if schema.TARGET not in rows.columns:
            raise RetrainingError(f"labelled rows need a {schema.TARGET} column (0 or 1)")
        report = validation.quality_report(rows)
        share = report["invalid_rows"] / len(rows)
        if report["missing_columns"] or share > self.promotion_config["max_invalid_share"]:
            raise RetrainingError(
                f"data quality too poor to train on: {share:.1%} invalid rows, "
                f"missing columns {report['missing_columns']}"
            )
        usable = ~validation.invalid_rows(rows) & rows[schema.TARGET].isin([0, 1])
        return rows[usable].astype({schema.TARGET: int}).reset_index(drop=True)

    def evaluate(self, request_id: str, new_rows: pd.DataFrame) -> dict:
        """Train a candidate on the new labelled data and compare it with the incumbent."""
        request = self.get(request_id)
        if request["status"] != "open":
            raise RetrainingError(f"request is already {request['status']}")
        rows = self._clean(new_rows)
        parts = self.partition(rows)
        incumbent = self.registry.active()
        incumbent_artifact = self.registry.load(incumbent.model_id)

        costs = self.training_config["costs"]
        seed = self.training_config["seed"]
        family = incumbent.metadata["family"]
        combined = pd.concat([self.base_train, parts["train"]], ignore_index=True)
        pipeline = training.fit(family, self.training_config["models"][family], seed, combined)
        validation_probs = training.predict(pipeline, parts["validation"])
        threshold = evaluation.select_threshold(
            parts["validation"][schema.TARGET],
            validation_probs,
            costs["false_negative"],
            costs["false_positive"],
        ).threshold

        def score(model, cut: float, frame: pd.DataFrame) -> tuple[dict, np.ndarray]:
            probs = training.predict(model, frame)
            metrics = evaluation.evaluate(frame[schema.TARGET], probs, cut)
            metrics["cost_per_1000"] = evaluation.expected_cost(
                metrics["confusion_matrix"], costs["false_negative"], costs["false_positive"]
            )
            return metrics, probs

        holdout = parts["holdout"]
        old, old_probs = score(
            incumbent_artifact["pipeline"], incumbent_artifact["threshold"], holdout
        )
        new, new_probs = score(pipeline, threshold, holdout)
        old_reference, _ = score(
            incumbent_artifact["pipeline"], incumbent_artifact["threshold"], self.base_validation
        )
        new_reference, _ = score(pipeline, threshold, self.base_validation)
        checks = self._checks(old, new, old_reference, new_reference, holdout, old_probs, new_probs)
        approved = all(check["passed"] for check in checks.values())

        artifact = training.make_artifact(
            pipeline,
            family,
            threshold,
            combined,
            validation_probs,
            reference_rows=pd.concat([parts["train"], parts["validation"]]),
        )
        fingerprint = data.sha256_bytes(
            (self.base_sha256 + rows.to_csv(index=False, lineterminator="\n")).encode()
        )
        run_id = tracking.new_run_id()
        candidate_id = self.registry.register(
            artifact,
            {
                "family": family,
                "threshold": threshold,
                "run_id": run_id,
                "dataset_sha256": fingerprint,
                "feature_schema": training.feature_schema(),
                "training_rows": len(combined),
                # Baseline for later performance monitoring: data the model never saw.
                "validation_metrics": new,
                "retraining_request": request_id,
                "intended_use": "Demonstration on simulated data.",
            },
            run_id,
        )
        tracking.log_run(
            self.registry.db_path,
            {
                "kind": "retraining",
                "model_id": candidate_id,
                "dataset_sha256": fingerprint,
                "code_version": tracking.code_version(self.repo_root),
                "hyperparameters": {
                    "family": family,
                    **self.training_config["models"][family],
                    "seed": seed,
                },
                "metrics": {"holdout": new, "reference_validation": new_reference},
                "threshold": threshold,
                "feature_schema": training.feature_schema(),
                "artifact_sha256": self.registry.get(candidate_id).artifact_sha256,
                "dependency_versions": tracking.dependency_versions(),
            },
            run_id=run_id,
        )
        decision = {
            "approved": approved,
            "checks": checks,
            "incumbent_model_id": incumbent.model_id,
            "candidate_model_id": candidate_id,
            "run_id": run_id,
            "rows": {name: len(part) for name, part in parts.items()},
            "holdout": {"incumbent": old, "candidate": new},
            "reference_validation": {"incumbent": old_reference, "candidate": new_reference},
        }
        if not approved:
            failed = ", ".join(name for name, check in checks.items() if not check["passed"])
            self.registry.reject(candidate_id, reason=f"{request_id} failed: {failed}")
        with self._connect() as db:
            db.execute(
                "UPDATE retraining_requests SET status=?, decision=?, decided_at=? "
                "WHERE request_id=?",
                ("approved" if approved else "rejected", json.dumps(decision), now(), request_id),
            )
        return decision

    def _checks(
        self, old, new, old_reference, new_reference, holdout, old_probs, new_probs
    ) -> dict:
        rules = self.promotion_config["criteria"]

        def check(passed, value, required: str) -> dict:
            return {"passed": bool(passed), "value": value, "required": required}

        failures = new["positives"]
        enough = failures >= rules["min_holdout_failures"]
        results = {
            "holdout_failures": check(
                enough, failures, f">= {rules['min_holdout_failures']} labelled failures"
            )
        }
        gain = None
        interval = None
        if failures:
            gain = new["average_precision"] - old["average_precision"]
            interval = evaluation.paired_gain_interval(
                holdout[schema.TARGET],
                old_probs,
                new_probs,
                np.arange(len(holdout)) // self.promotion_config["block_size"],
                resamples=self.promotion_config["bootstrap_resamples"],
                seed=self.training_config["seed"],
            )
        results["average_precision_gain"] = check(
            gain is not None and gain >= rules["min_average_precision_gain"],
            gain,
            f">= {rules['min_average_precision_gain']}",
        )
        if rules["gain_interval_must_exclude_zero"]:
            results["gain_interval"] = check(
                interval is not None and interval[0] > 0, interval, "95% lower bound > 0"
            )
        cost_change = new["cost_per_1000"] - old["cost_per_1000"]
        results["expected_cost"] = check(
            cost_change <= rules["max_cost_increase"],
            cost_change,
            f"increase <= {rules['max_cost_increase']} per 1,000",
        )
        recall_loss = old["recall"] - new["recall"]
        results["recall"] = check(
            recall_loss <= rules["max_recall_loss"],
            recall_loss,
            f"loss <= {rules['max_recall_loss']}",
        )
        reference_loss = old_reference["average_precision"] - new_reference["average_precision"]
        results["reference_average_precision"] = check(
            reference_loss <= rules["max_reference_average_precision_loss"],
            reference_loss,
            f"loss <= {rules['max_reference_average_precision_loss']}",
        )
        # A candidate tuned to new conditions must not give up what the incumbent does on
        # the original validation rows, in the terms that matter: failures caught, and cost.
        reference_recall_loss = old_reference["recall"] - new_reference["recall"]
        results["reference_recall"] = check(
            reference_recall_loss <= rules["max_reference_recall_loss"],
            reference_recall_loss,
            f"loss <= {rules['max_reference_recall_loss']} on original data",
        )
        reference_cost_change = new_reference["cost_per_1000"] - old_reference["cost_per_1000"]
        results["reference_cost"] = check(
            reference_cost_change <= rules["max_reference_cost_increase"],
            reference_cost_change,
            f"increase <= {rules['max_reference_cost_increase']} per 1,000 on original data",
        )
        return results

    def promote(self, request_id: str) -> str:
        request = self.get(request_id)
        if request["status"] != "approved":
            raise RetrainingError(
                f"only approved requests can be promoted; it is {request['status']}"
            )
        decision = request["decision"]
        candidate = decision["candidate_model_id"]
        active = self.registry.active()
        # The registry switch and this request's status are two transactions. If the process
        # stopped between them, the candidate is already active: finish the bookkeeping.
        if active is None or active.model_id not in (decision["incumbent_model_id"], candidate):
            raise RetrainingError("the incumbent changed since the evaluation; evaluate again")
        if active.model_id != candidate:
            self.registry.promote(candidate, reason=f"approved by retraining request {request_id}")
        with self._connect() as db:
            db.execute(
                "UPDATE retraining_requests SET status='promoted', promoted_at=? "
                "WHERE request_id=?",
                (now(), request_id),
            )
        return candidate
