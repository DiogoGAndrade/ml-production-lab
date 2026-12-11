"""How often would the frozen alert criteria fire when nothing has changed?

Uses only unshifted resamples of the active model's own training reference, so it
can be run before the criteria are frozen without looking at any scenario.

    python scripts/calibrate_monitoring.py
"""

import numpy as np

from ml_production_lab import pipeline, simulation, training
from ml_production_lab.config import Paths
from ml_production_lab.monitoring import drift

REPETITIONS = 300
SIZES = (1000, 2000)


def main() -> None:
    paths = Paths.from_environment()
    registry = pipeline.registry_for(paths)
    record = registry.active()
    artifact = registry.load(record.model_id)
    criteria = paths.config("monitoring")
    reference = artifact["reference"]
    report = {"model_id": record.model_id, "repetitions": REPETITIONS, "sizes": {}}
    for size in SIZES:
        simulator = simulation.Simulator(reference["features"], seed=1000 + size)
        statistics: dict[str, list[float]] = {}
        alerts = {"feature": 0, "prediction": 0}
        for _ in range(REPETITIONS):
            batch = simulator.sample(size)
            probabilities = training.predict(artifact["pipeline"], batch)
            features = drift.feature_drift(reference["features"], batch, criteria)
            scores = drift.prediction_drift(
                reference["probabilities"], probabilities, artifact["threshold"], criteria
            )
            alerts["feature"] += features["status"] == "alert"
            alerts["prediction"] += scores["status"] == "alert"
            for name, values in features["features"].items():
                statistics.setdefault(f"{name}.psi", []).append(values["psi"])
                if "ks" in values:
                    statistics.setdefault(f"{name}.ks", []).append(values["ks"])
            statistics.setdefault("prediction.psi", []).append(scores["psi"])
            change = abs(scores["alert_rate_current"] - scores["alert_rate_reference"])
            statistics.setdefault("prediction.alert_rate_change", []).append(change)
        report["sizes"][str(size)] = {
            "false_alert_rate": {k: v / REPETITIONS for k, v in alerts.items()},
            "null_99th_percentile": {
                name: round(float(np.percentile(values, 99)), 4)
                for name, values in sorted(statistics.items())
            },
        }
    path = pipeline.write_json(paths.reports / "monitoring-calibration.json", report)
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
