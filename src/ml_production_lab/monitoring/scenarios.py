"""Reproducible simulated operating conditions. None of this is observed data.

Two kinds of change are kept apart. ``transform`` changes the actual operating
conditions, so outcomes are computed from the changed values. ``corrupt`` changes
only what was recorded, so outcomes are computed first.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ml_production_lab import evaluation, schema, simulation, training
from ml_production_lab.monitoring.batch import monitor_batch

BATCH_ROWS = 2000
FAILURE_DELAY = 1  # steps until a failure is confirmed
HEALTHY_DELAY = 3  # steps until the absence of a failure is confirmed
LBF_FT_PER_NM = 0.737562
MONITORS = ("data_quality", "feature_drift", "prediction_drift", "performance")


def _unchanged(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return rows


def _ambient(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    changed = rows.copy()
    for name in ("air_temperature_k", "process_temperature_k"):
        changed[name] = (changed[name] + 2.0).round(1)
    return changed


def _scaled_load(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return rows.assign(torque_nm=(rows["torque_nm"] * 1.10).round(1))


def _subtle_load(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return rows.assign(torque_nm=(rows["torque_nm"] + 1.5).round(1))


def _share(rows: pd.DataFrame, fraction: float, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(len(rows), size=round(fraction * len(rows)), replace=False)


def _broken_values(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    changed = rows.copy()
    changed.loc[_share(rows, 0.03, rng), "torque_nm"] = np.nan
    celsius = _share(rows, 0.02, rng)
    changed.loc[celsius, "air_temperature_k"] = changed.loc[celsius, "air_temperature_k"] - 273.15
    changed.loc[_share(rows, 0.01, rng), "type"] = "X"
    return changed


def _trace_of_missing(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    changed = rows.copy()
    changed.loc[_share(rows, 0.005, rng), "torque_nm"] = np.nan
    return changed


def _renamed_column(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return rows.rename(columns={"torque_nm": "torque"})


def _wrong_unit(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return rows.assign(torque_nm=(rows["torque_nm"] * LBF_FT_PER_NM).round(1))


@dataclass(frozen=True)
class Scenario:
    kind: str  # stable | covariate | data_quality | concept
    description: str
    expected: tuple[str, ...] = ()  # monitors that ought to react
    transform: Callable = _unchanged
    corrupt: Callable = _unchanged
    rules: simulation.Rules = field(default_factory=simulation.Rules)


SCENARIOS = {
    "stable": Scenario("stable", "Same conditions and same failure rules as the reference."),
    "covariate_ambient": Scenario(
        "covariate",
        "Air and process temperature both 2 K higher. Failure rules unchanged.",
        expected=("feature_drift",),
        transform=_ambient,
    ),
    "covariate_load": Scenario(
        "covariate",
        "Torque 10% higher (heavier load). Failure rules unchanged.",
        expected=("feature_drift",),
        transform=_scaled_load,
    ),
    "covariate_subtle": Scenario(
        "covariate",
        "Torque 1.5 Nm higher: a small real change, chosen to test the detection limit.",
        expected=("feature_drift",),
        transform=_subtle_load,
    ),
    "corrupt_values": Scenario(
        "data_quality",
        "3% missing torque, 2% air temperature sent in Celsius, 1% unknown type.",
        expected=("data_quality",),
        corrupt=_broken_values,
    ),
    "corrupt_trace": Scenario(
        "data_quality",
        "0.5% missing torque: real corruption below the 1% alert level.",
        expected=("data_quality",),
        corrupt=_trace_of_missing,
    ),
    "corrupt_schema": Scenario(
        "data_quality",
        "The torque column arrives under a different name.",
        expected=("data_quality",),
        corrupt=_renamed_column,
    ),
    "corrupt_units": Scenario(
        "data_quality",
        "Torque recorded in lbf·ft instead of Nm. Every value still looks plausible.",
        expected=("feature_drift",),
        corrupt=_wrong_unit,
    ),
    "concept_shift": Scenario(
        "concept",
        "Machines fail differently: heat-dissipation threshold 8.6 → 9.6 K and overstrain "
        "limits 20% lower. Recorded conditions are unchanged.",
        expected=("performance",),
        rules=simulation.Rules(hdf_max_temperature_difference_k=9.6, osf_scale=0.8),
    ),
}


def generate(
    scenario: Scenario,
    source: pd.DataFrame,
    twf_probability: float,
    n: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """One batch and its true outcomes. The same seed pairs batches across scenarios."""
    rows = simulation.Simulator(source, seed=seed).sample(n)
    rows = scenario.transform(rows, np.random.default_rng(seed + 1))
    rules = replace(scenario.rules, twf_probability=twf_probability)
    labels = simulation.label(rows, rules, np.random.default_rng(seed + 2))
    return scenario.corrupt(rows, np.random.default_rng(seed + 3)), labels


def histograms(reference: pd.DataFrame, rows: pd.DataFrame, bins: int = 20) -> dict:
    """Shares per bin on common edges, for plotting reference against current."""
    result = {}
    for name in schema.NUMERIC_FEATURES:
        if name not in rows.columns:
            continue
        before = reference[name].to_numpy(dtype=float)
        after = pd.to_numeric(rows[name], errors="coerce").dropna().to_numpy(dtype=float)
        after = after[(after >= schema.LIMITS[name][0]) & (after <= schema.LIMITS[name][1])]
        edges = np.histogram_bin_edges(np.concatenate([before, after]), bins=bins)
        result[name] = {
            "edges": np.round(edges, 2).tolist(),
            "reference": np.round(np.histogram(before, edges)[0] / len(before), 4).tolist(),
            "current": np.round(np.histogram(after, edges)[0] / max(len(after), 1), 4).tolist(),
        }
    return result


def run_scenarios(
    source: pd.DataFrame,
    twf_probability: float,
    artifact: dict,
    baseline: dict,
    criteria: dict,
    repetitions: int,
    n: int = BATCH_ROWS,
    base_seed: int = 5000,
) -> dict:
    """Alert rates per monitor over repeated batches, plus one batch in detail."""
    results = {}
    for name, scenario in SCENARIOS.items():
        alerts = dict.fromkeys(MONITORS, 0)
        observed: dict[str, list[float]] = {"precision": [], "recall": [], "prevalence": []}
        for repetition in range(repetitions):
            rows, labels = generate(
                scenario, source, twf_probability, n, base_seed + 10 * repetition
            )
            report = monitor_batch(artifact, rows, labels, baseline, criteria)
            for monitor in report["alerts"]:
                alerts[monitor] += 1
            for key, values in observed.items():
                if "observed" in report:
                    values.append(report["observed"][key])
        rows, labels = generate(scenario, source, twf_probability, n, base_seed)
        replay = monitor_batch(artifact, rows, labels, baseline, criteria)
        rates = {monitor: count / repetitions for monitor, count in alerts.items()}
        results[name] = {
            "kind": scenario.kind,
            "description": scenario.description,
            "expected_monitors": list(scenario.expected),
            "alert_rate": rates,
            "missed_rate": {m: 1 - rates[m] for m in scenario.expected},
            "unexpected_alert_rate": {
                m: rates[m] for m in MONITORS if m not in scenario.expected and rates[m] > 0
            },
            "mean_observed": {
                key: float(np.mean(values)) if values else None for key, values in observed.items()
            },
            "replay": replay,
            "replay_histograms": histograms(artifact["reference"]["features"], rows),
        }
    return {
        "simulated": True,
        "batch_rows": n,
        "repetitions": repetitions,
        "baseline": baseline,
        "criteria": criteria,
        "scenarios": results,
    }


def known_labels(labels: np.ndarray, age: int) -> np.ndarray:
    """Which outcomes are known ``age`` steps after prediction (NaN = not yet)."""
    if age >= HEALTHY_DELAY:
        return labels.astype(float)
    known = np.full(len(labels), np.nan)
    if age >= FAILURE_DELAY:
        known[labels == 1] = 1.0
    return known


def delayed_label_replay(
    source: pd.DataFrame,
    twf_probability: float,
    artifact: dict,
    baseline: dict,
    criteria: dict,
    seed: int,
    steps: int = 8,
    shift_at: int = 3,
) -> dict:
    """A concept shift begins at ``shift_at``; labels trail the predictions."""
    batches = []
    for step in range(steps):
        name = "concept_shift" if step >= shift_at else "stable"
        rows, labels = generate(SCENARIOS[name], source, twf_probability, BATCH_ROWS, seed + step)
        probabilities = training.predict(artifact["pipeline"], rows)
        batches.append((name, rows, labels, probabilities))

    timeline = []
    for step in range(steps):
        matured = [b for b in range(step + 1) if step - b >= HEALTHY_DELAY]
        matured_result = {"status": "no_labels"}
        if matured:
            _, rows, labels, _ = batches[matured[-1]]
            matured_result = monitor_batch(artifact, rows, labels, baseline, criteria)[
                "performance"
            ]
        known = np.concatenate([known_labels(batches[b][2], step - b) for b in range(step + 1)])
        scores = np.concatenate([batches[b][3] for b in range(step + 1)])
        mask = ~np.isnan(known)
        naive = None
        if np.nansum(known) > 0:
            scored = evaluation.evaluate(known[mask], scores[mask], artifact["threshold"])
            naive = {
                "labelled_fraction": float(mask.mean()),
                "apparent_prevalence": scored["prevalence"],
                "precision": scored["precision"],
                "recall": scored["recall"],
            }
        timeline.append(
            {
                "step": step,
                "condition": batches[step][0],
                "matured_batches": matured,
                "matured": matured_result,
                "naive_on_partial_labels": naive,
            }
        )
    first_alert = next((s["step"] for s in timeline if s["matured"]["status"] == "alert"), None)
    return {
        "simulated": True,
        "failure_label_delay_steps": FAILURE_DELAY,
        "healthy_label_delay_steps": HEALTHY_DELAY,
        "shift_starts_at_step": shift_at,
        "first_performance_alert_step": first_alert,
        "steps": timeline,
    }
