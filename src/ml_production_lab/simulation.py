"""The published AI4I failure rules, an audit of the data against them, and a simulator.

The simulator produces operational batches for monitoring and retraining demos.
Its output is simulated twice over: the source data is synthetic, and the batches
are recombinations of it labelled by a reconstruction of the published rules.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml_production_lab import schema


@dataclass(frozen=True)
class Rules:
    """Published thresholds. Changing one is an explicit concept shift."""

    hdf_max_temperature_difference_k: float = 8.6
    hdf_max_speed_rpm: float = 1380
    pwf_min_power_w: float = 3500
    pwf_max_power_w: float = 9000
    osf_limits: tuple[tuple[str, float], ...] = (("L", 11000), ("M", 12000), ("H", 13000))
    osf_scale: float = 1.0
    # UCI states 200-240 min; the flagged rows in the file span 198-253.
    twf_wear_min: float = 198
    twf_probability: float = 0.055
    random_failure_probability: float = 0.0  # RNF flags do not set the target


def one_row(values: dict) -> pd.DataFrame:
    return pd.DataFrame([values])


def rule_flags(frame: pd.DataFrame, rules: Rules = Rules()) -> pd.DataFrame:
    """Deterministic failure modes implied by each row's operating conditions."""
    difference = frame["process_temperature_k"] - frame["air_temperature_k"]
    speed = frame["rotational_speed_rpm"]
    power = frame["torque_nm"] * speed * 2 * np.pi / 60
    strain_limit = frame["type"].map(dict(rules.osf_limits)) * rules.osf_scale
    return pd.DataFrame(
        {
            "hdf": (difference < rules.hdf_max_temperature_difference_k)
            & (speed < rules.hdf_max_speed_rpm),
            "pwf": (power < rules.pwf_min_power_w) | (power > rules.pwf_max_power_w),
            "osf": frame["tool_wear_min"] * frame["torque_nm"] > strain_limit,
        }
    )


def label(frame: pd.DataFrame, rules: Rules, rng: np.random.Generator) -> np.ndarray:
    """Simulated outcomes. The same generator state gives the same stochastic draws."""
    deterministic = rule_flags(frame, rules).any(axis=1).to_numpy()
    wear_draw = rng.random(len(frame))
    other_draw = rng.random(len(frame))
    worn_out = (frame["tool_wear_min"].to_numpy() >= rules.twf_wear_min) & (
        wear_draw < rules.twf_probability
    )
    random_failure = other_draw < rules.random_failure_probability
    return (deterministic | worn_out | random_failure).astype(int)


def estimate_twf_probability(frame: pd.DataFrame, rules: Rules = Rules()) -> float:
    worn = frame[frame["tool_wear_min"] >= rules.twf_wear_min]
    return float(worn["twf"].mean()) if len(worn) else 0.0


def audit(frame: pd.DataFrame) -> dict:
    """How well the published description matches the file. Descriptive only."""
    reconstructed = rule_flags(frame)
    any_mode = frame[schema.FAILURE_MODES].max(axis=1)
    failed = frame[schema.TARGET]
    worn = frame.loc[frame["twf"] == 1, "tool_wear_min"]
    return {
        "rows": len(frame),
        "failures": int(failed.sum()),
        "mode_counts": {mode: int(frame[mode].sum()) for mode in schema.FAILURE_MODES},
        "deterministic_rules": {
            mode: {
                "rule_fires": int(reconstructed[mode].sum()),
                "flagged": int(frame[mode].sum()),
                "mismatches": int((reconstructed[mode].astype(int) != frame[mode]).sum()),
            }
            for mode in reconstructed.columns
        },
        "failures_without_any_mode": int(((failed == 1) & (any_mode == 0)).sum()),
        "mode_flagged_but_not_failed": {
            mode: int(((failed == 0) & (frame[mode] == 1)).sum()) for mode in schema.FAILURE_MODES
        },
        "tool_wear_failure_wear_range": [int(worn.min()), int(worn.max())] if len(worn) else None,
    }


class Simulator:
    """Smoothed recombination of source rows.

    Type, tool wear, the temperature pair and the speed/torque pair are resampled
    separately, with a little noise so that no source row is simply replayed. Each
    pair stays together because its two values are correlated in the data. (The
    published description suggests an independent process-temperature offset, but
    in the file that offset is anti-correlated with air temperature.)
    """

    def __init__(self, source: pd.DataFrame, seed: int):
        self.source = source[schema.FEATURES].reset_index(drop=True)
        self.rng = np.random.default_rng(seed)

    def sample(self, n: int) -> pd.DataFrame:
        rng, source = self.rng, self.source

        def pick() -> np.ndarray:
            return rng.integers(0, len(source), n)

        heat = pick()
        air_noise = rng.normal(0, 0.1, n)
        air = source["air_temperature_k"].to_numpy()[heat] + air_noise
        process = (
            source["process_temperature_k"].to_numpy()[heat] + air_noise + rng.normal(0, 0.05, n)
        )
        drive = pick()
        speed = source["rotational_speed_rpm"].to_numpy()[drive] + rng.normal(0, 5, n)
        torque = source["torque_nm"].to_numpy()[drive] + rng.normal(0, 0.3, n)
        wear = source["tool_wear_min"].to_numpy()[pick()]
        return pd.DataFrame(
            {
                "type": source["type"].to_numpy()[pick()],
                "air_temperature_k": air.round(1),
                "process_temperature_k": process.round(1),
                "rotational_speed_rpm": speed.round().clip(1).astype(int),
                "torque_nm": torque.round(1).clip(0),
                "tool_wear_min": wear.astype(int),
            }
        )[schema.FEATURES]
