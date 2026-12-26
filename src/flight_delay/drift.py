"""Data drift monitoring with the Population Stability Index (PSI).

At training time the distribution of each input is saved as a *reference profile*. After deployment,
the inputs the model receives are compared with it. A model trained on calm summer weeks can be
quietly wrong during a winter storm; PSI shows that the inputs have changed before the errors pile up.

PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)
  < 0.10  stable        0.10 - 0.25  moderate shift        > 0.25  significant shift
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import add_time_features

NUMERIC_MONITORED = ["dep_hour", "distance_km", "origin_hourly_departures", "weather_severity", "previous_leg_delay_min"]
CATEGORICAL_MONITORED = ["airline", "origin", "aircraft_type"]
MODERATE, SIGNIFICANT = 0.10, 0.25
MIN_ROWS = 200
EPS = 1e-4


def build_reference(df: pd.DataFrame, bins: int = 10) -> dict:
    """Profile of the training inputs: decile bins for numbers, shares for categories."""
    df = add_time_features(df)
    numeric = {}
    for col in NUMERIC_MONITORED:
        values = df[col].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1))[1:-1])
        numeric[col] = {"edges": edges.tolist(), "expected": _bin_shares(values, edges).tolist()}
    categorical = {col: df[col].value_counts(normalize=True).to_dict() for col in CATEGORICAL_MONITORED}
    return {"rows": len(df), "numeric": numeric, "categorical": categorical}


def _bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def status(value: float) -> str:
    return "significant" if value > SIGNIFICANT else "moderate" if value > MODERATE else "stable"


def drift_report(reference: dict, current: pd.DataFrame) -> dict:
    """Compares recent model inputs with the training profile."""
    if len(current) < MIN_ROWS:
        return {"rows": len(current), "status": "not_enough_data", "min_rows": MIN_ROWS, "features": {}}
    current = add_time_features(current)
    features = {}
    for col, ref in reference["numeric"].items():
        actual = _bin_shares(current[col].to_numpy(dtype=float), np.asarray(ref["edges"]))
        features[col] = round(psi(ref["expected"], actual), 4)
    for col, ref in reference["categorical"].items():
        shares = current[col].value_counts(normalize=True).to_dict()
        categories = sorted(set(ref) | set(shares))   # categories never seen in training count too
        features[col] = round(psi([ref.get(c, 0.0) for c in categories], [shares.get(c, 0.0) for c in categories]), 4)
    drifted = sorted((c for c, v in features.items() if v > SIGNIFICANT), key=lambda c: -features[c])
    return {
        "rows": len(current),
        "status": "drift" if drifted else "stable",
        "drifted_features": drifted,
        "features": {c: {"psi": v, "status": status(v)} for c, v in features.items()},
    }


def simulate(df: pd.DataFrame, scenario: str, seed: int = 0) -> pd.DataFrame:
    """Creates a batch of 'new' flights. winter-storm: worse weather and longer inbound delays."""
    rng = np.random.default_rng(seed)
    batch = df.sample(n=min(2000, len(df)), random_state=seed).copy()
    if scenario == "winter-storm":
        batch["weather_severity"] = np.clip(batch["weather_severity"] + rng.uniform(0.3, 0.6, len(batch)), 0, 1)
        batch["previous_leg_delay_min"] = (batch["previous_leg_delay_min"] * 2 + rng.integers(0, 30, len(batch)))
    elif scenario != "normal":
        raise ValueError(f"unknown scenario: {scenario}")
    return batch


def main() -> None:
    from .data import load_flights
    from .predict import load_model

    parser = argparse.ArgumentParser(description="Check new flights for drift against the model's training data.")
    parser.add_argument("--model", type=Path, default=Path("models/delay_model.joblib"))
    parser.add_argument("--data", type=Path, default=Path("data/flights.csv"))
    parser.add_argument("--scenario", choices=["normal", "winter-storm"], default="winter-storm")
    args = parser.parse_args()

    bundle = load_model(args.model)
    batch = simulate(load_flights(args.data), args.scenario)
    report = drift_report(bundle["reference"], batch)
    print(f"Scenario '{args.scenario}': {report['rows']} flights, overall status: {report['status'].upper()}")
    for col, info in sorted(report["features"].items(), key=lambda kv: -kv[1]["psi"]):
        print(f"  {col:<24} PSI {info['psi']:>6.3f}  {info['status']}")


if __name__ == "__main__":
    main()
