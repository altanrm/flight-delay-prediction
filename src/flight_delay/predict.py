"""Predict the delay risk of a single flight with a trained model.

Usage:
    python -m flight_delay.predict --departure "2025-12-19 19:45" --origin IST --destination LHR \
        --airline CARRIER_B --aircraft A321neo --previous-delay 35 --weather 0.6 --congestion 6
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import AIRPORTS, airport_distance_km
from .features import RAW_INPUT_COLUMNS


def load_model(path: str | Path) -> dict:
    bundle = joblib.load(path)
    if "pipeline" not in bundle or "threshold" not in bundle:
        raise ValueError(f"{path} is not a model saved by flight_delay.train")
    return bundle


def risk_level(probability: float, threshold: float) -> str:
    """LOW: below the decision threshold (not flagged).
    MEDIUM: flagged, but still more likely on time than late.
    HIGH: more likely late than on time."""
    if probability >= max(threshold, 0.5):
        return "HIGH"
    if probability >= threshold:
        return "MEDIUM"
    return "LOW"


def predict_delay(bundle: dict, flight: dict) -> dict:
    """Returns the delay probability, the yes/no decision and a risk level for one flight."""
    missing = [c for c in RAW_INPUT_COLUMNS if c not in flight]
    if missing:
        raise ValueError(f"missing flight fields: {', '.join(missing)}")

    row = pd.DataFrame([flight])[RAW_INPUT_COLUMNS]
    row["scheduled_departure"] = pd.to_datetime(row["scheduled_departure"])
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    threshold = float(bundle["threshold"])
    return {
        "probability": probability,
        "delayed": probability >= threshold,
        "risk": risk_level(probability, threshold),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether a flight will depart 15+ minutes late.")
    parser.add_argument("--model", type=Path, default=Path("models/delay_model.joblib"))
    parser.add_argument("--departure", required=True, help='scheduled departure, e.g. "2025-12-19 19:45"')
    parser.add_argument("--origin", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--airline", default="CARRIER_A")
    parser.add_argument("--aircraft", default="A321neo")
    parser.add_argument("--distance", type=float, help="km; computed automatically for known airports")
    parser.add_argument("--congestion", type=int, default=3, help="departures from the origin in the same hour")
    parser.add_argument("--weather", type=float, default=0.15, help="0 = calm, 1 = severe")
    parser.add_argument("--previous-delay", type=int, default=0, help="delay of the inbound aircraft, minutes")
    args = parser.parse_args()

    distance = args.distance
    if distance is None:
        if args.origin not in AIRPORTS or args.destination not in AIRPORTS:
            raise SystemExit("Unknown airport: pass --distance in km")
        distance = airport_distance_km(args.origin, args.destination)

    bundle = load_model(args.model)
    flight = {
        "scheduled_departure": args.departure,
        "airline": args.airline,
        "origin": args.origin,
        "destination": args.destination,
        "aircraft_type": args.aircraft,
        "distance_km": distance,
        "origin_hourly_departures": args.congestion,
        "weather_severity": args.weather,
        "previous_leg_delay_min": args.previous_delay,
    }
    result = predict_delay(bundle, flight)

    print(f"Flight {args.origin} -> {args.destination} at {args.departure} ({distance:.0f} km)")
    print(f"Delay probability : {result['probability']:.1%}")
    print(f"Risk level        : {result['risk']} (decision threshold {bundle['threshold']:.0%})")
    print(f"Model             : {bundle['model_name']}, trained on {bundle['training_period']}")


if __name__ == "__main__":
    main()
