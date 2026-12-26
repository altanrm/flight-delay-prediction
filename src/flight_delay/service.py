"""The model as a REST service, with input validation and drift monitoring.

    python -m flight_delay.service              # http://localhost:8000/docs
"""
from __future__ import annotations

import argparse
import os
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from .data import AIRPORTS, CARRIERS, NARROW_BODY, WIDE_BODY, airport_distance_km
from .drift import drift_report
from .features import RAW_INPUT_COLUMNS
from .predict import load_model, risk_level

Airline = Literal[tuple(CARRIERS)]
Aircraft = Literal[tuple(NARROW_BODY + WIDE_BODY)]
RECENT_LIMIT = 5_000   # how many recent requests the drift check looks at


class Flight(BaseModel):
    scheduled_departure: datetime = Field(examples=["2025-12-19T19:45:00"])
    airline: Airline = "CARRIER_A"
    origin: str = Field(pattern=r"^[A-Z]{3}$", examples=["IST"])
    destination: str = Field(pattern=r"^[A-Z]{3}$", examples=["LHR"])
    aircraft_type: Aircraft = "A321neo"
    distance_km: float | None = Field(default=None, gt=0, lt=20_000,
                                      description="Computed from airport coordinates when omitted")
    origin_hourly_departures: int = Field(default=3, ge=0, le=200)
    weather_severity: float = Field(default=0.15, ge=0, le=1, description="0 = calm, 1 = severe")
    previous_leg_delay_min: int = Field(default=0, ge=0, le=1_440, description="Delay of the inbound aircraft")

    @model_validator(mode="after")
    def check_route(self) -> "Flight":
        if self.origin == self.destination:
            raise ValueError("origin and destination must differ")
        if self.distance_km is None:
            unknown = [a for a in (self.origin, self.destination) if a not in AIRPORTS]
            if unknown:
                raise ValueError(f"unknown airport {', '.join(unknown)}: provide distance_km")
            self.distance_km = airport_distance_km(self.origin, self.destination)
        return self


class Prediction(BaseModel):
    probability: float
    delayed: bool
    risk: Literal["LOW", "MEDIUM", "HIGH"]


class BatchRequest(BaseModel):
    flights: list[Flight] = Field(min_length=1, max_length=1_000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


def create_app(model_path: str | Path | None = None, bundle: dict | None = None) -> FastAPI:
    bundle = bundle or load_model(model_path or os.getenv("MODEL_PATH", "models/delay_model.joblib"))
    pipeline, threshold = bundle["pipeline"], float(bundle["threshold"])
    recent: deque[dict] = deque(maxlen=RECENT_LIMIT)
    lock = threading.Lock()

    app = FastAPI(title="Flight Delay Prediction API", version="1.0.0",
                  description="Probability that a departure leaves 15+ minutes late, from pre-departure data.")

    def score(flights: list[Flight]) -> list[Prediction]:
        rows = pd.DataFrame([f.model_dump() for f in flights])[RAW_INPUT_COLUMNS]
        probabilities = pipeline.predict_proba(rows)[:, 1]
        with lock:
            for row, p in zip(rows.to_dict(orient="records"), probabilities):
                recent.append({**row, "_flagged": bool(p >= threshold)})
        return [Prediction(probability=round(float(p), 4), delayed=bool(p >= threshold),
                           risk=risk_level(float(p), threshold)) for p in probabilities]

    @app.post("/predict", response_model=Prediction)
    def predict(flight: Flight) -> Prediction:
        return score([flight])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(request: BatchRequest) -> BatchResponse:
        return BatchResponse(predictions=score(request.flights))

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": bundle["model_name"], "trained_at": bundle["trained_at"]}

    @app.get("/model")
    def model_info() -> dict:
        return {"model": bundle["model_name"], "threshold": threshold, "trained_at": bundle["trained_at"],
                "training_period": bundle["training_period"], "test_metrics": bundle["test_metrics"],
                "inputs": RAW_INPUT_COLUMNS}

    @app.get("/monitoring")
    def monitoring() -> dict:
        """Drift of the recent inputs against the training data, and how often the model flags delays."""
        with lock:
            rows = list(recent)
        frame = pd.DataFrame(rows, columns=RAW_INPUT_COLUMNS + ["_flagged"])
        report = drift_report(bundle["reference"], frame[RAW_INPUT_COLUMNS])
        report["flag_rate"] = round(float(frame["_flagged"].mean()), 4) if rows else None
        report["expected_flag_rate"] = round(bundle["expected_flag_rate"], 4)
        return report

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Serve the flight delay model over HTTP.")
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", "models/delay_model.joblib"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
