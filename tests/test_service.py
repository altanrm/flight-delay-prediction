"""The REST service and drift monitoring, against a quickly trained model."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flight_delay.data import generate_flights
from flight_delay.drift import build_reference, drift_report, psi, simulate
from flight_delay.features import RAW_INPUT_COLUMNS
from flight_delay.predict import predict_delay
from flight_delay.service import create_app
from flight_delay.train import train_and_evaluate

FLIGHT = {"scheduled_departure": "2025-12-19T19:45:00", "airline": "CARRIER_B", "origin": "IST",
          "destination": "LHR", "previous_leg_delay_min": 35, "weather_severity": 0.6, "origin_hourly_departures": 6}


@pytest.fixture(scope="module")
def flights():
    return generate_flights(n_rows=8_000, seed=11)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, flights):
    root = tmp_path_factory.mktemp("service")
    train_and_evaluate(flights, root / "models", root / "reports", quick=True)
    return joblib.load(root / "models" / "delay_model.joblib")


@pytest.fixture
def client(bundle):
    return TestClient(create_app(bundle=bundle))


def as_requests(df: pd.DataFrame) -> list[dict]:
    rows = df[RAW_INPUT_COLUMNS].copy()
    rows["scheduled_departure"] = rows["scheduled_departure"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return rows.to_dict(orient="records")


def test_prediction_matches_the_offline_predictor(client, bundle):
    reply = client.post("/predict", json=FLIGHT)
    assert reply.status_code == 200
    body = reply.json()
    assert 0 <= body["probability"] <= 1 and body["risk"] in {"LOW", "MEDIUM", "HIGH"}

    full = {**FLIGHT, "aircraft_type": "A321neo", "distance_km": 2488.0}
    expected = predict_delay(bundle, full)["probability"]
    assert body["probability"] == pytest.approx(expected, abs=0.01)   # distance was filled in automatically


@pytest.mark.parametrize(("change", "message"), [
    ({"origin": "XXX"}, "unknown airport XXX"),
    ({"destination": "IST"}, "must differ"),
    ({"weather_severity": 1.5}, "less than or equal to 1"),
    ({"airline": "REAL_AIRLINE"}, "CARRIER_A"),
    ({"origin": "ist"}, "pattern"),
])
def test_invalid_input_is_rejected_with_a_reason(client, change, message):
    reply = client.post("/predict", json={**FLIGHT, **change})
    assert reply.status_code == 422
    assert message in reply.text


def test_unknown_airport_is_fine_when_distance_is_given(client):
    assert client.post("/predict", json={**FLIGHT, "origin": "XXX", "distance_km": 900}).status_code == 200


def test_batch_gives_the_same_results_as_single_requests(client):
    flights = [FLIGHT, {**FLIGHT, "weather_severity": 0.0, "previous_leg_delay_min": 0},
               {**FLIGHT, "destination": "ESB"}]
    batch = client.post("/predict/batch", json={"flights": flights}).json()["predictions"]
    singles = [client.post("/predict", json=f).json() for f in flights]
    assert batch == singles
    assert batch[0]["probability"] > batch[1]["probability"]


def test_health_and_model_info(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/model").json()
    assert 0 < info["threshold"] < 1 and info["test_metrics"]["roc_auc"] > 0.6


def test_monitoring_waits_for_enough_data(client):
    client.post("/predict", json=FLIGHT)
    assert client.get("/monitoring").json()["status"] == "not_enough_data"


def test_monitoring_detects_a_winter_storm(bundle, flights):
    normal = TestClient(create_app(bundle=bundle))
    normal.post("/predict/batch", json={"flights": as_requests(simulate(flights, "normal").head(600))})
    calm = normal.get("/monitoring").json()

    stormy = TestClient(create_app(bundle=bundle))
    stormy.post("/predict/batch", json={"flights": as_requests(simulate(flights, "winter-storm").head(600))})
    storm = stormy.get("/monitoring").json()

    assert calm["status"] == "stable"
    assert storm["status"] == "drift"
    assert storm["drifted_features"][:2] == ["weather_severity", "previous_leg_delay_min"]
    assert storm["features"]["airline"]["status"] == "stable"
    assert storm["flag_rate"] > calm["flag_rate"]


def test_psi_is_zero_for_the_same_distribution_and_large_for_a_shift():
    assert psi([0.25, 0.25, 0.5], [0.25, 0.25, 0.5]) == pytest.approx(0)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_categories_never_seen_in_training_count_as_drift():
    train = generate_flights(n_rows=2_000, seed=1)
    current = train.sample(500, random_state=0).copy()
    current["airline"] = np.where(np.arange(len(current)) % 2 == 0, "NEW_AIRLINE", current["airline"])
    report = drift_report(build_reference(train[RAW_INPUT_COLUMNS]), current[RAW_INPUT_COLUMNS])
    assert report["features"]["airline"]["status"] == "significant"
