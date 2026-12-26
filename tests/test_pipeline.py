import json

import numpy as np
import pandas as pd
import pytest

from flight_delay.data import (
    AIRPORTS,
    DELAY_THRESHOLD_MIN,
    REQUIRED_COLUMNS,
    TARGET,
    airport_distance_km,
    generate_flights,
    load_flights,
)
from flight_delay.features import LEAKAGE_COLUMNS, RAW_INPUT_COLUMNS, add_time_features
from flight_delay.predict import load_model, predict_delay, risk_level
from flight_delay.train import best_f1_threshold, time_split, train_and_evaluate


@pytest.fixture(scope="module")
def flights() -> pd.DataFrame:
    return generate_flights(n_rows=8_000, seed=7)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, flights):
    root = tmp_path_factory.mktemp("run")
    summary = train_and_evaluate(flights, root / "models", root / "reports", quick=True)
    return root, summary


# --- data -------------------------------------------------------------------------------

def test_generated_data_has_required_columns_and_valid_values(flights):
    assert set(REQUIRED_COLUMNS) <= set(flights.columns)
    assert flights[REQUIRED_COLUMNS].notna().all().all()
    assert set(flights[TARGET].unique()) == {0, 1}
    assert flights["weather_severity"].between(0, 1).all()
    assert (flights["previous_leg_delay_min"] >= 0).all()
    assert (flights["origin"] != flights["destination"]).all()


def test_target_matches_the_15_minute_rule(flights):
    expected = (flights["departure_delay_min"] >= DELAY_THRESHOLD_MIN).astype(int)
    assert (flights[TARGET] == expected).all()


def test_generator_is_reproducible():
    a = generate_flights(n_rows=500, seed=1)
    b = generate_flights(n_rows=500, seed=1)
    c = generate_flights(n_rows=500, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_delays_build_up_during_the_day(flights):
    hour = flights["scheduled_departure"].dt.hour
    assert flights.loc[hour >= 18, TARGET].mean() > flights.loc[hour <= 8, TARGET].mean()


def test_airport_distance():
    assert airport_distance_km("IST", "ESB") == pytest.approx(350, abs=40)
    assert airport_distance_km("IST", "JFK") == pytest.approx(8_050, abs=150)
    assert airport_distance_km("IST", "LHR") == airport_distance_km("LHR", "IST")
    assert {"IST", "SAW"} <= set(AIRPORTS)


def test_loader_rejects_missing_columns(tmp_path, flights):
    path = tmp_path / "broken.csv"
    flights.drop(columns=["weather_severity"]).head(20).to_csv(path, index=False)
    with pytest.raises(ValueError, match="weather_severity"):
        load_flights(path)


def test_loader_round_trip(tmp_path, flights):
    path = tmp_path / "flights.csv"
    flights.head(200).to_csv(path, index=False)
    loaded = load_flights(path)
    assert len(loaded) == 200
    assert pd.api.types.is_datetime64_any_dtype(loaded["scheduled_departure"])


# --- features and split -----------------------------------------------------------------

def test_inputs_never_include_information_from_after_departure():
    assert not set(LEAKAGE_COLUMNS) & set(RAW_INPUT_COLUMNS)


def test_time_features():
    row = pd.DataFrame({"scheduled_departure": ["2025-12-19 19:45"]})  # a Friday
    out = add_time_features(row)
    assert out.loc[0, ["dep_hour", "day_of_week", "month"]].tolist() == [19, 4, 12]


def test_time_split_is_chronological_and_complete(flights):
    split = time_split(flights)
    assert len(split.train) + len(split.validation) + len(split.test) == len(flights)
    assert split.train["scheduled_departure"].max() < split.validation["scheduled_departure"].min()
    assert split.validation["scheduled_departure"].max() < split.test["scheduled_departure"].min()


def test_best_f1_threshold_finds_the_separating_value():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    assert 0.3 < best_f1_threshold(y, scores) <= 0.7


# --- training and prediction ------------------------------------------------------------

def test_best_model_beats_the_baseline(trained):
    _, summary = trained
    assert summary["test"]["roc_auc"] > 0.65
    assert summary["test"]["roc_auc"] > summary["baseline_test"]["roc_auc"] + 0.1
    assert summary["test"]["f1"] > summary["baseline_test"]["f1"]


def test_probabilities_are_calibrated_on_average(trained):
    _, summary = trained
    assert summary["test"]["mean_predicted"] == pytest.approx(summary["test"]["delay_rate"], abs=0.04)


def test_training_writes_model_report_and_figures(trained):
    root, summary = trained
    assert (root / "models" / "delay_model.joblib").exists()
    saved = json.loads((root / "reports" / "metrics.json").read_text())
    assert saved["best_model"] == summary["best_model"]
    assert (root / "reports" / "model_report.md").read_text().startswith("# Model report")
    for name in ["delay_rate_by_hour", "roc_curves", "confusion_matrix", "feature_importance"]:
        assert (root / "reports" / "figures" / f"{name}.png").stat().st_size > 0


def test_previous_leg_delay_is_the_strongest_signal(trained):
    _, summary = trained
    assert summary["feature_importance"][0]["feature"] == "previous_leg_delay_min"


def test_prediction_is_a_probability_and_reacts_to_risk_factors(trained):
    root, _ = trained
    bundle = load_model(root / "models" / "delay_model.joblib")
    calm = {
        "scheduled_departure": "2025-06-10 06:10",
        "airline": "CARRIER_A",
        "origin": "IST",
        "destination": "ESB",
        "aircraft_type": "A321neo",
        "distance_km": airport_distance_km("IST", "ESB"),
        "origin_hourly_departures": 2,
        "weather_severity": 0.05,
        "previous_leg_delay_min": 0,
    }
    stormy = calm | {"scheduled_departure": "2025-12-19 21:30", "weather_severity": 0.9,
                     "previous_leg_delay_min": 60, "origin_hourly_departures": 8}
    low, high = predict_delay(bundle, calm), predict_delay(bundle, stormy)
    assert 0.0 <= low["probability"] <= 1.0 and 0.0 <= high["probability"] <= 1.0
    assert high["probability"] > low["probability"]
    assert high["risk"] == "HIGH"


def test_prediction_rejects_incomplete_input(trained):
    root, _ = trained
    bundle = load_model(root / "models" / "delay_model.joblib")
    with pytest.raises(ValueError, match="previous_leg_delay_min"):
        predict_delay(bundle, {"scheduled_departure": "2025-06-10 06:10", "origin": "IST"})


@pytest.mark.parametrize(
    ("probability", "threshold", "expected"),
    [(0.10, 0.30, "LOW"), (0.35, 0.30, "MEDIUM"), (0.60, 0.30, "HIGH"), (0.55, 0.60, "LOW"), (0.65, 0.60, "HIGH")],
)
def test_risk_levels(probability, threshold, expected):
    assert risk_level(probability, threshold) == expected
