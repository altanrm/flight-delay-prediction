"""Flight data: a reproducible synthetic schedule generator and a validating CSV loader.

The synthetic data is generated from an explicit, documented delay mechanism so the
pipeline can be developed and tested without access to a proprietary data set. A real
data set with the same columns (see REQUIRED_COLUMNS) can be used instead.

Usage:
    python -m flight_delay.data --rows 100000 --out data/flights.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "is_delayed"
DELAY_THRESHOLD_MIN = 15  # industry convention: departing 15+ minutes late counts as delayed

# IATA code -> (latitude, longitude, has a cold winter)
AIRPORTS: dict[str, tuple[float, float, bool]] = {
    "IST": (41.2753, 28.7519, True),
    "SAW": (40.8986, 29.3092, True),
    "ESB": (40.1281, 32.9951, True),
    "ADB": (38.2924, 27.1570, False),
    "AYT": (36.8987, 30.8005, False),
    "FRA": (50.0379, 8.5622, True),
    "LHR": (51.4700, -0.4543, True),
    "CDG": (49.0097, 2.5479, True),
    "AMS": (52.3105, 4.7683, True),
    "MUC": (48.3537, 11.7750, True),
    "FCO": (41.8003, 12.2389, False),
    "DXB": (25.2532, 55.3657, False),
    "JFK": (40.6413, -73.7781, True),
}

HUB_ROUTES = ["SAW", "ESB", "ADB", "AYT", "FRA", "LHR", "CDG", "AMS", "MUC", "FCO", "DXB", "JFK"]
SECONDARY_ROUTES = [("SAW", "ESB"), ("SAW", "ADB"), ("SAW", "AYT"), ("SAW", "FRA"), ("SAW", "AMS")]
DOMESTIC = {"IST", "SAW", "ESB", "ADB", "AYT"}

# Fictional carriers. Their effect on delay odds is part of the synthetic mechanism only.
CARRIERS: dict[str, float] = {"CARRIER_A": 0.0, "CARRIER_B": 0.30, "CARRIER_C": -0.20}
CARRIER_SHARE = [0.55, 0.30, 0.15]

NARROW_BODY = ["A321neo", "B737-800", "A320"]
WIDE_BODY = ["A330-300", "B777-300ER", "B787-9"]
LONG_HAUL_KM = 3000.0

REQUIRED_COLUMNS = [
    "scheduled_departure",
    "airline",
    "origin",
    "destination",
    "aircraft_type",
    "distance_km",
    "origin_hourly_departures",
    "weather_severity",
    "previous_leg_delay_min",
    TARGET,
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points on Earth."""
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def airport_distance_km(origin: str, destination: str) -> float:
    lat1, lon1, _ = AIRPORTS[origin]
    lat2, lon2, _ = AIRPORTS[destination]
    return round(haversine_km(lat1, lon1, lat2, lon2), 1)


def route_table() -> pd.DataFrame:
    """All directed routes with distance and relative frequency (domestic routes fly more often)."""
    pairs = [("IST", d) for d in HUB_ROUTES] + list(SECONDARY_ROUTES)
    pairs += [(d, o) for o, d in pairs]
    rows = []
    for origin, destination in pairs:
        domestic = origin in DOMESTIC and destination in DOMESTIC
        weight = (3.0 if domestic else 1.5) * (2.0 if "IST" in (origin, destination) else 1.0)
        rows.append((origin, destination, airport_distance_km(origin, destination), weight))
    table = pd.DataFrame(rows, columns=["origin", "destination", "distance_km", "weight"])
    table["weight"] /= table["weight"].sum()
    return table


def _weather_table(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Daily weather severity (0 = calm, 1 = severe) per airport, shared by all flights that day."""
    frames = []
    for code, (_, _, cold_winter) in AIRPORTS.items():
        severity = rng.beta(1.2, 7.0, size=len(dates))
        months = dates.month.to_numpy()
        if cold_winter:
            severity += np.where(np.isin(months, [12, 1, 2]), 0.20 * rng.random(len(dates)), 0.0)
        severity += np.where(np.isin(months, [6, 7, 8]), 0.10 * rng.random(len(dates)), 0.0)
        severity += np.where(rng.random(len(dates)) < 0.03, 0.5, 0.0)  # occasional storm or snow day
        frames.append(pd.DataFrame({"origin": code, "date": dates, "weather_severity": np.clip(severity, 0, 1)}))
    return pd.concat(frames, ignore_index=True)


def generate_flights(n_rows: int = 100_000, first_year: int = 2024, years: int = 2, seed: int = 42) -> pd.DataFrame:
    """Creates a synthetic departure schedule with realistic delay drivers.

    Two years by default, so the model sees every month at least once before it is
    tested on the last months of the period.

    Delay mechanism (log-odds of a 15+ minute delay) increases with: later departure hour
    (delays build up during the day), airport congestion, bad weather, a late inbound
    aircraft, summer and December peaks, Friday/Sunday traffic and long-haul operations.
    """
    rng = np.random.default_rng(seed)
    routes = route_table()

    route_idx = rng.choice(len(routes), size=n_rows, p=routes["weight"].to_numpy())
    hours = np.arange(5, 24)
    hour_weights = np.array([2, 6, 8, 7, 5, 4, 4, 5, 6, 6, 5, 5, 6, 7, 7, 6, 5, 4, 3], dtype=float)
    hour = rng.choice(hours, size=n_rows, p=hour_weights / hour_weights.sum())
    minute = rng.choice(np.arange(0, 60, 5), size=n_rows)
    dates = pd.date_range(f"{first_year}-01-01", f"{first_year + years - 1}-12-31", freq="D")
    day = rng.integers(0, len(dates), size=n_rows)

    df = routes.iloc[route_idx][["origin", "destination", "distance_km"]].reset_index(drop=True)
    df.insert(
        0,
        "scheduled_departure",
        dates[0]
        + pd.to_timedelta(day, unit="D")
        + pd.to_timedelta(hour, unit="h")
        + pd.to_timedelta(minute, unit="m"),
    )
    df.insert(1, "airline", rng.choice(list(CARRIERS), size=n_rows, p=CARRIER_SHARE))
    long_haul = df["distance_km"].to_numpy() > LONG_HAUL_KM
    df["aircraft_type"] = np.where(long_haul, rng.choice(WIDE_BODY, size=n_rows), rng.choice(NARROW_BODY, size=n_rows))

    slot = df["scheduled_departure"].dt.floor("h")
    df["origin_hourly_departures"] = df.groupby(["origin", slot])["origin"].transform("size")

    df["date"] = df["scheduled_departure"].dt.normalize()
    df = df.merge(_weather_table(dates, rng), on=["origin", "date"], how="left").drop(columns="date")

    weather = df["weather_severity"].to_numpy()
    hours_after_six = np.clip(hour - 6, 0, None)
    inbound_scale = 3.0 + 0.9 * hours_after_six + 30.0 * weather
    df["previous_leg_delay_min"] = np.clip(np.round(rng.exponential(inbound_scale) - 4.0), 0, 240).astype(int)

    month = df["scheduled_departure"].dt.month.to_numpy()
    weekday = df["scheduled_departure"].dt.dayofweek.to_numpy()
    congestion = df["origin_hourly_departures"].to_numpy()
    previous = df["previous_leg_delay_min"].to_numpy()

    logit = (
        -3.1
        + 0.07 * hours_after_six
        + 0.12 * (congestion - np.median(congestion))
        + 2.5 * weather
        + 0.04 * np.minimum(previous, 90)
        + df["airline"].map(CARRIERS).to_numpy()
        + np.where(np.isin(month, [7, 8]), 0.35, 0.0)
        + np.where(month == 12, 0.25, 0.0)
        + np.where(np.isin(weekday, [4, 6]), 0.15, 0.0)
        + np.where(long_haul, 0.10, 0.0)
    )
    delayed = rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logit))

    late_minutes = DELAY_THRESHOLD_MIN + rng.exponential(30.0 + 0.3 * previous)
    on_time_minutes = rng.integers(-10, DELAY_THRESHOLD_MIN, size=n_rows)
    df["departure_delay_min"] = np.where(delayed, np.round(late_minutes), on_time_minutes).astype(int)
    df[TARGET] = (df["departure_delay_min"] >= DELAY_THRESHOLD_MIN).astype(int)

    df["weather_severity"] = df["weather_severity"].round(3)
    return df.sort_values("scheduled_departure", ignore_index=True)


def load_flights(path: str | Path) -> pd.DataFrame:
    """Loads a flight CSV and checks that it has the columns and values the model needs."""
    df = pd.read_csv(path, parse_dates=["scheduled_departure"])
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")

    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    if len(df) < before:
        print(f"Dropped {before - len(df)} rows with missing values")

    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{path}: column '{TARGET}' must contain only 0 and 1")
    return df.sort_values("scheduled_departure", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic flight schedule with delays.")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--first-year", type=int, default=2024)
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/flights.csv"))
    args = parser.parse_args()

    df = generate_flights(args.rows, args.first_year, args.years, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} flights to {args.out} (delay rate {df[TARGET].mean():.1%})")


if __name__ == "__main__":
    main()
