# Flight Delay Prediction

[![CI](https://github.com/altanrm/flight-delay-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/altanrm/flight-delay-prediction/actions/workflows/ci.yml)

This model predicts whether a flight will leave the gate 15 or more minutes late, which is how the industry defines a delay. It only uses information that is known before departure. An operations team could use the score to spot risky departures early and plan crews, gates and connections around them.

What I cared about most was an honest evaluation, not a big number. Nothing from after departure goes into the model, the model is tested on flights that come later in time than the ones it learned from, and the decision threshold is picked without looking at the test data.

The trained model also runs as a REST API (FastAPI, Docker). The API checks its inputs and watches for data drift: it compares the flights it receives with the training data and warns when they stop looking alike.

**About the data:** the flights are synthetic. They come from a documented generator in `src/flight_delay/data.py` with made-up carriers (`CARRIER_A/B/C`), so the results describe this pipeline, not a real airline. A real data set with the same columns can be used instead (see [Using real data](#using-real-data)).

## Results

Two years of flights (100,000 departures, 24% of them delayed), split by date:

| Period | Dates | Flights | Used for |
|---|---|---:|---|
| Train | Jan 2024 – Mar 2025 | 60,000 | fitting the models |
| Validation | Mar 2025 – Jun 2025 | 15,000 | choosing the model and the threshold |
| Test | Jul 2025 – Dec 2025 | 25,000 | one final evaluation, used only once |

Models compared on the validation period:

| Model | ROC-AUC | Average precision |
|---|---:|---:|
| Baseline (same score for every flight) | 0.500 | 0.226 |
| Logistic regression | 0.750 | 0.526 |
| Random forest | 0.743 | 0.516 |
| Gradient boosting | 0.745 | 0.518 |

The final model on the test period (trained again on train + validation, threshold 0.21):

| Metric | Logistic regression | Baseline (flag every flight) |
|---|---:|---:|
| ROC-AUC | 0.754 | 0.500 |
| Precision | 0.407 | 0.256 |
| Recall | 0.730 | 1.000 |
| F1 | 0.523 | 0.407 |

In plain words: the model catches 73% of the delayed departures, and when it raises a flag the flight really is late 41% of the time, compared with 26% if you flagged every flight. The probabilities are also well calibrated, so a "30%" score means that roughly 3 out of 10 such flights leave late.

The simplest model won. The tree models weren't better on validation, so I kept logistic regression: it's faster, easier to explain, and its coefficients can be checked by someone who knows the domain.

| | |
|---|---|
| ![Delay rate by hour](reports/figures/delay_rate_by_hour.png) | ![ROC curves](reports/figures/roc_curves.png) |
| ![Feature importance](reports/figures/feature_importance.png) | ![Confusion matrix](reports/figures/confusion_matrix.png) |

Every training run writes a full report to [`reports/model_report.md`](reports/model_report.md).

## Running it

You need Python 3.10 or newer.

```bash
git clone https://github.com/altanrm/flight-delay-prediction.git
cd flight-delay-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

python -m flight_delay.data --out data/flights.csv     # 1. create the data set (about 1 s)
python -m flight_delay.train --data data/flights.csv   # 2. train, compare, evaluate (about 15 s)
pytest -q                                              # 3. run the 35 tests
```

Predicting a single flight:

```bash
python -m flight_delay.predict --departure "2025-12-19 19:45" --origin IST --destination LHR \
    --airline CARRIER_B --previous-delay 35 --weather 0.6 --congestion 6
```

```text
Flight IST -> LHR at 2025-12-19 19:45 (2488 km)
Delay probability : 85.9%
Risk level        : HIGH (decision threshold 21%)
Model             : Logistic regression, trained on 2024-01-01 to 2025-06-30 (75,000 flights)
```

The risk level is LOW below the threshold, MEDIUM when the flight is flagged but still more likely to be on time, and HIGH when it is more likely to be late. Distance is calculated from airport coordinates, so only `--departure`, `--origin` and `--destination` are required.

## The API

```bash
python -m flight_delay.service          # docs at http://localhost:8000/docs
```

| Method | Path | What it does |
|---|---|---|
| POST | `/predict` | one flight -> probability, decision and risk level |
| POST | `/predict/batch` | up to 1,000 flights in one request |
| GET | `/model` | model name, threshold, training period and test metrics |
| GET | `/monitoring` | drift of recent inputs compared with the training data |
| GET | `/health` | liveness check |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "scheduled_departure": "2025-12-19T19:45:00", "airline": "CARRIER_B", "origin": "IST", "destination": "LHR",
  "previous_leg_delay_min": 35, "weather_severity": 0.6, "origin_hourly_departures": 6}'
```

```json
{"probability": 0.8588, "delayed": true, "risk": "HIGH"}
```

Requests are checked before they reach the model. Unknown carriers or aircraft types, impossible values (weather above 1, negative delays), the same origin and destination, and unknown airports without a distance get an HTTP 422 with a reason, for example `"unknown airport XYZ: provide distance_km"`. A model that is fed nonsense still returns a confident-looking number, which is why this check matters.

The Docker image creates the data and trains the model while it is being built, so it runs without any files from your computer:

```bash
docker build -t flight-delay-api .
docker run -p 8000:8000 flight-delay-api
```

## Watching for drift

A model only knows the world it was trained on. If the flights it sees start to look different (a winter storm, a new route, a bug in an upstream system), its predictions can quietly go wrong. When the model is trained, the distribution of every input is saved with it. The API keeps the last 5,000 requests, and `/monitoring` compares them with that profile using the Population Stability Index (below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 significant). It also shows how often the model flags delays compared with the test period.

You can try it without the API:

```bash
python -m flight_delay.drift --scenario winter-storm
```

```text
Scenario 'winter-storm': 2000 flights, overall status: DRIFT
  weather_severity         PSI  7.561  significant
  previous_leg_delay_min   PSI  1.733  significant
  dep_hour                 PSI  0.005  stable
  aircraft_type            PSI  0.004  stable
  origin                   PSI  0.003  stable
  distance_km              PSI  0.003  stable
  origin_hourly_departures PSI  0.002  stable
  airline                  PSI  0.000  stable
```

With `--scenario normal` every input stays below 0.01. A drift alert means it's time to check the model against recent outcomes and retrain it if needed.

## How it works

```mermaid
flowchart LR
    A[Flight records CSV] --> B[Validate columns]
    B --> C[Split by date<br/>train / validation / test]
    C --> D[Pipeline:<br/>time features -> one-hot + scaling -> model]
    D --> E[Compare models<br/>on validation ROC-AUC]
    E --> F[Pick the F1-best threshold<br/>on validation]
    F --> G[Train again on train + validation]
    G --> H[Evaluate once on test]
    H --> I[delay_model.joblib<br/>metrics.json, report, figures]
```

The inputs, all known before departure: scheduled departure time, airline, origin, destination, aircraft type, distance, number of departures from the origin in the same hour, weather severity at the origin, and how late the incoming aircraft is.

Some decisions behind it:

- `departure_delay_min` is the thing being predicted, so it is never an input. A test makes sure no column from after departure can reach the model.
- The split is by date, not random. A random split would let the model learn from November to predict October. Splitting by date is how the model would really be used: trained on the past, applied to the future.
- Feature engineering, encoding and the model are saved together as one scikit-learn `Pipeline`, so predictions go through exactly the same steps as training. Unknown categories, like a new route, are ignored instead of crashing.
- The threshold is chosen on the validation period, not set to 0.5. With only a quarter of flights delayed, 0.5 would miss most delays.
- I didn't use class weighting, because it would push the probabilities away from reality. The threshold already deals with the imbalance.
- Feature importance is measured by shuffling one input at a time and seeing how much the test ROC-AUC drops. The delay of the incoming aircraft is by far the strongest signal, followed by the time of day and the weather.
- Accuracy isn't the headline metric. A model that always says "on time" is about 75% accurate and completely useless.

## Project layout

```text
src/flight_delay/
├── data.py       synthetic generator, airport table, CSV loader with checks
├── features.py   time features and the preprocessing pipeline
├── train.py      split, model comparison, threshold, final evaluation, report
├── predict.py    load the saved model and score one flight (CLI)
├── service.py    REST API: validation, single and batch prediction, monitoring
├── drift.py      reference profile, PSI drift report, drift simulation
└── plots.py      report figures
tests/            35 tests: data, leakage, split order, calibration, training, API, drift
reports/          generated report, metrics.json and figures
Dockerfile        builds an image that trains the model and serves it
```

GitHub Actions runs the tests and an end-to-end run on Python 3.11 and 3.12, then builds the Docker image and smoke-tests it.

## Using real data

Any CSV with these columns works with `python -m flight_delay.train --data your_file.csv`:

`scheduled_departure, airline, origin, destination, aircraft_type, distance_km, origin_hourly_departures, weather_severity, previous_leg_delay_min, is_delayed`

The US Bureau of Transportation Statistics publishes on-time data for every domestic US flight, and it can be mapped to these columns. The incoming delay comes from the previous flight of the same aircraft, and weather severity can be built from historical METAR reports.

## Limitations and next steps

- The synthetic data follows a known pattern, so the scores show that the pipeline works, not how well real delays can be predicted.
- Weather is one daily number per airport. Hourly METAR data (wind, visibility, thunderstorms) would be more realistic.
- The API keeps recent requests in memory. In production they would go to a database, and predictions would also be compared with what really happened.
- Things I'd like to add: validation over several time periods, automatic retraining when drift is detected, and running it on a cloud service such as AWS App Runner or ECS.

## How this was made

This is a personal project. I chose the problem it solves and decided what it should do, based on the areas I want to work in. I built it with help from Claude (Anthropic's AI assistant): we talked through the design and exchanged ideas as the project moved forward, and I got Claude's help with the code and tests wherever I needed it, which in practice was a large part of them. Every change is built and tested automatically on GitHub Actions. If something looks wrong or you have a question, feel free to open an issue.

## License

MIT, see [LICENSE](LICENSE).
