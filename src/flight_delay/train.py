"""Train, compare and evaluate flight delay classifiers.

The data is split by time: models learn from earlier flights and are judged on later ones,
which is how they would be used in operations. Model choice and decision threshold are
settled on the validation period; the test period is used exactly once, at the end.

Usage:
    python -m flight_delay.train --data data/flights.csv
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from . import plots
from .drift import build_reference
from .data import TARGET, load_flights
from .features import RAW_INPUT_COLUMNS, make_pipeline

RANDOM_STATE = 42
BASELINE_NAME = "Baseline (average rate)"


def candidate_models(quick: bool = False) -> dict:
    trees = 60 if quick else 300
    return {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Random forest": RandomForestClassifier(
            n_estimators=trees,
            max_depth=14,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=trees,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=RANDOM_STATE,
        ),
    }


@dataclass
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def time_split(df: pd.DataFrame, validation_fraction: float = 0.15, test_fraction: float = 0.25) -> TimeSplit:
    """Chronological split: every evaluation uses flights later than the training flights."""
    df = df.sort_values("scheduled_departure", ignore_index=True)
    times = df["scheduled_departure"]
    validation_start = times.quantile(1 - validation_fraction - test_fraction)
    test_start = times.quantile(1 - test_fraction)
    return TimeSplit(
        train=df[times < validation_start],
        validation=df[(times >= validation_start) & (times < test_start)],
        test=df[times >= test_start],
    )


def _xy(part: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    return part[RAW_INPUT_COLUMNS], part[TARGET].to_numpy()


def _period(part: pd.DataFrame) -> str:
    start, end = part["scheduled_departure"].min(), part["scheduled_departure"].max()
    return f"{start:%Y-%m-%d} to {end:%Y-%m-%d} ({len(part):,} flights)"


def evaluate(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "threshold": float(threshold),
        "flights": int(len(y_true)),
        "delay_rate": float(np.mean(y_true)),
        "mean_predicted": float(np.mean(probabilities)),
    }


def best_f1_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Decision threshold with the highest F1 score (chosen on validation data only)."""
    thresholds = np.round(np.linspace(0.05, 0.95, 91), 2)
    scores = [f1_score(y_true, (probabilities >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def train_and_evaluate(df: pd.DataFrame, models_dir: Path, reports_dir: Path, quick: bool = False) -> dict:
    split = time_split(df)
    x_train, y_train = _xy(split.train)
    x_val, y_val = _xy(split.validation)
    x_test, y_test = _xy(split.test)

    # 1. Compare candidates on the validation period
    validation_results: dict[str, dict] = {}
    validation_scores: dict[str, np.ndarray] = {}
    curves = {}
    baseline = make_pipeline(DummyClassifier(strategy="prior")).fit(x_train, y_train)
    baseline_scores = baseline.predict_proba(x_val)[:, 1]
    validation_results[BASELINE_NAME] = evaluate(y_val, baseline_scores, 0.5)
    # A constant score can only flag every flight or none; give it whichever scores better
    baseline_threshold = best_f1_threshold(y_val, baseline_scores)

    for name, estimator in candidate_models(quick).items():
        pipeline = make_pipeline(clone(estimator)).fit(x_train, y_train)
        scores = pipeline.predict_proba(x_val)[:, 1]
        validation_results[name] = evaluate(y_val, scores, 0.5)
        validation_scores[name] = scores
        fpr, tpr, _ = roc_curve(y_val, scores)
        curves[name] = (fpr, tpr, validation_results[name]["roc_auc"])
        print(f"  {name:<22} validation ROC-AUC {validation_results[name]['roc_auc']:.3f}")

    best_name = max(validation_scores, key=lambda n: validation_results[n]["roc_auc"])
    threshold = best_f1_threshold(y_val, validation_scores[best_name])

    # 2. Refit the winner on train + validation and evaluate once on the test period
    train_full = pd.concat([split.train, split.validation])
    x_full, y_full = _xy(train_full)
    final = make_pipeline(clone(candidate_models(quick)[best_name])).fit(x_full, y_full)
    test_scores = final.predict_proba(x_test)[:, 1]
    test_metrics = evaluate(y_test, test_scores, threshold)

    baseline_final = make_pipeline(DummyClassifier(strategy="prior")).fit(x_full, y_full)
    baseline_test = evaluate(y_test, baseline_final.predict_proba(x_test)[:, 1], baseline_threshold)
    matrix = confusion_matrix(y_test, (test_scores >= threshold).astype(int))

    # 3. Which inputs matter: shuffle one column at a time and measure the drop in ROC-AUC
    result = permutation_importance(
        final, x_test, y_test, scoring="roc_auc", n_repeats=3 if quick else 5, random_state=RANDOM_STATE
    )
    importance = (
        pd.DataFrame({"feature": RAW_INPUT_COLUMNS, "mean": result.importances_mean, "std": result.importances_std})
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )

    # 4. Save model, figures and reports
    models_dir.mkdir(parents=True, exist_ok=True)
    figures = reports_dir / "figures"
    plots.delay_rate_by_hour(df, figures / "delay_rate_by_hour.png")
    plots.roc_curves(curves, figures / "roc_curves.png")
    plots.confusion_matrix_plot(matrix, threshold, figures / "confusion_matrix.png")
    plots.feature_importance(importance, figures / "feature_importance.png")

    bundle = {
        "pipeline": final,
        "model_name": best_name,
        "threshold": threshold,
        "input_columns": RAW_INPUT_COLUMNS,
        "test_metrics": test_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_period": _period(train_full),
        # For monitoring after deployment: what the inputs looked like, and how often the model flagged
        "reference": build_reference(train_full[RAW_INPUT_COLUMNS]),
        "expected_flag_rate": float((test_scores >= threshold).mean()),
    }
    joblib.dump(bundle, models_dir / "delay_model.joblib")

    summary = {
        "periods": {
            "train": _period(split.train),
            "validation": _period(split.validation),
            "test": _period(split.test),
        },
        "validation": validation_results,
        "best_model": best_name,
        "threshold": threshold,
        "test": test_metrics,
        "baseline_test": baseline_test,
        "confusion_matrix": matrix.tolist(),
        "feature_importance": importance.round(4).to_dict(orient="records"),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    write_markdown_report(summary, reports_dir / "model_report.md")
    return summary


def write_markdown_report(summary: dict, path: Path) -> None:
    lines = [
        "# Model report",
        "",
        "Generated by `python -m flight_delay.train`.",
        "",
        "## Data split (chronological)",
        "",
        f"- Train: {summary['periods']['train']}",
        f"- Validation: {summary['periods']['validation']}",
        f"- Test: {summary['periods']['test']}",
        "",
        "## Model comparison (validation period)",
        "",
        "Ranking metrics, independent of any decision threshold. The model with the highest ROC-AUC is kept.",
        "",
        "| Model | ROC-AUC | Average precision |",
        "|---|---:|---:|",
    ]
    for name, m in summary["validation"].items():
        lines.append(f"| {name} | {m['roc_auc']:.3f} | {m['average_precision']:.3f} |")

    t, b = summary["test"], summary["baseline_test"]
    lines += [
        "",
        f"## Final model: {summary['best_model']} (test period)",
        "",
        f"Decision threshold {summary['threshold']:.2f}, chosen on the validation period to maximise F1.",
        "The baseline gives every flight the same score, so at its best F1 it flags every flight as delayed.",
        "",
        f"| Metric | {summary['best_model']} | {BASELINE_NAME} |",
        "|---|---:|---:|",
    ]
    for key, label in [("roc_auc", "ROC-AUC"), ("average_precision", "Average precision"), ("precision", "Precision"),
                       ("recall", "Recall"), ("f1", "F1"), ("accuracy", "Accuracy")]:
        lines.append(f"| {label} | {t[key]:.3f} | {b[key]:.3f} |")

    lines += ["", "## Most important inputs (permutation importance, test period)", ""]
    for row in summary["feature_importance"][:5]:
        lines.append(f"- `{row['feature']}`: ROC-AUC drops by {row['mean']:.3f} when shuffled")

    lines += [
        "",
        "## Figures",
        "",
        "![Delay rate by hour](figures/delay_rate_by_hour.png)",
        "![ROC curves](figures/roc_curves.png)",
        "![Confusion matrix](figures/confusion_matrix.png)",
        "![Feature importance](figures/feature_importance.png)",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate flight delay models.")
    parser.add_argument("--data", type=Path, default=Path("data/flights.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--quick", action="store_true", help="fewer trees, for smoke tests")
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(f"{args.data} not found. Create it with: python -m flight_delay.data --out {args.data}")

    df = load_flights(args.data)
    print(f"Loaded {len(df):,} flights from {args.data}")
    summary = train_and_evaluate(df, args.models_dir, args.reports_dir, quick=args.quick)

    t = summary["test"]
    print(f"\nBest model: {summary['best_model']} (threshold {summary['threshold']:.2f})")
    print(f"Test ROC-AUC {t['roc_auc']:.3f} | precision {t['precision']:.3f} | recall {t['recall']:.3f} | F1 {t['f1']:.3f}")
    print(f"Model saved to {args.models_dir / 'delay_model.joblib'}, report in {args.reports_dir / 'model_report.md'}")


if __name__ == "__main__":
    main()
