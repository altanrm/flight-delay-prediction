"""Report figures (static PNG, light background)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
BAR = SERIES[0]
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"])

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "font.size": 10,
        "legend.frameon": False,
        "legend.labelcolor": TEXT_PRIMARY,
    }
)


SOURCE_NOTE = "Synthetic flights from flight_delay.data (not real airline data)"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.01, 0.015, SOURCE_NOTE, color=TEXT_SECONDARY, fontsize=7.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def delay_rate_by_hour(df: pd.DataFrame, path: Path) -> None:
    rate = df.groupby(df["scheduled_departure"].dt.hour)["is_delayed"].mean() * 100
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(rate.index, rate.values, width=0.8, color=BAR, edgecolor=SURFACE, linewidth=1)
    ax.set_title("Delays build up during the day")
    ax.set_xlabel("Scheduled departure hour")
    ax.set_ylabel("Flights delayed 15+ min (%)")
    ax.set_xticks(rate.index)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for hour in (rate.index.min(), rate.index.max()):
        ax.annotate(f"{rate[hour]:.0f}%", (hour, rate[hour]), xytext=(0, 4), textcoords="offset points",
                    ha="center", color=TEXT_PRIMARY, fontsize=9)
    _save(fig, path)


def roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], path: Path) -> None:
    """curves: model name -> (false positive rate, true positive rate, AUC)."""
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color=REFERENCE, linewidth=1.2, label="Baseline (AUC 0.50)")
    for color, (name, (fpr, tpr, auc)) in zip(SERIES, curves.items()):
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC {auc:.3f})")
    ax.set_title("Validation ROC curves")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    _save(fig, path)


def confusion_matrix_plot(matrix: np.ndarray, threshold: float, path: Path) -> None:
    labels = ["On time", "Delayed"]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(matrix, cmap=SEQUENTIAL)
    total = matrix.sum()
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            dark_cell = value > matrix.max() * 0.55
            ax.text(j, i, f"{value:,}\n{value / total:.1%}", ha="center", va="center",
                    color=SURFACE if dark_cell else TEXT_PRIMARY, fontsize=10)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Test set, threshold {threshold:.2f}")
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, path)


def feature_importance(importance: pd.DataFrame, path: Path) -> None:
    """importance: columns feature, mean, std; sorted descending."""
    data = importance.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(data["feature"], data["mean"], xerr=data["std"], color=BAR, edgecolor=SURFACE, linewidth=1,
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 2})
    ax.set_title("What drives the prediction")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled (test set)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", colors=TEXT_PRIMARY)
    _save(fig, path)
