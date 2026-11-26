"""Figures written next to the metrics file."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from exoplanet_clf.models import score_predictions


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
        }
    )


def save_roc(curves: list[tuple[str, np.ndarray, np.ndarray]], path: Path) -> None:
    _style()
    figure, axis = plt.subplots(figsize=(6.2, 4.6))
    for name, y_true, probability in curves:
        false_positive_rate, true_positive_rate, _ = roc_curve(y_true, probability)
        auc = score_predictions(pd.Series(y_true), (probability >= 0.5).astype(int), probability)[
            "roc_auc"
        ]
        axis.plot(false_positive_rate, true_positive_rate, label=f"{name}  AUC {auc:.3f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#9aa0a6", linewidth=1)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("Transit classification")
    axis.legend(frameon=False, loc="center right")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


FEATURE_LABELS = {
    "tce_period": "Orbital period",
    "tce_duration": "Transit duration",
    "tce_depth": "Transit depth",
    "tce_impact": "Impact parameter",
    "tce_model_snr": "Catalog signal-to-noise",
    "tce_sradius": "Stellar radius",
    "Rp_est": "Estimated planet radius",
}


def save_importances(names: list[str], values: np.ndarray, path: Path) -> None:
    _style()
    labels = [FEATURE_LABELS.get(name, name) for name in names]
    order = np.argsort(values)
    figure, axis = plt.subplots(figsize=(6.8, 4.2))
    axis.barh(np.array(labels)[order], values[order], color="#1f4e79")
    axis.set_xlabel("Impurity importance")
    axis.set_title("Random forest feature importance")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_confusion(matrix: list[list[int]], path: Path, title: str) -> None:
    _style()
    values = np.array(matrix)
    figure, axis = plt.subplots(figsize=(4.6, 4.2))
    image = axis.imshow(values, cmap="Blues")
    axis.set_xticks([0, 1], ["False positive", "Planet-like"])
    axis.set_yticks([0, 1], ["False positive", "Planet-like"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("KOI disposition")
    axis.set_title(title)
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{values[row, column]:,}", ha="center", va="center", color="black")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def save_radius_hist(radius: pd.Series, path: Path) -> None:
    _style()
    clipped = radius.replace([np.inf, -np.inf], np.nan).dropna()
    clipped = clipped[(clipped > 0) & (clipped < 40)]
    figure, axis = plt.subplots(figsize=(6.6, 4.2))
    axis.hist(clipped, bins=60, color="#1f4e79", edgecolor="white", linewidth=0.3)
    for boundary in (1.25, 2.0, 4.0):
        axis.axvline(boundary, color="#b85c38", linewidth=1)
    axis.legend(
        handles=[
            plt.Line2D([0], [0], color="#b85c38", label="1.25, 2, and 4 Earth radii")
        ],
        frameon=False,
        loc="upper right",
    )
    axis.set_xlabel("Planet radius from transit depth (Earth radii)")
    axis.set_ylabel("Joined signals")
    axis.set_title("Radius distribution of the joined catalog")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
