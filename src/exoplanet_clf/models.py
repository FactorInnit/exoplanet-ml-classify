"""Train and score the classifiers from the notebook."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.25

# Random forest used for the printed classification report.
FOREST_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "max_depth": 12,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# Parameters selected by the notebook's RandomizedSearchCV (scoring F1, 4-fold, 12 draws).
TUNED_FOREST_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_leaf": 3,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}


def row_split(
    frame: pd.DataFrame,
    feature_columns: list[str],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified row split. The same star can appear on both sides."""
    train, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame["label"],
    )
    return train, test


def star_split(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out entire Kepler IDs so a star cannot sit in both splits."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_index, test_index = next(splitter.split(frame, frame["label"], groups=frame["kepid"]))
    return frame.iloc[train_index].copy(), frame.iloc[test_index].copy()


def make_forest(params: dict[str, Any] | None = None) -> RandomForestClassifier:
    return RandomForestClassifier(**(params or FOREST_PARAMS))


def make_mlp() -> MLPClassifier:
    return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=RANDOM_STATE)


def score_predictions(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    false_positives = int(matrix[0, 1])
    true_negatives = int(matrix[0, 0])
    negative_total = false_positives + true_negatives
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "average_precision": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": float(false_positives / negative_total) if negative_total else None,
        "confusion_matrix": matrix.tolist(),
        "n_test": int(len(y_true)),
    }


def fit_and_score(
    model,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    scale: bool = False,
) -> tuple[Any, dict[str, Any], np.ndarray]:
    x_train = train[feature_columns]
    x_test = test[feature_columns]
    if scale:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
    model.fit(x_train, train["label"])
    predicted = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]
    return model, score_predictions(test["label"], predicted, probability), probability


def snr_threshold_baseline(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, Any]:
    """Predict a planet when the catalog SNR exceeds a threshold fit on the training fold.

    The threshold is the training-fold quantile, on a 5% grid, with the highest accuracy.
    """
    quantiles = np.linspace(0.05, 0.95, 37)
    thresholds = np.quantile(train["tce_model_snr"], quantiles)
    best_threshold = float(thresholds[0])
    best_accuracy = -1.0
    for threshold in thresholds:
        accuracy = accuracy_score(train["label"], (train["tce_model_snr"] >= threshold).astype(int))
        if accuracy > best_accuracy:
            best_accuracy = float(accuracy)
            best_threshold = float(threshold)
    predicted = (test["tce_model_snr"] >= best_threshold).astype(int).to_numpy()
    # Rank by SNR so the baseline also has an ROC AUC.
    probability = test["tce_model_snr"].to_numpy(dtype=float)
    metrics = score_predictions(test["label"], predicted, probability)
    metrics["threshold"] = best_threshold
    metrics["train_accuracy"] = best_accuracy
    return metrics
