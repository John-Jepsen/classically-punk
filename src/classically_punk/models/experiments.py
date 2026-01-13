"""
Experiment helpers for model evaluation and reporting.

Includes cross-validation with confidence intervals, calibration,
thresholding, and confusion-matrix reporting.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV


@dataclass(frozen=True)
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def prepare_features(
    df: pd.DataFrame,
    target_col: str = "label",
    id_cols: Iterable[str] = ("track_id",),
    path_col: str = "path",
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    exclude = {target_col, path_col, *id_cols}
    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols]
    y = df[target_col]
    return X, y, feature_cols


def compute_class_weights(y: pd.Series) -> Dict[str, float]:
    counts = y.value_counts().to_dict()
    total = len(y)
    num_classes = len(counts)
    return {cls: total / (num_classes * count) for cls, count in counts.items()}


def compute_sample_weights(y: pd.Series) -> np.ndarray:
    weights = compute_class_weights(y)
    return y.map(weights).to_numpy()


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> SplitData:
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    val_relative = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_relative,
        random_state=random_state,
        stratify=y_temp,
    )
    return SplitData(X_train, X_val, X_test, y_train, y_val, y_test)


def _fit_with_sample_weight(model, X, y, sample_weight: np.ndarray | None):
    if sample_weight is None:
        return model.fit(X, y)
    if isinstance(model, Pipeline):
        last_step = model.steps[-1][0]
        return model.fit(X, y, **{f"{last_step}__sample_weight": sample_weight})
    sig = inspect.signature(model.fit)
    if "sample_weight" in sig.parameters:
        return model.fit(X, y, sample_weight=sample_weight)
    return model.fit(X, y)


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    random_state: int = 42,
) -> Dict[str, object]:
    kfold = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    acc_scores: List[float] = []
    f1_scores: List[float] = []

    for train_idx, test_idx in kfold.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        sample_weight = compute_sample_weights(y_train)

        estimator = clone(model)
        _fit_with_sample_weight(estimator, X_train, y_train, sample_weight)

        y_pred = estimator.predict(X_test)
        acc_scores.append(float(accuracy_score(y_test, y_pred)))
        f1_scores.append(float(f1_score(y_test, y_pred, average="macro")))

    acc_stats = _summarize_scores(acc_scores)
    f1_stats = _summarize_scores(f1_scores)

    return {
        "accuracy": acc_stats,
        "macro_f1": f1_stats,
        "folds": cv,
        "accuracy_per_fold": acc_scores,
        "macro_f1_per_fold": f1_scores,
    }


def _summarize_scores(values: List[float], confidence: float = 0.95) -> Dict[str, float]:
    arr = np.array(values, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    ci_low, ci_high = _confidence_interval(arr, confidence=confidence)
    return {
        "mean": mean,
        "std": std,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def _confidence_interval(values: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
    n = len(values)
    if n <= 1:
        return float(values.mean()), float(values.mean())
    mean = values.mean()
    sem = stats.sem(values)
    t_val = stats.t.ppf((1 + confidence) / 2.0, n - 1)
    margin = t_val * sem
    return float(mean - margin), float(mean + margin)


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray, labels: List[str]) -> Dict[str, object]:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    per_class_f1 = {cls: report[cls]["f1-score"] for cls in labels}
    hard_genres = sorted(per_class_f1.items(), key=lambda x: x[1])
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "per_class_f1": per_class_f1,
        "hard_genres": hard_genres,
        "report": report,
    }


def compute_thresholds(
    probs: np.ndarray,
    y_true: pd.Series,
    classes: List[str],
    min_threshold: float = 0.1,
    max_threshold: float = 0.9,
    steps: int = 81,
) -> Dict[str, float]:
    thresholds: Dict[str, float] = {}
    y_true_arr = y_true.to_numpy()
    grid = np.linspace(min_threshold, max_threshold, steps)
    for idx, cls in enumerate(classes):
        y_bin = (y_true_arr == cls).astype(int)
        best_f1 = -1.0
        best_t = 0.5
        for t in grid:
            y_pred = (probs[:, idx] >= t).astype(int)
            score = f1_score(y_bin, y_pred, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds[cls] = best_t
    return thresholds


def predict_with_thresholds(
    probs: np.ndarray,
    classes: List[str],
    thresholds: Dict[str, float],
) -> np.ndarray:
    adj = np.zeros_like(probs)
    for idx, cls in enumerate(classes):
        thresh = thresholds.get(cls, 0.5)
        adj[:, idx] = probs[:, idx] / max(thresh, 1e-6)
    best_idx = adj.argmax(axis=1)
    return np.array([classes[i] for i in best_idx])


def calibrate_model(model, X_val: pd.DataFrame, y_val: pd.Series, method: str) -> CalibratedClassifierCV:
    calibrated = CalibratedClassifierCV(model, method=method, cv="prefit")
    calibrated.fit(X_val, y_val)
    return calibrated


def calibration_log_loss(model, X: pd.DataFrame, y: pd.Series, labels: List[str]) -> float:
    probs = model.predict_proba(X)
    return float(log_loss(y, probs, labels=labels))
