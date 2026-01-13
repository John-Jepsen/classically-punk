"""
Linear regression baseline for genre classification.

Uses multi-output linear regression to predict one-hot genre indicators from
multi-variable audio features.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _split_features_targets(
    df: pd.DataFrame, target_col: str = "label", id_cols: Iterable[str] = ("track_id",)
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")

    exclude = {target_col, "path", *id_cols}
    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols]
    y = pd.get_dummies(df[target_col], prefix=target_col)
    target_cols = list(y.columns)
    return X, y, feature_cols, target_cols


def train_linear_regression_baseline(
    df: pd.DataFrame,
    target_col: str = "label",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Train a scaled multi-output linear regression model on features.

    Returns the fitted pipeline, X_test, y_test, and target column names.
    """
    X, y, _, target_cols = _split_features_targets(df, target_col=target_col)
    stratify = df[target_col] if df[target_col].nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("linreg", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test, target_cols


def evaluate_linear_regression(model, X_test: pd.DataFrame, y_test: pd.DataFrame) -> dict:
    """
    Evaluate a fitted linear regression model against one-hot targets.
    """
    y_pred = model.predict(X_test)
    y_true = y_test.values

    r2_overall = float(r2_score(y_true, y_pred, multioutput="uniform_average"))
    r2_per_target = {
        col: float(r2_score(y_true[:, idx], y_pred[:, idx])) for idx, col in enumerate(y_test.columns)
    }
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

    # Convert to hard class predictions for a simple accuracy proxy.
    y_true_idx = np.argmax(y_true, axis=1)
    y_pred_idx = np.argmax(y_pred, axis=1)
    accuracy = float(np.mean(y_true_idx == y_pred_idx))

    return {
        "r2_overall": r2_overall,
        "r2_per_target": r2_per_target,
        "rmse": rmse,
        "argmax_accuracy": accuracy,
    }
