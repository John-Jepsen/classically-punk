import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from classically_punk.models.experiments import (
    compute_thresholds,
    predict_with_thresholds,
    evaluate_predictions,
    cross_validate_model,
)


def test_thresholds_and_predictions():
    classes = ["a", "b"]
    probs = np.array([[0.8, 0.2], [0.4, 0.6], [0.55, 0.45]])
    y_true = pd.Series(["a", "b", "a"])

    thresholds = compute_thresholds(probs, y_true, classes, min_threshold=0.3, max_threshold=0.7, steps=5)
    preds = predict_with_thresholds(probs, classes, thresholds)
    metrics = evaluate_predictions(y_true, preds, classes)

    assert set(thresholds.keys()) == set(classes)
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_cross_validate_model_runs():
    df = pd.DataFrame(
        {
            "label": ["a"] * 10 + ["b"] * 10,
            "f1": list(range(20)),
            "f2": list(reversed(range(20))),
        }
    )
    X = df[["f1", "f2"]]
    y = df["label"]

    model = Pipeline([("scale", StandardScaler()), ("logreg", LogisticRegression(max_iter=200))])
    report = cross_validate_model(model, X, y, cv=2, random_state=0)

    assert "accuracy" in report
    assert "macro_f1" in report
