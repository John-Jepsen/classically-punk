import pandas as pd

from classically_punk.models.linear_regression import (
    evaluate_linear_regression,
    train_linear_regression_baseline,
)


def test_train_and_evaluate_linear_regression():
    data = []
    for i in range(20):
        data.append({"label": "rock", "feat_a": 1.0 + 0.1 * i, "feat_b": 0.2})
    for i in range(20):
        data.append({"label": "jazz", "feat_a": 0.2, "feat_b": 1.0 + 0.1 * i})

    df = pd.DataFrame(data)
    model, X_test, y_test, target_cols = train_linear_regression_baseline(
        df, target_col="label", test_size=0.25, random_state=0
    )
    metrics = evaluate_linear_regression(model, X_test, y_test)

    assert set(target_cols) == set(y_test.columns)
    assert 0.0 <= metrics["argmax_accuracy"] <= 1.0
    assert "r2_overall" in metrics
    assert "rmse" in metrics
