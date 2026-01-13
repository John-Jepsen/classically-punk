#!/usr/bin/env python
"""
Train and evaluate the multi-output linear regression baseline.

Example:
  PYTHONPATH=src python scripts/train_linear_regression.py \
    --features data_samples/spotify_features.csv \
    --output outputs/linear_regression_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from classically_punk.data.cleaning import clean_feature_frame
from classically_punk.models.linear_regression import (
    evaluate_linear_regression,
    train_linear_regression_baseline,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the linear regression baseline.")
    parser.add_argument("--features", type=Path, required=True, help="CSV with features + label")
    parser.add_argument("--output", type=Path, default=Path("outputs/linear_regression_metrics.json"))
    parser.add_argument("--target-col", default="label")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.features)
    if not args.no_clean:
        df, stats = clean_feature_frame(
            df,
            label_col=args.target_col,
            path_col="path",
            id_cols=["track_id"],
        )
        print(
            "Cleaned features: "
            f"rows_in={stats.rows_in} rows_out={stats.rows_out} "
            f"dropped_duplicates={stats.dropped_duplicates} "
            f"dropped_missing_label={stats.dropped_missing_label} "
            f"dropped_missing_path={stats.dropped_missing_path} "
            f"imputed_values={stats.imputed_values}"
        )

    model, X_test, y_test, target_cols = train_linear_regression_baseline(
        df,
        target_col=args.target_col,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    metrics = evaluate_linear_regression(model, X_test, y_test)
    metrics["target_cols"] = target_cols

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2))
    print(f"Wrote metrics to {args.output}")


if __name__ == "__main__":
    main()
