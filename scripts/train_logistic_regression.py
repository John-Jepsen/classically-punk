#!/usr/bin/env python
"""
Train and evaluate the multinomial logistic regression baseline.

Example:
  PYTHONPATH=src python scripts/train_logistic_regression.py \
    --features data_samples/gtzan_features.csv \
    --output outputs/logistic_regression_metrics.json \
    --report docs/logistic_regression_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from classically_punk.data.cleaning import clean_feature_frame
from classically_punk.models.baseline import evaluate_classifier, train_baseline_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the logistic regression baseline.")
    parser.add_argument("--features", type=Path, required=True, help="CSV with features + label")
    parser.add_argument("--output", type=Path, default=Path("outputs/logistic_regression_metrics.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/logistic_regression_report.md"))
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

    clf, X_test, y_test = train_baseline_classifier(
        df,
        target_col=args.target_col,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    metrics = evaluate_classifier(clf, X_test, y_test)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2))

    args.report.parent.mkdir(parents=True, exist_ok=True)
    report_lines = [
        "# Logistic Regression Baseline Report",
        "",
        f"Source: `{args.features}`",
        f"Test size: {args.test_size}",
        f"Random state: {args.random_state}",
        "",
        "## Summary Metrics",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- Macro F1: {metrics['f1_macro']:.4f}",
        "",
        "## Classification Report",
        "```",
        metrics["report"],
        "```",
    ]
    args.report.write_text("\n".join(report_lines))

    print(f"Wrote metrics to {args.output}")
    print(f"Wrote report to {args.report}")


if __name__ == "__main__":
    main()
