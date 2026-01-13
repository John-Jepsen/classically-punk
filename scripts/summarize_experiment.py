#!/usr/bin/env python
"""Summarize a run_experiments output directory into a markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/experiment_summary.md"))
    args = parser.parse_args()

    config = json.loads((args.run_dir / "config.json").read_text())
    cv = json.loads((args.run_dir / "cv_report.json").read_text())
    val_scores = json.loads((args.run_dir / "val_scores.json").read_text())
    val_metrics = json.loads((args.run_dir / "val_metrics.json").read_text())
    test_metrics = json.loads((args.run_dir / "test_metrics.json").read_text())
    tuning = json.loads((args.run_dir / "tuning_results.json").read_text())
    calibration = json.loads((args.run_dir / "calibration.json").read_text())

    cv_rows = []
    for name, report in cv.items():
        acc = report["accuracy"]
        f1 = report["macro_f1"]
        cv_rows.append(
            [
                name,
                f"{acc['mean']:.3f}",
                f"[{acc['ci_low']:.3f}, {acc['ci_high']:.3f}]",
                f"{f1['mean']:.3f}",
                f"[{f1['ci_low']:.3f}, {f1['ci_high']:.3f}]",
            ]
        )

    hard = test_metrics.get("hard_genres", [])
    hard_rows = [[name, f"{score:.3f}"] for name, score in hard[:5]]

    report = [
        "# Experiment Summary",
        "",
        f"Run: `{args.run_dir}`",
        f"Best model: **{config['best_model']}**",
        f"Calibration: **{config['best_calibration']}**",
        "",
        "## Cross-validation (5-fold, 95% CI)",
        _table(cv_rows, ["Model", "Acc mean", "Acc CI", "F1 mean", "F1 CI"]),
        "",
        "## Hyperparameter tuning",
        _table(
            [[name, json.dumps(values["best_params"]) or "{}", str(values["best_score"])] for name, values in tuning.items()],
            ["Model", "Best params", "Best CV score"],
        ),
        "",
        "## Calibration (validation log loss)",
        _table([[k, f"{v:.4f}"] for k, v in calibration.items()], ["Method", "Log loss"]),
        "",
        "## Validation metrics (thresholded)",
        f"- Accuracy: {val_metrics['accuracy']:.3f}",
        f"- Macro F1: {val_metrics['macro_f1']:.3f}",
        "",
        "## Test metrics (thresholded)",
        f"- Accuracy: {test_metrics['accuracy']:.3f}",
        f"- Macro F1: {test_metrics['macro_f1']:.3f}",
        "",
        "## Hard genres (lowest F1)",
        _table(hard_rows, ["Genre", "F1"]),
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(report))
    print(f"Wrote summary to {args.output}")


if __name__ == "__main__":
    main()
