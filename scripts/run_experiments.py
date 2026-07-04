#!/usr/bin/env python
"""
Run cross-validation, hyperparameter tuning, calibration, and evaluation.

Example:
  PYTHONPATH=src python scripts/run_experiments.py \
    --features data_samples/gtzan_features.csv \
    --output-dir outputs/runs \
    --models logreg,svm,gboost,xgboost \
    --cv-folds 5
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier

from classically_punk.data.cleaning import clean_feature_frame
from classically_punk.models.experiments import (
    calibration_log_loss,
    calibrate_model,
    compute_thresholds,
    evaluate_predictions,
    predict_with_thresholds,
    prepare_features,
    train_val_test_split,
    cross_validate_model,
    compute_sample_weights,
)


def _log_to_mlflow(
    args: argparse.Namespace,
    run_dir: Path,
    feature_cols: List[str],
    classes: List[str],
    cv_reports: Dict[str, object],
    tuning_results: Dict[str, object],
    val_scores: Dict[str, Dict[str, float]],
    best_name: str,
    best_calibration: str,
    calibration_scores: Dict[str, float],
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    calibrated,
    input_example: pd.DataFrame,
) -> None:
    import mlflow

    mlflow.set_experiment("classically_punk")
    with mlflow.start_run(run_name=run_dir.name):
        mlflow.set_tags({"git_sha": _git_sha(), "run_dir": str(run_dir)})
        mlflow.log_params(
            {
                "features": str(args.features),
                "n_features": len(feature_cols),
                "n_classes": len(classes),
                "seed": args.seed,
                "test_size": args.test_size,
                "val_size": args.val_size,
                "cv_folds": args.cv_folds,
                "models": ",".join(sorted(cv_reports)),
                "best_model": best_name,
                "best_calibration": best_calibration,
            }
        )

        for name, report in cv_reports.items():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tag("model", name)
                best_params = tuning_results[name]["best_params"]
                if best_params:
                    mlflow.log_params(best_params)
                for fold, (acc, f1) in enumerate(
                    zip(report["accuracy_per_fold"], report["macro_f1_per_fold"])
                ):
                    mlflow.log_metric("cv_accuracy", acc, step=fold)
                    mlflow.log_metric("cv_macro_f1", f1, step=fold)
                mlflow.log_metrics(
                    {
                        "cv_macro_f1_mean": report["macro_f1"]["mean"],
                        "cv_macro_f1_std": report["macro_f1"]["std"],
                        "val_macro_f1": val_scores[name]["macro_f1"],
                        "val_accuracy": val_scores[name]["accuracy"],
                    }
                )

        mlflow.log_metrics(
            {
                "calibration_log_loss_sigmoid": calibration_scores["sigmoid"],
                "calibration_log_loss_isotonic": calibration_scores["isotonic"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
                "test_accuracy": test_metrics["accuracy"],
            }
        )
        mlflow.log_artifacts(str(run_dir))
        mlflow.sklearn.log_model(
            calibrated,
            name="model",
            input_example=input_example,
        )


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True)
            .strip()
            .split("\n")[0]
        )
    except Exception:
        return "nogit"


def _run_id() -> str:
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{_git_sha()}"


def _model_registry(random_state: int) -> Dict[str, object]:
    return {
        "logreg": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        max_iter=2000,
                        solver="lbfgs",
                        multi_class="auto",
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "gboost": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.1,
            max_depth=6,
            random_state=random_state,
        ),
    }


def _param_grids() -> Dict[str, Dict[str, List[object]]]:
    return {
        "logreg": {"logreg__C": [0.1, 1.0, 10.0]},
        "svm": {"svm__C": [1.0, 10.0], "svm__gamma": ["scale", 0.1, 0.01]},
        "gboost": {
            "learning_rate": [0.05, 0.1],
            "max_depth": [4, 6],
            "max_iter": [200, 400],
        },
    }


def _maybe_add_xgboost(registry: Dict[str, object], grids: Dict[str, Dict[str, List[object]]], random_state: int):
    try:
        import xgboost as xgb
    except Exception:
        return

    registry["xgboost"] = xgb.XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=random_state,
        max_depth=6,
        learning_rate=0.1,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
    )
    grids["xgboost"] = {
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "n_estimators": [200, 400],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run experiments with CV, tuning, and calibration.")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--models", default="logreg,svm,gboost,xgboost")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--no-clean", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)

    df = pd.read_csv(args.features)
    if not args.no_clean:
        df, stats = clean_feature_frame(
            df,
            label_col="label",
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

    X, y, feature_cols = prepare_features(df, target_col="label", id_cols=["track_id"], path_col="path")
    classes = sorted(y.unique())
    label_to_idx = {label: idx for idx, label in enumerate(classes)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    y_encoded = y.map(label_to_idx)

    split = train_val_test_split(
        X,
        y_encoded,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
    )

    y_train_labels = y.loc[split.y_train.index]
    y_val_labels = y.loc[split.y_val.index]
    y_test_labels = y.loc[split.y_test.index]

    registry = _model_registry(args.seed)
    grids = _param_grids()
    _maybe_add_xgboost(registry, grids, args.seed)

    selected_models = [m.strip() for m in args.models.split(",") if m.strip()]
    registry = {k: v for k, v in registry.items() if k in selected_models}

    run_dir = args.output_dir / _run_id()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Cross-validation reports
    cv_reports: Dict[str, object] = {}
    for name, model in registry.items():
        cv_reports[name] = cross_validate_model(
            model,
            split.X_train,
            split.y_train,
            cv=args.cv_folds,
            random_state=args.seed,
        )

    # Hyperparameter tuning
    tuning_results: Dict[str, object] = {}
    val_scores: Dict[str, Dict[str, float]] = {}
    best_models: Dict[str, object] = {}

    for name, model in registry.items():
        grid = grids.get(name)
        if grid:
            search = GridSearchCV(
                model,
                grid,
                scoring="f1_macro",
                cv=args.cv_folds,
                n_jobs=None,
            )
            sample_weight = compute_sample_weights(split.y_train)
            if isinstance(model, Pipeline):
                last_step = model.steps[-1][0]
                fit_params = {f"{last_step}__sample_weight": sample_weight}
            else:
                fit_params = {"sample_weight": sample_weight}
            search.fit(split.X_train, split.y_train, **fit_params)
            best = search.best_estimator_
            tuning_results[name] = {
                "best_params": search.best_params_,
                "best_score": float(search.best_score_),
            }
        else:
            best = model
            _ = best.fit(split.X_train, split.y_train)
            tuning_results[name] = {"best_params": {}, "best_score": None}

        best_models[name] = best
        y_val_pred_idx = best.predict(split.X_val)
        y_val_pred = np.array([idx_to_label[idx] for idx in y_val_pred_idx])
        metrics = evaluate_predictions(y_val_labels, y_val_pred, classes)
        val_scores[name] = {
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
        }

    # Model selection rule: highest macro_f1, tie-breaker accuracy
    best_name = sorted(
        val_scores.items(),
        key=lambda item: (item[1]["macro_f1"], item[1]["accuracy"]),
        reverse=True,
    )[0][0]
    best_model = best_models[best_name]

    # Calibration selection
    calibrated_models = {}
    calibration_scores = {}
    for method in ["sigmoid", "isotonic"]:
        calibrated = calibrate_model(best_model, split.X_val, split.y_val, method=method)
        calibrated_models[method] = calibrated
        calibration_scores[method] = calibration_log_loss(
            calibrated, split.X_val, split.y_val, labels=list(range(len(classes)))
        )

    best_calibration = min(calibration_scores.items(), key=lambda x: x[1])[0]
    calibrated = calibrated_models[best_calibration]

    # Threshold optimization on validation
    val_probs = calibrated.predict_proba(split.X_val)
    thresholds = compute_thresholds(val_probs, y_val_labels, classes)
    val_pred_thresh = predict_with_thresholds(val_probs, classes, thresholds)

    # Test evaluation
    test_probs = calibrated.predict_proba(split.X_test)
    test_pred_thresh = predict_with_thresholds(test_probs, classes, thresholds)
    test_pred_idx = calibrated.predict(split.X_test)
    test_pred = np.array([idx_to_label[idx] for idx in test_pred_idx])

    val_metrics = evaluate_predictions(y_val_labels, val_pred_thresh, classes)
    test_metrics = evaluate_predictions(y_test_labels, test_pred_thresh, classes)

    val_cm = confusion_matrix(y_val_labels, val_pred_thresh, labels=classes)
    test_cm = confusion_matrix(y_test_labels, test_pred_thresh, labels=classes)

    # Save artifacts
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "features": str(args.features),
                "feature_cols": feature_cols,
                "classes": classes,
                "seed": args.seed,
                "test_size": args.test_size,
                "val_size": args.val_size,
                "models": selected_models,
                "best_model": best_name,
                "best_calibration": best_calibration,
            },
            indent=2,
        )
    )
    (run_dir / "cv_report.json").write_text(json.dumps(cv_reports, indent=2))
    (run_dir / "tuning_results.json").write_text(json.dumps(tuning_results, indent=2))
    (run_dir / "val_scores.json").write_text(json.dumps(val_scores, indent=2))
    (run_dir / "val_metrics.json").write_text(json.dumps(val_metrics, indent=2))
    (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    (run_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (run_dir / "calibration.json").write_text(json.dumps(calibration_scores, indent=2))

    np.savetxt(run_dir / "val_confusion_matrix.csv", val_cm, delimiter=",")
    np.savetxt(run_dir / "test_confusion_matrix.csv", test_cm, delimiter=",")

    joblib.dump(calibrated, run_dir / "model_calibrated.joblib")

    (run_dir / "LATEST.txt").write_text(str(run_dir))

    if args.mlflow:
        try:
            _log_to_mlflow(
                args,
                run_dir,
                feature_cols,
                classes,
                cv_reports,
                tuning_results,
                val_scores,
                best_name,
                best_calibration,
                calibration_scores,
                val_metrics,
                test_metrics,
                calibrated,
                input_example=split.X_val.iloc[:5],
            )
        except Exception as exc:
            print(f"MLflow logging skipped: {exc}")

    print(f"Run complete. Artifacts in {run_dir}")


if __name__ == "__main__":
    main()
