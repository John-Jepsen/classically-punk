# Modeling Pipeline

This project includes a reproducible training pipeline that enforces:

- Fixed random seeds.
- Stratified train/val/test splits.
- Cross-validation with confidence intervals.
- Hyperparameter tuning with clear selection rules.
- Calibration (Platt + Isotonic) and per-class thresholds.
- Artifact versioning in `outputs/runs/<timestamp>_<gitsha>`.
- Optional MLflow logging.

## Run the experiment pipeline

```bash
PYTHONPATH=src python scripts/run_experiments.py \
  --features data_samples/gtzan_features.csv \
  --output-dir outputs/runs \
  --models logreg,svm,gboost,xgboost \
  --cv-folds 5 \
  --mlflow
```

## Outputs

Each run directory contains:

- `config.json`: dataset and run config.
- `cv_report.json`: cross-validation metrics + 95% CI.
- `tuning_results.json`: best params per model.
- `val_scores.json`: model selection scores.
- `val_metrics.json` / `test_metrics.json`: per-class metrics.
- `thresholds.json`: per-class thresholds.
- `calibration.json`: log-loss comparison for sigmoid vs isotonic.
- `model_calibrated.joblib`: calibrated model artifact.
- `*_confusion_matrix.csv`: confusion matrices.

## Selection rules

1. Choose the model with the highest **validation macro F1**.
2. Break ties with **validation accuracy**.
3. Choose calibration method (sigmoid vs isotonic) with **lowest validation log loss**.

## CNN baseline

A CNN on mel-spectrograms is available:

```bash
PYTHONPATH=src python scripts/train_cnn_melspec.py \
  --dataset-root data/genres \
  --output-dir outputs/cnn_run
```

The script saves `cnn_melspec.pt` and `cnn_report.md`.

## DVC pipeline

This repo includes a `dvc.yaml` pipeline with stages for feature extraction,\n+correlation reporting, baseline training, experiments, and CNN training.\n+\n+Run the full pipeline with:\n+\n+```bash\n+dvc repro\n+```\n+\n+DVC will version the outputs under `data_samples/` and `outputs/` while keeping\n+large artifacts out of Git.
