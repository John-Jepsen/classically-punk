# Linear Regression Baseline

This project includes a **multi-output linear regression** baseline that predicts
one-hot genre indicators from audio features. This satisfies the requirement for a
multi-variable linear regression model and provides a fast sanity check before
nonlinear or probabilistic models.

## Why this baseline

- Uses many features (MFCC, chroma, spectral stats) to predict genre indicators.
- Provides interpretable coefficients and quick training.
- Serves as a diagnostic for linear separability of genres.

## How to run

```bash
PYTHONPATH=src python scripts/train_linear_regression.py \
  --features data_samples/gtzan_features.csv \
  --output outputs/linear_regression_metrics.json
```

## Metrics produced

- **R2 overall** (uniform average across classes)
- **R2 per class**
- **RMSE** (overall)
- **Argmax accuracy** (treat predicted outputs as class scores)

Use this baseline as a benchmark only; logistic regression or more expressive
models should replace it for production scoring.
