# Classically Punk — Genre Classification

---

## Problem Statement

- Build a system that reads audio, extracts features, and classifies genres.
- Produce interpretable maps similar to EveryNoise.
- Ensure methods are production-ready and auditable.

---

## Data Sources

- Primary: GTZAN-style genre dataset (Tzanetakis & Cook, 2002).
- Supplementary: Spotify playlists/metadata (limited preview URLs).
- Local outputs tracked in `data_samples/` and `outputs/`.

---

## Pipeline Overview

1. Ingest playlists/tracks or local genre folders.
2. Extract audio features (tempo, MFCC, chroma, spectral stats).
3. Clean feature tables (dedupe, impute, clip outliers).
4. Train baselines (linear regression + logistic regression).
5. Project features with UMAP for visualization and analysis.

---

## Feature Extraction

- Fixed sample rate (22,050 Hz) and duration (30s).
- Features:
  - Tempo, zero-crossing rate, spectral centroid/rolloff.
  - RMS energy stats (mean/std/median).
  - Spectral contrast and tonnetz.
  - 12 chroma means.
  - MFCC means + delta + delta2.
- Consistent vector length for modeling and projection.

---

## Data Cleaning (Explicit)

- Remove duplicate rows.
- Coerce numeric features and replace inf with NaN.
- Drop missing labels (optional).
- Impute missing values (median).
- Clip outliers by feature-wise quantiles.

Implementation: `src/classically_punk/data/cleaning.py`.

---

## Correlation Analysis

- Pearson correlations on numeric features.
- Used to identify redundant features and guide model scaling.
- Report: `docs/correlation_report.md`.

---

## Baseline Model 1: Linear Regression

- Multi-output linear regression on one-hot genre targets.
- Purpose: sanity check and linear separability signal.
- Metrics: R2 (overall + per class), RMSE, argmax accuracy.

---

## Baseline Model 2: Logistic Regression

- Multinomial logistic regression with scaling.
- Metrics: accuracy, macro F1, classification report.
- Provides a stronger baseline for genre classification.

---

## Baseline Results (GTZAN, 1,000 tracks)

- Split: 80/20 (random_state=42).
- Linear regression: R2 overall 0.2552, RMSE 0.2589, argmax accuracy 0.645.
- Logistic regression: accuracy 0.645, macro F1 0.6386.
- CNN (10s mel-spectrograms, 5 epochs): accuracy 0.40, macro F1 0.3355.

---

## Experiment Highlights

- 5-fold CV across logreg, SVM (RBF), HistGB, XGBoost.
- Best model: **XGBoost** (validation macro F1 highest).
- Test (thresholded): accuracy 0.70, macro F1 0.695.
- Calibration chosen: **isotonic** (lowest validation log loss).

---

## Evaluation Plan

- Stratified train/test split.
- Report class-level metrics and confusion patterns.
- Monitor macro F1 to protect minority genres.
- Track drift with rolling evaluations per release window.

---

## Visualizations

- UMAP projection for 2D/3D maps.
- Plotly scatter for interactive exploration.
- Density surfaces for cluster shape and overlap.

---

## Assumptions

- Genre labels are consistent and reasonably accurate.
- Preview clips represent full tracks.
- Fixed-duration samples preserve genre cues.
- Class balance is acceptable after filtering.

---

## Business Impact

- Higher discovery relevance and playlist quality.
- Reduced manual tagging cost.
- Faster onboarding for new catalog content.
- Better tooling for editorial and marketing teams.

---

## Risks & Mitigations

- Label bias → multi-source labels and review.
- Licensing risk → track provenance in `docs/`.
- Misclassification → confidence thresholds and human review.
- Drift → scheduled retraining and monitoring.

---

## Next Steps

- Train on the full dataset and publish metrics.
- Add class weighting and calibration.
- Build monitoring dashboard for drift and bias.
- Connect visualization layer to web UI.
