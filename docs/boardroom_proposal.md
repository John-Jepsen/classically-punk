# Boardroom Proposal - Classically Punk Genre Classification

## Executive Summary
- Objective: automate genre classification from audio and produce map-style embeddings for editorial use.
- Result: tuned xgboost with isotonic calibration reaches 0.700 accuracy and 0.695 macro F1 on the test set.
- Impact: improved discovery relevance, reduced manual tagging, and faster catalog onboarding.

## Data and Method
- Dataset: 1,000 labeled tracks across 10 genres from GTZAN features.
- Supplementary metadata: 102 playlists, 5,000 tracks, 10,050 co-occurrence edges.
- Features: MFCCs, chroma, tempo, spectral stats with deterministic cleaning.
- Models: linear regression baseline, logistic regression, SVM, gradient boosting, XGBoost, optional CNN.

## Model Performance
- 5-fold CV macro F1: gboost 0.691, xgboost 0.670.
- Best calibrated model: xgboost with isotonic log loss 0.6828.
- Hard classes: rock, disco, country need targeted data enrichment.

## Product Fit and Usage
- Use model scores for auto-tagging with confidence thresholds.
- Serve embeddings for map exploration and genre similarity search.
- Human-in-the-loop review for low-confidence or rare genres.

## Deployment Plan
- Week 0: expand licensed audio sources and refresh feature extraction.
- Week 1: retrain with enriched data; validate calibration and per-class metrics.
- Week 2: deploy batch scoring to editorial tools; export embeddings to graph store.
- Week 3+: monitor drift and retrain on a monthly cadence.

## Controls and Risk
- Licensing and provenance tracked for all audio sources.
- Bias and drift monitoring using per-genre F1 and confusion matrices.
- Governance: manual review for sensitive or ambiguous tracks.

## Resource Ask
- 1 data scientist for model monitoring and retraining.
- 1 data engineer for pipeline automation and storage.
- Editorial time for review loop and taxonomy refinement.

## Decision
- Approve data expansion and pilot deployment for editorial workflows.
