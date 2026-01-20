# Boardroom Deck - Classically Punk Genre Classification

## Slide 1: Objective and Outcome
- Goal: classify audio tracks into genres and produce interpretable maps for editorial workflows.
- KPI targets: macro F1 >= 0.70, calibrated probabilities suitable for filtering and routing.
- Current result: best model xgboost with isotonic calibration; test accuracy 0.700, macro F1 0.695.

## Slide 2: Data Coverage
- Core dataset: GTZAN features (1,000 tracks, 10 genres) from `data_samples/gtzan_features.csv`.
- Supplementary data: 102 Spotify playlists, 5,000 tracks, 10,050 edges in `data_samples/`.
- Audio previews are limited; feature extraction is anchored on local audio files.

## Slide 3: Pipeline Overview
- Ingest playlists or local genre folders.
- Extract audio features (tempo, MFCC, chroma, spectral stats).
- Clean tables (dedupe, impute, clip outliers) for stable modeling.
- Train baselines and tuned models with reproducible splits.
- Project features with UMAP for map-style exploration.

## Slide 4: Feature Extraction
- Time domain: zero-crossing, RMS energy.
- Spectral: centroid, bandwidth, rolloff, flatness.
- Timbral: MFCCs and deltas; chroma features for harmonic cues.
- Consistent sample rate and windowing for comparability.

## Slide 5: Data Quality and Governance
- Deterministic cleaning pipeline in `src/classically_punk/data/cleaning.py`.
- Median imputation and quantile clipping to reduce outlier impact.
- Audit trail for row drops, imputations, and feature transforms.

## Slide 6: Modeling Approach
- Baselines: linear regression sanity check and logistic regression.
- Candidates: SVM, gradient boosting, XGBoost; optional CNN on mel-spectrograms.
- Selection: highest validation macro F1, tie break by accuracy.

## Slide 7: Performance Snapshot
- 5-fold CV macro F1: 0.691 (gboost), 0.670 (xgboost).
- Test metrics after calibration: accuracy 0.700, macro F1 0.695.
- Hard genres: rock, disco, country show lowest F1 scores.

## Slide 8: Calibration and Thresholding
- Calibration methods evaluated: sigmoid vs isotonic.
- Isotonic log loss 0.6828 (best), used for probability scores.
- Per-class thresholds can be tuned for editorial precision vs recall.

## Slide 9: Visualization and Graphs
- UMAP projection for map-like genre neighborhoods.
- kNN edges and GraphML/JSON export for downstream tooling.
- Enables editorial review and tag normalization workflows.

## Slide 10: Business Impact
- Improved discovery relevance and playlist quality.
- Reduced manual tagging and faster catalog onboarding.
- Explainable embeddings for curation and marketing teams.

## Slide 11: Risks and Mitigations
- Label noise and genre overlap: multi-source labels and review loop.
- Licensing: track provenance in `docs/` and use approved audio sources.
- Drift: monitor macro F1 and recalibrate on a fixed cadence.

## Slide 12: Roadmap and Ask
- Expand training data with licensed sources (FMA, Jamendo, new playlists).
- Add active learning for ambiguous genres and editor feedback.
- Build a lightweight API for score + embedding access.
- Ask: approve data expansion and production pilot for editorial tooling.
