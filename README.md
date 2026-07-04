# Classically Punk

> End-to-end music genre classification: from Spotify ingestion to calibrated, evaluated models — with reproducible experiment tracking and a 2D genre map.

**Stack:** Python 3 · librosa · scikit-learn · XGBoost · UMAP · NetworkX · MLflow · DVC · pytest · PostgreSQL

**Headline result:** 0.700 test accuracy / 0.695 macro F1 on a 10-genre task using calibrated XGBoost on hand-engineered audio features. Full numbers in [`docs/experiment_summary.md`](docs/experiment_summary.md).

---

## Pipeline at a glance

```mermaid
flowchart LR
    A["Spotify Web API<br/>OAuth + scrape"] --> B["Tracks + Playlists CSVs<br/>5,000 tracks · 102 playlists"]
    B --> C["Preview Downloader<br/>(MP3 fallbacks: FMA, Jamendo, GTZAN)"]
    C --> D["Audio Feature Extraction<br/>MFCC · chroma · spectral · tempo<br/>(librosa)"]
    D --> E[("Feature Store<br/>CSV · Postgres")]

    E --> F["UMAP 2D Projection<br/>genre drift maps"]
    E --> G{"Model Zoo<br/>(5-fold CV)"}
    G --> G1["Logistic Regression<br/>F1 0.571"]
    G --> G2["SVM (RBF)<br/>F1 0.628"]
    G --> G3["HistGradientBoosting<br/>F1 0.691"]
    G --> G4["XGBoost ★ best<br/>F1 0.670 → 0.695 calibrated"]
    G4 --> H["Isotonic Calibration<br/>log-loss 0.68"]
    H --> I["Held-out Test<br/>Acc 0.700 · Macro F1 0.695"]

    E --> K["kNN Track Graph<br/>JSON / GraphML export"]
    F --> J["Recruiter-facing visuals<br/>(see docs/figures)"]

    M["MLflow + DVC<br/>experiment tracking · pipeline versioning"] -.tracks.- G
    M -.versions.- I
```

---

## Results

| Model | CV Macro F1 (5-fold, 95% CI) | Notes |
|---|---|---|
| Logistic Regression | 0.571 [0.525, 0.618] | Linear baseline on scaled features |
| SVM (RBF) | 0.628 [0.580, 0.676] | Tuned `C=10`, `gamma=scale` |
| HistGradientBoosting | 0.691 [0.671, 0.711] | Tuned depth + LR + iterations |
| **XGBoost (calibrated)** | **0.670 → 0.695 test** | Isotonic calibration, threshold tuning |

Lowest-F1 genres surface real failure modes — **rock** (0.48) bleeds into metal/blues; **disco** (0.62) overlaps with pop. Detail in [`docs/experiment_summary.md`](docs/experiment_summary.md) and the confusion matrix at [`docs/figures/confusion_matrix_styled.png`](docs/figures/confusion_matrix_styled.png).

---

## How it was built

### 1. Data sourcing under a moving target
Spotify deprecated the `audio-features` endpoint for new apps in November 2024 and restricted `preview_url` to a shrinking subset of tracks. Rather than wait, the ingestion layer (`src/classically_punk/ingest/`) was redesigned to:
- pull **track + playlist metadata** via an OAuth client (`spotify_auth.py`, `spotify_client.py`),
- fall back to **FMA / Jamendo / GTZAN** when previews aren't available, and
- treat audio as the **source of truth** — features are extracted from the waveform, not fetched from an API that might disappear.

This is the most important engineering decision in the project: it kept the pipeline alive after the API change.

### 2. Hand-engineered features over end-to-end deep learning
At 5k tracks, a 1D CNN on raw mel-spectrograms (see `scripts/train_cnn_melspec.py`) underfits unless heavily augmented. The production path uses **librosa** (`features/audio.py`) to extract MFCCs, chroma, spectral centroid/bandwidth/rolloff, zero-crossing rate, and tempo — about a dozen interpretable statistics per track. This trades a few F1 points for:
- ~30× faster iteration,
- features that humans can sanity-check and correlate (`docs/correlation_report.md`), and
- a clean handoff to graph + UMAP downstream tasks.

### 3. Reproducible model selection
`scripts/run_experiments.py` runs the full sweep — stratified 5-fold CV, `GridSearchCV` per model family, isotonic vs sigmoid calibration, threshold tuning on a held-out validation split, then a single held-out test evaluation. Every run produces:
- a timestamped + git-sha-tagged directory under `outputs/runs/`,
- `joblib` artifacts for each fitted model,
- JSON metric files, and
- an MLflow run.

`dvc.yaml` wires the stages so a new data drop only re-runs what changed. CI-style guardrails come from **pytest** (24 tests covering feature shapes, model training, graph construction, Spotify auth, and tag normalization).

### 4. The genre graph
Tracks are nodes; edges come from co-occurrence on Spotify playlists *and* kNN over the feature space. `src/classically_punk/graph/` exports the result as JSON and GraphML so it can be opened in Gephi or rendered as the playlist-drift maps in `docs/figures/`. This is what makes the result feel like a map of musical neighborhoods rather than just a confusion matrix.

### 5. Calibration matters more than the last 2 points of accuracy
Raw XGBoost probabilities were over-confident (log loss 1.00). Isotonic calibration cut log loss to 0.68 — a much bigger UX win than chasing accuracy. Calibrated probabilities are what downstream consumers (the map, the recommender prototype) actually need.

---

## Project structure

```
src/classically_punk/
  data/        # dataset indexing + loaders
  features/    # librosa extraction, UMAP, visualization
  models/      # baseline (logreg), experiments orchestration, linear regression
  ingest/      # Spotify OAuth client, EveryNoise scraper
  graph/       # schema, kNN edges, JSON/GraphML export
  tags/        # genre tag normalization
scripts/       # CLI tools: fetch → download → extract → train → load
docs/          # reports, figures, presentation decks
data_samples/  # CSV outputs (gitignored audio under data/)
tests/         # pytest suite (24 tests)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                          # 24 tests, ~30s
PYTHONPATH=src python scripts/run_experiments.py \
  --features data_samples/gtzan_features.csv \
  --output-dir outputs/runs \
  --models logreg,svm,gboost,xgboost \
  --cv-folds 5
```

Full pipeline commands (Spotify fetch → preview download → feature extract → Postgres load) live in [`AGENTS.md`](AGENTS.md).

## Current data

- 102 Spotify playlists · 5,000 tracks · 10,050 graph edges
- 10-genre GTZAN-style label set for supervised training
- Engineered features cached as CSV; raw audio kept out of git

## Known constraints

- Spotify `audio-features` API deprecated for new apps (Nov 2024) — features are extracted locally instead
- `preview_url` is restricted for most tracks — preview fetcher falls back to FMA / Jamendo / GTZAN
- Spotify OAuth redirect must use `http://127.0.0.1:PORT/callback` (not `localhost`)

## Further reading

- [`docs/modeling_pipeline.md`](docs/modeling_pipeline.md) — CV, tuning, calibration, artifact versioning
- [`docs/correlation_report.md`](docs/correlation_report.md) — feature correlation analysis
- [`docs/business_impact_risks.md`](docs/business_impact_risks.md) — assumptions and risk register
- [`docs/boardroom_deck.md`](docs/boardroom_deck.md) — executive presentation
- [`docs/data_cleaning.md`](docs/data_cleaning.md) — explicit cleaning step
