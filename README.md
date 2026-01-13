# Classically Punk

Genre classification and audio feature mapping inspired by EveryNoise. Ingest music datasets, extract features, classify genres, and build interactive maps.

## Current Data
- **102 playlists** from Spotify genre searches
- **5,000 tracks** with metadata
- **10,050 graph edges** (playlist→track, track→artist)

## Project Structure
```
src/classically_punk/
  data/       # dataset indexing
  features/   # audio extraction, UMAP, visualization
  models/     # classifiers
  ingest/     # Spotify, EveryNoise clients
  graph/      # schema, kNN edges, export
scripts/      # CLI pipeline tools
data_samples/ # CSV outputs
```

## Known Limitations
- Spotify **audio-features API** deprecated (Nov 2024)
- **Preview URLs** restricted for new apps
- Redirect URI must use `127.0.0.1` not `localhost`

See `AGENTS.md` for full pipeline commands and contributor guidelines.

## New Reports and Docs
- `docs/data_cleaning.md` explains the explicit cleaning step.
- `docs/correlation_report.md` contains feature correlation analysis.
- `docs/business_impact_risks.md` summarizes assumptions and risk.
- `docs/presentation_deck.md` provides a slide-ready overview.
- `docs/linear_regression_baseline.md` documents the linear regression baseline.
- `docs/logistic_regression_report.md` captures the logistic regression baseline report.
- `docs/modeling_pipeline.md` documents cross-validation, tuning, and artifact versioning.
- `dvc.yaml` defines the reproducible training pipeline.
- `docs/experiment_summary.md` summarizes the latest experiment run.
