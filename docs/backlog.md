# Backlog & Branch Placeholders

## ✅ Completed
- `feature/spotify-oauth-curio`
  - Spotify OAuth (auth code flow) with token exchange/refresh
  - Async client with rate-limited GET helpers
  - Track/artist/playlist fetchers via genre search
  - Tests with mocked responses
  - **Status:** Merged to main. OAuth working, 5k tracks fetched.
- `feature/audio-sources`
  - GTZAN dataset integrated under `data/genres`
  - Folder-based feature extraction script in place
  - Sample features available at `data_samples/gtzan_features.csv`
- `feature/linear-regression`
  - Multivariable linear regression baseline implemented
  - Metrics in `outputs/linear_regression_metrics.json`
  - Report in `docs/linear_regression_baseline.md`
- `docs/presentation-outline`
  - Slide-ready deck in `docs/presentation_deck.md`

## Active Now
- None.

## Ready Next
- `feature/ingest-pipeline`
  - Storage schema (Postgres + pgvector), ingest jobs, dedupe for tracks/artists/genres.
  - **Partial:** load_postgres.py script ready, needs pgvector embeddings.
- `feature/projection-service`
  - Projection runner (UMAP versioning) + endpoints per `docs/map_api_ux.md`.
  - **Blocked by:** Need audio features for meaningful projections.

## Deferred
- `feature/speech-embeddings`
  - Spoken-word pipeline (OpenL3/wav2vec), tagging, and filters.
  - Lower priority until core music pipeline complete.

## Process Notes
- Every item above should map to a Git issue; open PRs from the matching branch name with human review required.
