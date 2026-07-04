# Classically Punk - Claude Code Configuration

## Project Overview
Music genre classification and graph analysis project using Spotify data, audio feature extraction, and machine learning.

## Project Structure
- `context/`: Reference briefs and planning notes (do not edit programmatically)
- `src/classically_punk/`: Main package code
  - `data/`: Dataset indexing and loading
  - `features/`: Audio feature extraction, UMAP projection, visualization
  - `models/`: Baseline classifiers and evaluation
  - `ingest/`: External API clients (Spotify OAuth, EveryNoise scraper)
  - `graph/`: Schema definitions, kNN edges, graph export (JSON/GraphML)
  - `tags/`: Genre tag normalization
- `scripts/`: CLI tools for pipeline steps (fetch, download, extract, load)
- `tests/`: pytest suite
- `data/` (gitignored): Local audio files
- `data_samples/`: CSV outputs (playlists, tracks, edges, features)
- `docs/`: Reports, backlog, workflow notes

## Common Commands
```bash
# Create environment
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run tests
pytest

# Run scripts
PYTHONPATH=src python scripts/<script>.py

# Format code
black src tests && isort src tests

# Lint code
ruff check src tests
```

## Pipeline Commands
```bash
# 1. Fetch playlists/tracks from Spotify
PYTHONPATH=src python scripts/fetch_spotify.py --source featured --max-playlists 100 --max-tracks 5000 --output-dir data_samples

# 2. Download audio previews
PYTHONPATH=src python scripts/download_previews.py --tracks data_samples/spotify_tracks.csv --audio-root data/previews --output data_samples/spotify_tracks_with_paths.csv

# 3. Build graph edges
PYTHONPATH=src python scripts/spotify_to_graph.py --playlists data_samples/spotify_playlists.csv --tracks data_samples/spotify_tracks.csv --output data_samples/spotify_edges.csv

# 4. Extract audio features
PYTHONPATH=src python scripts/extract_features.py --tracks data_samples/spotify_tracks_with_paths.csv --audio-root . --output data_samples/spotify_features.csv

# 5. Load into Postgres
PGHOST=... PGPORT=... PGUSER=... PGPASSWORD=... PGDATABASE=... PYTHONPATH=src python scripts/load_postgres.py
```

## Code Style
- Python 3; 4-space indentation; UTF-8 files
- Modules/functions/variables: `snake_case`; classes: `CapWords`; constants: `UPPER_SNAKE`
- Use type hints and docstrings for public functions
- Keep notebooks stripped of outputs; move reusable code to `src/`

## Testing
- Use `pytest` with descriptive test names
- Cover feature extraction edge cases (silence, clipping, short clips)
- For audio tests, use small fixtures or mocks; avoid large binaries

## Spotify API Notes
- **audio-features endpoint**: Deprecated for new apps (Nov 2024). Extract features from audio files instead.
- **preview_url**: Restricted for most tracks. Use alternative sources (FMA, Jamendo, GTZAN).
- **Redirect URI**: Use `http://127.0.0.1:PORT/callback` (not `localhost`)
- **OAuth scopes**: Use `user-library-read playlist-read-private`

## Data Notes
- Keep raw datasets out of Git; store under `data/` with `.gitignore`
- Do not commit API keys or tokens; use env vars
- Current data: 102 playlists, 5,000 tracks, 10,050 edges in `data_samples/`
