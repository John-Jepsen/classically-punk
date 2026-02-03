# Classically Punk

Audio-based genre classification using machine learning. Extracts features from audio files, trains classifiers, and produces UMAP embeddings for visual exploration.

## Results

- **Model**: XGBoost with isotonic calibration
- **Test Accuracy**: 70%
- **Macro F1**: 0.695
- **Dataset**: GTZAN (1,000 tracks, 10 genres)

## Project Structure

```
src/classically_punk/
  data/       # dataset indexing, cleaning
  features/   # audio extraction, UMAP, visualization
  models/     # classifiers, evaluation
  ingest/     # Spotify client
  graph/      # schema, kNN edges, export
scripts/      # CLI pipeline tools
data_samples/ # CSV outputs
docs/         # reports and figures
```

## Quick Start

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run experiments
PYTHONPATH=src python scripts/run_experiments.py \
  --features data_samples/gtzan_features.csv \
  --output-dir outputs/runs \
  --models logreg,svm,gboost,xgboost

# Run tests
pytest
```

## Documentation

- `docs/modeling_pipeline.md` - Training pipeline and artifact versioning
- `docs/experiment_summary.md` - Latest experiment results
- `docs/boardroom_deck.md` - Presentation slides
- `docs/business_impact_risks.md` - Risk assessment

## Known Limitations

- Spotify **audio-features API** deprecated (Nov 2024)
- **Preview URLs** restricted for new apps
- Redirect URI must use `127.0.0.1` not `localhost`
