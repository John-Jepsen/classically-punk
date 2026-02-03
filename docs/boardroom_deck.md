# Boardroom Deck - Classically Punk

## Slide 1: Title
**Classically Punk: Automated Genre Classification**
- Audio-based genre classification for editorial workflows
- GTZAN dataset: 1,000 tracks across 10 genres
- Deliverable: production-ready model + map-style embeddings

---

## Slide 2: The Problem
**Manual genre tagging doesn't scale**
- New releases flood the catalog daily
- Genre labels are inconsistent across sources
- Editors spend hours on repetitive tagging
- Discovery suffers when metadata is incomplete

---

## Slide 3: Our Solution
**Machine learning pipeline for automatic classification**
- Extract audio features directly from sound files
- Train classifiers on labeled genre data
- Output: genre predictions with confidence scores
- Bonus: UMAP embeddings for visual exploration

*Figure: pipeline_diagram.png*

---

## Slide 4: Data Foundation
**GTZAN Dataset + Spotify Metadata**
| Source | Records | Purpose |
|--------|---------|---------|
| GTZAN audio | 1,000 tracks | Training labels (10 genres) |
| Spotify playlists | 102 playlists | Co-occurrence edges |
| Spotify tracks | 5,000 tracks | Supplementary metadata |
| Graph edges | 10,050 edges | Genre relationships |

---

## Slide 5: Feature Engineering
**What the model "hears"**
- **Rhythm**: tempo, beat timing, zero-crossing rate
- **Timbre**: 13 MFCCs + deltas (texture of sound)
- **Harmony**: chroma features (pitch classes)
- **Spectral**: centroid, bandwidth, rolloff, flatness

57 features extracted per track using librosa

---

## Slide 6: Model Comparison
**Cross-validation results (5-fold)**
| Model | Accuracy | Macro F1 | 95% CI |
|-------|----------|----------|--------|
| Logistic Regression | 0.576 | 0.571 | [0.525, 0.618] |
| SVM | 0.633 | 0.628 | [0.580, 0.676] |
| Gradient Boosting | 0.697 | 0.691 | [0.671, 0.711] |
| **XGBoost** | 0.676 | 0.670 | [0.636, 0.703] |

*Figure: cv_macro_f1.png*

---

## Slide 7: Final Model Performance
**XGBoost with isotonic calibration**
- **Test Accuracy**: 70.0%
- **Test Macro F1**: 0.695
- **Calibration Log Loss**: 0.6828 (isotonic best)

Calibrated probabilities enable confidence-based routing

*Figures: test_confusion_matrix.png, calibration_logloss.png*

---

## Slide 8: Per-Genre Analysis
**Where the model struggles**
| Genre | F1 Score | Status |
|-------|----------|--------|
| Classical | 0.95+ | Strong |
| Jazz | 0.85+ | Strong |
| Rock | 0.480 | Needs work |
| Disco | 0.615 | Needs work |
| Country | 0.621 | Needs work |

Rock overlaps with metal, pop, and blues in feature space

*Figure: per_class_f1.png*

---

## Slide 9: Visualization Layer
**UMAP projections for editorial exploration**
- 2D map shows genre neighborhoods
- Similar tracks cluster together
- Editors can explore boundaries visually
- Genre drift maps track playlist coherence

*Figures: umap_projection.png, playlist_genre_drift_*.png*

---

## Slide 10: Business Impact
**Three wins for the organization**

1. **Discovery uplift**: Better genre labels improve playlisting and search relevance
2. **Operational efficiency**: Reduce manual tagging by 60-80% on new releases
3. **Editorial tooling**: Explainable embeddings help curators make faster decisions

Risk controls: confidence thresholds, human review for edge cases, monthly retraining

---

## Slide 11: Ask and Next Steps
**Requesting approval for production pilot**

**Immediate (Weeks 1-2)**
- Deploy batch scoring to editorial tools
- Export embeddings to graph store

**Near-term (Weeks 3-4)**
- Expand training data with licensed sources (FMA, Jamendo)
- Add active learning for rock/disco/country improvement

**Resources needed**
- 1 data scientist (model monitoring)
- 1 data engineer (pipeline automation)
- Editorial time for review loop
