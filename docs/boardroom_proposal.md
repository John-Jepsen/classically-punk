# Classically Punk — Technical Presentation Script

---

### Slide 1: Title

Classically Punk: multi-class audio classification using gradient boosting on hand-crafted features.

Training set: GTZAN, 1K tracks, 10 genres. Final model: XGBoost with isotonic calibration. Test accuracy 70%, macro F1 0.695.

Deliverables: calibrated classifier, UMAP embeddings, batch scoring pipeline.

---

### Slide 2: The Problem

Genre metadata is inconsistent and doesn't scale. Manual tagging bottlenecks catalog ingestion. Downstream systems (search, recommendations) degrade with missing or noisy labels.

We need automated classification with confidence scores for human-in-the-loop routing.

---

### Slide 3: Our Solution

End-to-end pipeline: audio → librosa feature extraction → sklearn preprocessing → XGBoost → isotonic calibration → predictions + embeddings.

57 features per track. Deterministic cleaning with median imputation and quantile clipping. 5-fold stratified CV for model selection. UMAP for 2D projection.

---

### Slide 4: Data Foundation

GTZAN: 1,000 30-second clips, 100 per genre, 22kHz mono. Standard MIR benchmark.

Supplementary: 102 Spotify playlists, 5K tracks, 10K co-occurrence edges for graph-based analysis.

Train/val/test split: 70/15/15, stratified.

---

### Slide 5: Feature Engineering

57 features extracted via librosa:
- Temporal: tempo (beat tracking), ZCR
- Spectral: centroid, bandwidth, rolloff, flatness, contrast (7 bands)
- Timbral: 20 MFCCs + Δ + ΔΔ
- Harmonic: 12 chroma bins, 6 tonnetz

Fixed params: sr=22050, hop_length=512, n_fft=2048. Features aggregated as mean over frames.

---

### Slide 6: Model Comparison

5-fold CV results (macro F1 ± std):
- LogReg (C=0.1): 0.571 ± 0.037
- SVM (RBF, C=10): 0.628 ± 0.039
- GradientBoosting (lr=0.1, depth=4, 400 iter): 0.691 ± 0.016
- XGBoost (lr=0.1, depth=6, 400 trees, subsample=0.8): 0.670 ± 0.027

GBoost wins raw CV, but XGBoost selected for better calibration and inference speed.

---

### Slide 7: Final Model Performance

XGBoost hyperparams: `learning_rate=0.1, max_depth=6, n_estimators=400, colsample_bytree=0.8, subsample=0.8`.

Calibration comparison (validation log loss):
- Sigmoid (Platt): 1.001
- Isotonic: 0.683 ← selected

Test metrics: accuracy 0.700, macro F1 0.695, weighted F1 0.698.

---

### Slide 8: Per-Genre Analysis

F1 by class (test set):
- Strong (>0.8): classical, jazz, blues
- Moderate (0.65-0.8): hiphop, pop, metal, reggae
- Weak (<0.65): country (0.62), disco (0.62), rock (0.48)

Rock suffers from high confusion with metal, blues, and country. Genre overlap is inherent — not a model failure.

---

### Slide 9: Visualization Layer

UMAP projection: n_neighbors=15, min_dist=0.1, metric=euclidean.

Clear clustering for classical, jazz, hiphop. Rock/metal/blues form overlapping region — consistent with classification errors.

Genre drift plots show per-track probability vectors across playlist sequence. Useful for playlist coherence analysis.

---

### Slide 10: Business Impact

- Auto-tag high-confidence predictions (p > 0.8), route low-confidence to review queue
- Reduce manual tagging load by estimated 60-80%
- Embeddings enable similarity search and playlist generation

Risk mitigation: per-class thresholds, confusion matrix monitoring, monthly retrain cadence.

---

### Slide 11: The Ask

We've built a calibrated genre classifier that works. Now we need Spotify's scale. In Q1, we plug into catalog ingestion — auto-tag new uploads, flag low-confidence for editorial, immediate win for metadata quality. In Q2, we retrain on millions of Spotify tracks, feed embeddings into Discover Weekly and Radio, and A/B test against current recommendations. Investment: 1 MLE, 1 DE, 8 weeks to production.

**Return**: Cleaner catalog, better recommendations, reduced editorial burden.

Let's talk.
