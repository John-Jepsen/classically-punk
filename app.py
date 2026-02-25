#!/usr/bin/env python3
"""Classically Punk — Interactive Dashboard.

Streamlit app for exploring genre classification results,
UMAP projections, feature distributions, and graph structure.

Run locally:
    streamlit run app.py

Deployed on Hugging Face Spaces via Docker (see Dockerfile).
"""

import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from umap import UMAP

# ---------------------------------------------------------------------------
# Paths — resolve relative to this file so they work both locally and inside
# a Docker container (where the app is copied to /app).
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA = ROOT / "data_samples"
# The experiment run directory contains all metrics, confusion matrices,
# calibration results, and threshold configs from the best training run.
RUN = ROOT / "outputs" / "runs" / "20260113_225701_c9fddb1"

# ---------------------------------------------------------------------------
# Theme / constants
# Each genre gets a fixed color used consistently across every chart.
# ---------------------------------------------------------------------------
GENRE_COLORS = {
    "blues": "#3498db",
    "classical": "#9b59b6",
    "country": "#e67e22",
    "disco": "#e91e63",
    "hiphop": "#00bcd4",
    "jazz": "#f39c12",
    "metal": "#c0392b",
    "pop": "#2ecc71",
    "reggae": "#1abc9c",
    "rock": "#e74c3c",
}

# Plotly layout defaults reused across all charts for visual consistency.
LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    paper_bgcolor="#121218",
    plot_bgcolor="#1a1a24",
)

# ---------------------------------------------------------------------------
# Data loading — all loaders are cached with @st.cache_data so they only
# run once per session. This keeps navigation between pages instant.
# ---------------------------------------------------------------------------


@st.cache_data
def load_features():
    """Load the GTZAN feature matrix (1000 tracks x 90+ audio features)."""
    return pd.read_csv(DATA / "gtzan_features.csv")


@st.cache_data
def load_tracks():
    """Load Spotify track metadata (5000 tracks from 102 playlists)."""
    return pd.read_csv(DATA / "spotify_tracks.csv")


@st.cache_data
def load_edges():
    """Load playlist-track graph edges (10,050 IN_PLAYLIST edges)."""
    return pd.read_csv(DATA / "spotify_edges.csv")


@st.cache_data
def load_everynoise():
    """Load EveryNoise genre map (6,290 genres with 2-D coordinates)."""
    return pd.read_csv(DATA / "everynoise_genres.csv")


@st.cache_data
def load_cv_report():
    """Load cross-validation report with per-model, per-fold metrics."""
    with open(RUN / "cv_report.json") as f:
        return json.load(f)


@st.cache_data
def load_test_metrics():
    """Load held-out test set metrics (accuracy, F1, per-class report)."""
    with open(RUN / "test_metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_confusion_matrix():
    """Load the 10x10 confusion matrix from the test set evaluation."""
    return np.loadtxt(RUN / "test_confusion_matrix.csv", delimiter=",").astype(int)


@st.cache_data
def load_calibration():
    """Load calibration log-loss values (sigmoid and isotonic methods)."""
    with open(RUN / "calibration.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# UMAP projections — computed on-demand with user-tunable parameters.
# Cached per (n_neighbors, min_dist) combo so slider changes don't recompute
# unless the actual values change.
# ---------------------------------------------------------------------------


@st.cache_data
def compute_umap(n_neighbors=15, min_dist=0.1):
    """Project the feature matrix to 2-D using UMAP.

    Steps: load features -> drop path/label -> fill NaN -> scale -> UMAP.
    Returns a DataFrame with columns [path, label, x, y].
    """
    df = load_features()
    feature_cols = [c for c in df.columns if c not in ("path", "label")]
    X = np.nan_to_num(df[feature_cols].values, nan=0.0)
    X_scaled = StandardScaler().fit_transform(X)
    emb = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
    ).fit_transform(X_scaled)
    out = df[["path", "label"]].copy()
    out["x"] = emb[:, 0]
    out["y"] = emb[:, 1]
    return out


@st.cache_data
def compute_umap_3d(n_neighbors=15, min_dist=0.1):
    """Same as compute_umap but projects to 3-D for the 3-D scatter tab."""
    df = load_features()
    feature_cols = [c for c in df.columns if c not in ("path", "label")]
    X = np.nan_to_num(df[feature_cols].values, nan=0.0)
    X_scaled = StandardScaler().fit_transform(X)
    emb = UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=42,
    ).fit_transform(X_scaled)
    out = df[["path", "label"]].copy()
    out["x"] = emb[:, 0]
    out["y"] = emb[:, 1]
    out["z"] = emb[:, 2]
    return out


# ---------------------------------------------------------------------------
# Page config — must be the first Streamlit command.
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Classically Punk", page_icon="CP", layout="wide")

# Custom CSS to tighten padding and style the metric cards.
st.markdown(
    """<style>
    .block-container {padding-top: 1rem;}
    div[data-testid="stMetric"] {
        background: #1a1a24;
        border-radius: 8px;
        padding: 12px;
        border-left: 3px solid #00ffff;
    }
    </style>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar navigation — each option maps to a page section below.
# ---------------------------------------------------------------------------
page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "UMAP Projection",
        "Feature Explorer",
        "Model Evaluation",
        "Genre Map",
        "Graph",
    ],
)

# ==========================================================================
# PAGE: Overview
# Top-line metrics, model comparison bar chart, and per-genre F1 bars.
# ==========================================================================
if page == "Overview":
    st.title("Classically Punk")
    st.caption("Music genre classification & graph analysis")

    # -- Load all data needed for the overview cards ----------------------
    metrics = load_test_metrics()
    cal = load_calibration()
    df = load_features()
    tracks = load_tracks()
    edges = load_edges()

    # -- Row 1: headline metrics ------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test Accuracy", f"{metrics['accuracy']:.1%}")
    c2.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
    c3.metric("Calibration Log Loss", f"{cal['isotonic']:.3f}")
    c4.metric("Genres", len(GENRE_COLORS))

    # -- Row 2: dataset size metrics --------------------------------------
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("GTZAN Tracks", f"{len(df):,}")
    c6.metric(
        "Audio Features",
        len([c for c in df.columns if c not in ("path", "label")]),
    )
    c7.metric("Spotify Tracks", f"{len(tracks):,}")
    c8.metric("Graph Edges", f"{len(edges):,}")

    st.divider()

    # -- Model comparison: bar chart with 95% CI error bars ---------------
    st.subheader("Model Comparison (5-Fold CV)")
    cv = load_cv_report()

    # Keys in the cv_report.json and their display labels.
    models = ["logreg", "svm", "gboost", "xgboost"]
    labels = ["Logistic Regression", "SVM", "Gradient Boosting", "XGBoost"]

    # Extract mean F1, confidence interval bounds, and accuracy.
    f1_means = [cv[m]["macro_f1"]["mean"] for m in models]
    f1_lo = [cv[m]["macro_f1"]["ci_low"] for m in models]
    f1_hi = [cv[m]["macro_f1"]["ci_high"] for m in models]
    acc = [cv[m]["accuracy"]["mean"] for m in models]

    fig = go.Figure()
    # Bars for F1 — highlight the selected model (XGBoost) in cyan.
    fig.add_trace(
        go.Bar(
            x=labels,
            y=f1_means,
            name="Macro F1",
            marker_color=["#8a2be2", "#8a2be2", "#8a2be2", "#00ffff"],
            error_y=dict(
                type="data",
                symmetric=False,
                array=[h - m for h, m in zip(f1_hi, f1_means)],
                arrayminus=[m - l for m, l in zip(f1_means, f1_lo)],
            ),
            text=[f"{v:.3f}" for v in f1_means],
            textposition="outside",
        )
    )
    # Diamonds for accuracy overlaid on the same chart.
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=acc,
            mode="markers",
            name="Accuracy",
            marker=dict(color="#ff0080", size=12, symbol="diamond"),
        )
    )
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        yaxis_range=[0.4, 0.8],
        yaxis_title="Score",
        height=400,
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig, use_container_width=True)

    # -- Per-genre F1: horizontal bar chart sorted ascending ---------------
    st.subheader("Per-Genre F1")
    pf1 = metrics["per_class_f1"]
    genre_df = pd.DataFrame(
        {"genre": list(pf1.keys()), "f1": list(pf1.values())}
    )
    genre_df = genre_df.sort_values("f1", ascending=True)

    fig2 = px.bar(
        genre_df,
        x="f1",
        y="genre",
        orientation="h",
        color="genre",
        color_discrete_map=GENRE_COLORS,
        text=genre_df["f1"].apply(lambda v: f"{v:.2f}"),
    )
    fig2.update_layout(
        **LAYOUT_DEFAULTS,
        showlegend=False,
        xaxis_title="F1 Score",
        yaxis_title="",
        height=400,
        xaxis_range=[0, 1.05],
    )
    # Dashed line at 0.7 as the target threshold.
    fig2.add_vline(
        x=0.7, line_dash="dash", line_color="white",
        opacity=0.5, annotation_text="Target",
    )
    st.plotly_chart(fig2, use_container_width=True)


# ==========================================================================
# PAGE: UMAP Projection
# Interactive 2-D and 3-D scatter plots of the UMAP embedding.
# Users can tune n_neighbors and min_dist from the sidebar.
# ==========================================================================
elif page == "UMAP Projection":
    st.title("UMAP Projection")

    tab2d, tab3d = st.tabs(["2-D", "3-D"])

    # -- Sidebar sliders for UMAP hyper-parameters ------------------------
    with st.sidebar:
        st.subheader("UMAP Parameters")
        nn = st.slider("n_neighbors", 5, 50, 15)
        md = st.slider("min_dist", 0.0, 1.0, 0.1, step=0.05)

    # -- 2-D tab -----------------------------------------------------------
    with tab2d:
        proj = compute_umap(nn, md)
        fig = px.scatter(
            proj,
            x="x",
            y="y",
            color="label",
            color_discrete_map=GENRE_COLORS,
            hover_data=["path"],
            title="Genre Embedding Space",
        )
        fig.update_traces(
            marker=dict(size=6, opacity=0.75, line=dict(width=0.5, color="white"))
        )
        fig.update_layout(**LAYOUT_DEFAULTS, height=650,
                          xaxis_title="UMAP 1", yaxis_title="UMAP 2")
        st.plotly_chart(fig, use_container_width=True)

    # -- 3-D tab -----------------------------------------------------------
    with tab3d:
        proj3 = compute_umap_3d(nn, md)
        fig3 = px.scatter_3d(
            proj3,
            x="x",
            y="y",
            z="z",
            color="label",
            color_discrete_map=GENRE_COLORS,
            hover_data=["path"],
            title="3-D Genre Embedding",
        )
        fig3.update_traces(marker=dict(size=3, opacity=0.8))
        fig3.update_layout(**LAYOUT_DEFAULTS, height=700)
        st.plotly_chart(fig3, use_container_width=True)


# ==========================================================================
# PAGE: Feature Explorer
# Scatter plots, violin distributions, correlation heatmap, and radar chart
# for inspecting individual audio features across genres.
# ==========================================================================
elif page == "Feature Explorer":
    st.title("Feature Explorer")
    df = load_features()
    # All columns except path and label are numeric audio features.
    feature_cols = sorted(
        [c for c in df.columns if c not in ("path", "label")]
    )

    # -- Scatter: pick any two features to plot against each other ---------
    col1, col2 = st.columns(2)
    with col1:
        feat_x = st.selectbox("X axis", feature_cols,
                               index=feature_cols.index("tempo"))
    with col2:
        feat_y = st.selectbox("Y axis", feature_cols,
                               index=feature_cols.index("zcr_mean"))

    fig = px.scatter(
        df, x=feat_x, y=feat_y, color="label",
        color_discrete_map=GENRE_COLORS,
        hover_data=["path"],
        title=f"{feat_x} vs {feat_y}",
    )
    fig.update_traces(marker=dict(size=5, opacity=0.7))
    fig.update_layout(**LAYOUT_DEFAULTS, height=550)
    st.plotly_chart(fig, use_container_width=True)

    # -- Violin: distribution of a single feature per genre ----------------
    st.subheader("Feature Distributions")
    feat_dist = st.selectbox("Feature", feature_cols, index=0, key="dist")
    fig2 = px.violin(
        df, x="label", y=feat_dist, color="label",
        color_discrete_map=GENRE_COLORS,
        box=True, points="outliers",
    )
    fig2.update_layout(**LAYOUT_DEFAULTS, showlegend=False, height=450)
    st.plotly_chart(fig2, use_container_width=True)

    # -- Correlation heatmap of the 12 most interpretable features ---------
    st.subheader("Feature Correlations")
    top_feats = [
        "tempo", "zcr_mean", "centroid_mean", "rolloff_mean", "rms_mean",
        "mfcc_mean_0", "mfcc_mean_1", "mfcc_mean_2", "mfcc_mean_3",
        "chroma_mean_0", "tonnetz_mean_0", "contrast_mean_0",
    ]
    corr = df[top_feats].corr()
    fig3 = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto",
    )
    fig3.update_layout(**LAYOUT_DEFAULTS, height=500)
    st.plotly_chart(fig3, use_container_width=True)

    # -- Radar chart: normalized feature profiles per genre ----------------
    st.subheader("Genre Feature Profiles")
    radar_feats = ["tempo", "zcr_mean", "centroid_mean", "rolloff_mean", "rms_mean"]
    selected = st.multiselect(
        "Genres",
        list(GENRE_COLORS.keys()),
        default=["classical", "metal", "jazz", "hiphop", "rock"],
    )
    if selected:
        # Normalize each feature to 0-1 range for a fair radar comparison.
        scaler = StandardScaler()
        df_norm = df.copy()
        df_norm[radar_feats] = scaler.fit_transform(df[radar_feats])
        for f in radar_feats:
            mn, mx = df_norm[f].min(), df_norm[f].max()
            df_norm[f] = (df_norm[f] - mn) / (mx - mn)
        # Average across all tracks in each genre.
        profiles = df_norm.groupby("label")[radar_feats].mean()
        fig4 = go.Figure()
        for g in selected:
            if g in profiles.index:
                # Close the polygon by repeating the first value.
                vals = profiles.loc[g].tolist() + [profiles.loc[g].tolist()[0]]
                fig4.add_trace(
                    go.Scatterpolar(
                        r=vals,
                        theta=radar_feats + [radar_feats[0]],
                        fill="toself",
                        name=g.title(),
                        line_color=GENRE_COLORS[g],
                        opacity=0.7,
                    )
                )
        fig4.update_layout(
            **LAYOUT_DEFAULTS,
            polar=dict(bgcolor="#1a1a24"),
            height=500,
        )
        st.plotly_chart(fig4, use_container_width=True)


# ==========================================================================
# PAGE: Model Evaluation
# Confusion matrix heatmap, classification report table, and CV fold chart.
# ==========================================================================
elif page == "Model Evaluation":
    st.title("Model Evaluation")

    metrics = load_test_metrics()
    cm = load_confusion_matrix()
    genres = list(GENRE_COLORS.keys())

    # -- Confusion matrix heatmap ------------------------------------------
    # Normalize by row (true class) so colors show recall per genre.
    st.subheader("Confusion Matrix")
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig = px.imshow(
        cm_norm,
        x=[g.title() for g in genres],
        y=[g.title() for g in genres],
        color_continuous_scale=[
            "#1a1a24", "#4a1a6b", "#8a4eb2", "#00dddd", "#00ffff",
        ],
        text_auto=False,
        aspect="auto",
        labels=dict(x="Predicted", y="Actual", color="Proportion"),
    )
    # Overlay raw count annotations on each cell.
    for i in range(len(genres)):
        for j in range(len(genres)):
            fig.add_annotation(
                x=j, y=i,
                text=str(cm[i, j]),
                showarrow=False,
                font=dict(
                    color="white" if cm_norm[i, j] > 0.4 else "#b4b4be",
                    size=14,
                    family="monospace",
                ),
            )
    fig.update_layout(**LAYOUT_DEFAULTS, height=550)
    st.plotly_chart(fig, use_container_width=True)

    # -- Classification report table (precision / recall / F1 per genre) ---
    st.subheader("Classification Report")
    report = metrics["report"]
    rows = []
    for g in genres:
        r = report[g]
        rows.append({
            "Genre": g.title(),
            "Precision": f"{r['precision']:.3f}",
            "Recall": f"{r['recall']:.3f}",
            "F1": f"{r['f1-score']:.3f}",
            "Support": int(r["support"]),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # -- CV fold details: line chart of F1 across folds per model ----------
    st.subheader("Cross-Validation Fold Details")
    cv = load_cv_report()
    fold_rows = []
    for model_key, label in [
        ("logreg", "LogReg"),
        ("svm", "SVM"),
        ("gboost", "GBoost"),
        ("xgboost", "XGBoost"),
    ]:
        for i, (a, f) in enumerate(
            zip(
                cv[model_key]["accuracy_per_fold"],
                cv[model_key]["macro_f1_per_fold"],
            )
        ):
            fold_rows.append({
                "Model": label, "Fold": i + 1,
                "Accuracy": a, "Macro F1": f,
            })
    fold_df = pd.DataFrame(fold_rows)
    fig2 = px.line(
        fold_df, x="Fold", y="Macro F1", color="Model", markers=True,
        color_discrete_sequence=["#8a2be2", "#ff0080", "#00ffff", "#2ecc71"],
    )
    fig2.update_layout(**LAYOUT_DEFAULTS, height=350)
    st.plotly_chart(fig2, use_container_width=True)


# ==========================================================================
# PAGE: Genre Map (EveryNoise)
# Interactive scatter plot of ~6,290 genres from the EveryNoise project.
# Font size maps to genre popularity.
# ==========================================================================
elif page == "Genre Map":
    st.title("EveryNoise Genre Map")
    en = load_everynoise()

    # -- Text search to filter the 6k+ genres ----------------------------
    search = st.text_input("Search genres", "")
    if search:
        mask = en["name"].str.contains(search, case=False, na=False)
        filtered = en[mask]
    else:
        filtered = en

    st.caption(f"Showing {len(filtered):,} of {len(en):,} genres")

    # -- Scatter plot: position from EveryNoise, color from popularity ----
    fig = px.scatter(
        filtered, x="left_px", y="top_px", color="font_size_pct",
        hover_name="name", hover_data=["color"],
        color_continuous_scale="Viridis",
        labels={"left_px": "X", "top_px": "Y", "font_size_pct": "Popularity"},
    )
    fig.update_traces(marker=dict(size=4, opacity=0.7))
    # Y-axis reversed to match the original EveryNoise layout (top = 0).
    fig.update_layout(**LAYOUT_DEFAULTS, height=650,
                      yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

    # -- Expandable table for detailed browsing ----------------------------
    with st.expander("Genre table"):
        st.dataframe(
            filtered[["name", "color", "top_px", "left_px", "font_size_pct"]]
            .sort_values("font_size_pct", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


# ==========================================================================
# PAGE: Graph
# Explore the playlist-track bipartite graph: edge counts, degree
# distributions, playlist sizes, and the most-connected tracks.
# ==========================================================================
elif page == "Graph":
    st.title("Graph Explorer")

    edges = load_edges()
    tracks = load_tracks()

    # -- Top-line edge statistics -----------------------------------------
    st.subheader("Edge Statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Edges", f"{len(edges):,}")
    c2.metric("Unique Playlists", edges["src"].nunique())
    c3.metric("Unique Tracks", edges["dst"].nunique())

    # -- Degree distribution: how many playlists each track appears in ----
    st.subheader("Track Degree Distribution")
    track_degrees = edges["dst"].value_counts().reset_index()
    track_degrees.columns = ["track", "degree"]
    fig = px.histogram(
        track_degrees, x="degree", nbins=30,
        title="How many playlists does each track appear in?",
        color_discrete_sequence=["#00ffff"],
    )
    fig.update_layout(**LAYOUT_DEFAULTS, height=400)
    st.plotly_chart(fig, use_container_width=True)

    # -- Playlist sizes: tracks per playlist ------------------------------
    st.subheader("Playlist Sizes")
    playlist_sizes = edges["src"].value_counts().reset_index()
    playlist_sizes.columns = ["playlist", "size"]
    fig2 = px.histogram(
        playlist_sizes, x="size", nbins=30,
        title="Tracks per playlist",
        color_discrete_sequence=["#ff0080"],
    )
    fig2.update_layout(**LAYOUT_DEFAULTS, height=400)
    st.plotly_chart(fig2, use_container_width=True)

    # -- Top 20 most-connected tracks (joined with Spotify metadata) ------
    st.subheader("Most Connected Tracks")
    top_tracks = track_degrees.head(20).copy()
    # Strip the "track::" prefix to join with the Spotify tracks table.
    top_tracks["track_id"] = top_tracks["track"].str.replace("track::", "")
    merged = top_tracks.merge(
        tracks[["track_id", "track_name", "artist_names"]].drop_duplicates("track_id"),
        on="track_id",
        how="left",
    )
    display_cols = ["track_name", "artist_names", "degree"]
    if "track_name" in merged.columns:
        st.dataframe(
            merged[display_cols].rename(columns={
                "track_name": "Track",
                "artist_names": "Artists",
                "degree": "Playlists",
            }),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.dataframe(top_tracks, use_container_width=True, hide_index=True)
