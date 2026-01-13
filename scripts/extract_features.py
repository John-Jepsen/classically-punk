#!/usr/bin/env python
"""
Extract audio feature vectors for a list of tracks with preview URLs or local paths.

Inputs:
  - CSV with columns: track_id, label (optional), path (optional), preview_url (optional)
    If preview_url is provided, you must download audio separately; this script expects local paths.

Outputs:
  - CSV with feature columns suitable for modeling/graph use.

Example:
  PYTHONPATH=src python scripts/extract_features.py --tracks data_samples/spotify_tracks_with_paths.csv --audio-root . --output data_samples/spotify_features.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from classically_punk.features.audio import extract_from_file
from classically_punk.data.cleaning import clean_feature_frame


def main():
    parser = argparse.ArgumentParser(description="Extract audio features for tracks with local paths.")
    parser.add_argument("--tracks", type=Path, required=True, help="CSV with columns: track_id, label?, path")
    parser.add_argument("--audio-root", type=Path, default=None, help="Root folder to prepend to relative paths")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV for features")
    parser.add_argument("--sr", type=int, default=22050)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--n-mfcc", type=int, default=20)
    parser.add_argument("--no-clean", action="store_true", help="Skip feature cleaning step")
    parser.add_argument("--fill-strategy", default="median", choices=["median", "zero"])
    parser.add_argument("--clip-quantile", type=float, default=0.999)
    parser.add_argument("--drop-missing-label", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.tracks)
    records = []
    for _, row in df.iterrows():
        path = row.get("path")
        if pd.isna(path):
            continue
        audio_path = Path(path)
        if args.audio_root:
            audio_path = args.audio_root / audio_path
        vector, names = extract_from_file(audio_path, sr=args.sr, duration=args.duration, n_mfcc=args.n_mfcc)
        rec = {"track_id": row.get("track_id"), "label": row.get("label")}
        rec.update({name: float(val) for name, val in zip(names, vector)})
        records.append(rec)

    out_df = pd.DataFrame.from_records(records)
    if not args.no_clean:
        out_df, stats = clean_feature_frame(
            out_df,
            label_col="label",
            path_col="path",
            id_cols=["track_id"],
            drop_missing_label=args.drop_missing_label,
            fill_strategy=args.fill_strategy,
            clip_quantile=args.clip_quantile,
        )
        print(
            "Cleaned features: "
            f"rows_in={stats.rows_in} rows_out={stats.rows_out} "
            f"dropped_duplicates={stats.dropped_duplicates} "
            f"dropped_missing_label={stats.dropped_missing_label} "
            f"dropped_missing_path={stats.dropped_missing_path} "
            f"imputed_values={stats.imputed_values}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"Wrote {len(out_df)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
