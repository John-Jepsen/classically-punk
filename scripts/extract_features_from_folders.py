#!/usr/bin/env python
"""
Extract audio feature vectors from a labeled folder dataset.

Expected structure: root/label/audio.ext

Example:
  PYTHONPATH=src python scripts/extract_features_from_folders.py \
    --dataset-root data/genres \
    --output data_samples/gtzan_features.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from classically_punk.data.cleaning import clean_feature_frame
from classically_punk.data.dataset import index_labeled_folders
from classically_punk.features.audio import featurize_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract features from labeled folder dataset.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root folder with label subfolders")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV for features")
    parser.add_argument("--sr", type=int, default=22050)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--n-mfcc", type=int, default=20)
    parser.add_argument("--no-clean", action="store_true")
    parser.add_argument("--fill-strategy", default="median", choices=["median", "zero"])
    parser.add_argument("--clip-quantile", type=float, default=0.999)
    args = parser.parse_args()

    rows = index_labeled_folders(args.dataset_root)
    if not rows:
        raise SystemExit(f"No audio files found under {args.dataset_root}")

    df = featurize_dataset(rows, sr=args.sr, duration=args.duration, n_mfcc=args.n_mfcc)
    if not args.no_clean:
        df, stats = clean_feature_frame(
            df,
            label_col="label",
            path_col="path",
            drop_missing_label=True,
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
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
