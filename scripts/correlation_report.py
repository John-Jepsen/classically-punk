#!/usr/bin/env python
"""
Generate a markdown correlation report for a feature CSV.

Example:
  PYTHONPATH=src python scripts/correlation_report.py \
    --features data_samples/spotify_features.csv \
    --output docs/correlation_report.md
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple


def _safe_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_numeric_csv(path: Path, exclude: List[str]) -> Tuple[Dict[str, List[float]], Dict[str, int]]:
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV has no header")
        columns = [c for c in reader.fieldnames if c not in exclude]
        data = {c: [] for c in columns}
        missing = {c: 0 for c in columns}
        for row in reader:
            for col in columns:
                val = _safe_float(row.get(col))
                if val is None or math.isnan(val) or math.isinf(val):
                    missing[col] += 1
                else:
                    data[col].append(val)
    return data, missing


def _pearson(a: List[float], b: List[float]) -> float | None:
    n = min(len(a), len(b))
    if n < 2:
        return None
    a = a[:n]
    b = b[:n]
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    if var_a == 0 or var_b == 0:
        return None
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    return cov / math.sqrt(var_a * var_b)


def _top_correlations(data: Dict[str, List[float]], top_n: int = 10) -> Tuple[List[Tuple[str, str, float]], List[Tuple[str, str, float]]]:
    cols = list(data.keys())
    positives: List[Tuple[str, str, float]] = []
    negatives: List[Tuple[str, str, float]] = []
    for i, c1 in enumerate(cols):
        for c2 in cols[i + 1 :]:
            r = _pearson(data[c1], data[c2])
            if r is None:
                continue
            if r >= 0:
                positives.append((c1, c2, r))
            else:
                negatives.append((c1, c2, r))

    positives.sort(key=lambda x: x[2], reverse=True)
    negatives.sort(key=lambda x: x[2])
    return positives[:top_n], negatives[:top_n]


def _render_table(rows: List[Tuple[str, str, float]]) -> str:
    if not rows:
        return "No valid correlations found."
    lines = ["| Feature A | Feature B | r |", "| --- | --- | --- |"]
    for a, b, r in rows:
        lines.append(f"| {a} | {b} | {r:.4f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a correlation report for feature CSVs.")
    parser.add_argument("--features", type=Path, required=True, help="Feature CSV to analyze")
    parser.add_argument("--output", type=Path, default=Path("docs/correlation_report.md"))
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--path-col", default="path")
    parser.add_argument("--id-col", action="append", default=["track_id"])
    args = parser.parse_args()

    exclude = [args.label_col, args.path_col, *args.id_col]
    data, missing = _load_numeric_csv(args.features, exclude=exclude)
    positives, negatives = _top_correlations(data, top_n=args.top_n)

    total_rows = 0
    if data:
        total_rows = max(len(values) for values in data.values())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = [
        "# Correlation Report",
        "",
        f"Source: `{args.features}`",
        f"Rows (usable numeric values per column): ~{total_rows}",
        f"Numeric columns: {len(data)}",
        "",
        "## Missingness (numeric columns)",
    ]
    if missing:
        report.append("| Feature | Missing values |")
        report.append("| --- | ---: |")
        for col, count in sorted(missing.items(), key=lambda x: x[1], reverse=True):
            report.append(f"| {col} | {count} |")
    else:
        report.append("No numeric columns detected.")

    report += [
        "",
        "## Top positive correlations (Pearson)",
        _render_table(positives),
        "",
        "## Top negative correlations (Pearson)",
        _render_table(negatives),
        "",
        "## Notes",
        "- Correlations are computed after excluding label/path columns.",
        "- For stable results, run this on a cleaned feature set with 100+ rows.",
    ]

    args.output.write_text("\n".join(report))
    print(f"Wrote correlation report to {args.output}")


if __name__ == "__main__":
    main()
