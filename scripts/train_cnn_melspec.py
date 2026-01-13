#!/usr/bin/env python
"""
Train a simple CNN on mel-spectrograms for genre classification.

Example:
  PYTHONPATH=src python scripts/train_cnn_melspec.py \
    --dataset-root data/genres \
    --output-dir outputs/cnn_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import librosa
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import train_test_split

from classically_punk.data.dataset import index_labeled_folders


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MelSpecDataset(Dataset):
    def __init__(self, rows, label_to_idx, sr=22050, duration=10.0, n_mels=128):
        self.rows = rows
        self.label_to_idx = label_to_idx
        self.sr = sr
        self.duration = duration
        self.n_mels = n_mels
        self.max_len = int(sr * duration)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        y, _ = librosa.load(row["path"], sr=self.sr, mono=True, duration=self.duration)
        if len(y) < self.max_len:
            y = np.pad(y, (0, self.max_len - len(y)))
        else:
            y = y[: self.max_len]

        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=self.n_mels)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0)
        label = self.label_to_idx[row["label"]]
        return mel_tensor, label


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def evaluate(model, loader, device, idx_to_label):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(yb.cpu().numpy())

    labels = [idx_to_label[i] for i in sorted(idx_to_label.keys())]
    y_true = [labels[i] for i in all_labels]
    y_pred = [labels[i] for i in all_preds]
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN on mel-spectrograms.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cnn_run"))
    parser.add_argument("--sr", type=int, default=22050)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--n-mels", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    rows = index_labeled_folders(args.dataset_root)
    if not rows:
        raise SystemExit(f"No audio files found under {args.dataset_root}")

    labels = sorted({row["label"] for row in rows})
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}

    df = pd.DataFrame(rows)
    train_df, test_df = train_test_split(df, test_size=0.15, random_state=args.seed, stratify=df["label"])
    train_df, val_df = train_test_split(
        train_df,
        test_size=0.15 / 0.85,
        random_state=args.seed,
        stratify=train_df["label"],
    )

    train_rows = train_df.to_dict("records")
    val_rows = val_df.to_dict("records")
    test_rows = test_df.to_dict("records")

    train_ds = MelSpecDataset(train_rows, label_to_idx, sr=args.sr, duration=args.duration, n_mels=args.n_mels)
    val_ds = MelSpecDataset(val_rows, label_to_idx, sr=args.sr, duration=args.duration, n_mels=args.n_mels)
    test_ds = MelSpecDataset(test_rows, label_to_idx, sr=args.sr, duration=args.duration, n_mels=args.n_mels)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(num_classes=len(labels)).to(device)

    class_counts = train_df["label"].value_counts().to_dict()
    total = len(train_df)
    class_weights = torch.tensor(
        [total / (len(labels) * class_counts[label]) for label in labels],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val = -1.0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        val_metrics = evaluate(model, val_loader, device, idx_to_label)
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_state = model.state_dict()
        print(f"Epoch {epoch+1}/{args.epochs} val_macro_f1={val_metrics['macro_f1']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, device, idx_to_label)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_dir / "cnn_melspec.pt")
    (args.output_dir / "cnn_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    report_lines = [
        "# CNN Mel-Spectrogram Report",
        "",
        f"Dataset: `{args.dataset_root}`",
        f"Duration: {args.duration}s, n_mels={args.n_mels}",
        f"Epochs: {args.epochs}, batch_size={args.batch_size}",
        "",
        f"Accuracy: {test_metrics['accuracy']:.4f}",
        f"Macro F1: {test_metrics['macro_f1']:.4f}",
        "",
        "## Confusion Matrix",
        "```",
        json.dumps(test_metrics["confusion_matrix"], indent=2),
        "```",
    ]
    (args.output_dir / "cnn_report.md").write_text("\n".join(report_lines))

    print(f"Saved CNN artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()
