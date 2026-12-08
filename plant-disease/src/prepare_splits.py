"""Audit PlantVillage 38-class dataset, generate class_names.json and disjoint 70/15/15 split manifests."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.data_pipeline import audit_plantvillage_dataset, create_disjoint_splits


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "plantvillage dataset" / "color"
    splits_dir = root / "splits"
    reports_dir = root / "reports"
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"Auditing PlantVillage images in: {data_dir}")
    df, corrupted = audit_plantvillage_dataset(data_dir)

    class_names = sorted(df["label"].unique().tolist())
    assert len(class_names) == 38, f"Expected 38 classes, found {len(class_names)}"
    (root / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    train_df, val_df, test_df, stats = create_disjoint_splits(df, seed=42)
    stats["corrupted_or_unsupported_count"] = len(corrupted)
    stats["num_classes"] = len(class_names)
    stats["data_dir_rel"] = "data/plantvillage dataset/color"

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)
    (splits_dir / "audit_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (splits_dir / "corrupted_files.json").write_text(json.dumps(corrupted, indent=2), encoding="utf-8")

    # Save class distribution plot
    counts = df["label"].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(10, 11))
    counts.plot(kind="barh", ax=ax, color="#2f855a")
    ax.set_title(f"PlantVillage Class Distribution ({len(class_names)} Classes, N={len(df):,})")
    ax.set_xlabel("Image Count")
    for i, v in enumerate(counts.values):
        ax.text(v + 20, i, str(v), va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(reports_dir / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    print("Audit Summary:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
