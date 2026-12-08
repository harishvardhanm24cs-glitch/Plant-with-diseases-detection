"""Full training script for PlantHealth AI Custom CNN baseline (run on GPU in WSL2/Colab/Kaggle)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.cnn_baseline import build_custom_cnn, make_tf_dataset, plot_training_history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlantHealth AI Custom CNN baseline.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "plantvillage dataset" / "color"
    splits_dir = root / "splits"
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("Physical devices:", tf.config.list_physical_devices())
    class_names = json.loads((root / "class_names.json").read_text(encoding="utf-8"))
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")

    train_ds = make_tf_dataset(train_df, data_dir, class_to_idx, batch_size=args.batch_size, training=True, seed=args.seed)
    val_ds = make_tf_dataset(val_df, data_dir, class_to_idx, batch_size=args.batch_size, training=False, seed=args.seed)

    model = build_custom_cnn(num_classes=len(class_names), seed=args.seed)
    ckpt_path = models_dir / "custom_cnn_best.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    best_val_acc = max(hist_dict["val_accuracy"])
    best_val_loss = min(hist_dict["val_loss"])
    summary = {
        "epochs_ran": len(hist_dict["loss"]),
        "training_minutes": round(elapsed_min, 2),
        "best_val_accuracy": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "target_70pct_met_on_val": best_val_acc > 0.70,
        "checkpoint_path": str(ckpt_path),
    }

    (reports_dir / "custom_cnn_history.json").write_text(json.dumps(hist_dict, indent=2))
    (reports_dir / "custom_cnn_summary.json").write_text(json.dumps(summary, indent=2))
    plot_training_history(hist_dict, reports_dir / "04_custom_cnn_history.png")
    print("Training Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
