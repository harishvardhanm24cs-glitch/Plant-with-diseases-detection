"""Two-stage ResNet50 transfer learning training script (run on GPU in WSL2/Colab/Kaggle)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.resnet_transfer import (
    build_resnet50_transfer,
    make_resnet_dataset,
    plot_two_stage_history,
    unfreeze_for_finetuning,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PlantHealth AI ResNet50 transfer model.")
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=12)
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

    train_ds = make_resnet_dataset(train_df, data_dir, class_to_idx, batch_size=args.batch_size, training=True, seed=args.seed)
    val_ds = make_resnet_dataset(val_df, data_dir, class_to_idx, batch_size=args.batch_size, training=False, seed=args.seed)

    model, base_model = build_resnet50_transfer(num_classes=len(class_names), seed=args.seed, weights="imagenet")
    s1_ckpt = models_dir / "resnet50_stage1_best.keras"
    s2_ckpt = models_dir / "resnet50_finetuned_best.keras"

    t0 = time.perf_counter()
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage1_epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(str(s1_ckpt), monitor="val_loss", save_best_only=True, verbose=1),
            tf.keras.callbacks.CSVLogger(str(reports_dir / "resnet50_stage1_log.csv")),
        ],
    )
    s1_val_loss, s1_val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Stage 1 best val_loss={s1_val_loss:.4f}, val_accuracy={s1_val_acc:.4f}")

    # Explicitly reload best Stage 1 checkpoint before Stage 2 fine-tuning
    model = tf.keras.models.load_model(s1_ckpt)
    base_model = model.get_layer("resnet50")
    model = unfreeze_for_finetuning(model, base_model, unfreeze_from_layer="conv5_block1_out", learning_rate=1e-5)
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage2_epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
            tf.keras.callbacks.ModelCheckpoint(str(s2_ckpt), monitor="val_loss", save_best_only=True, verbose=1),
            tf.keras.callbacks.CSVLogger(str(reports_dir / "resnet50_stage2_log.csv")),
        ],
    )
    s2_val_loss, s2_val_acc = model.evaluate(val_ds, verbose=0)
    elapsed_min = (time.perf_counter() - t0) / 60.0

    best_stage = "stage2_finetuned" if s2_val_acc >= s1_val_acc else "stage1_frozen"
    best_src = s2_ckpt if best_stage == "stage2_finetuned" else s1_ckpt
    best_val_acc = max(float(s1_val_acc), float(s2_val_acc))
    shutil.copy2(best_src, models_dir / "resnet50_best.keras")

    hist1 = {k: [float(v) for v in vals] for k, vals in h1.history.items()}
    hist2 = {k: [float(v) for v in vals] for k, vals in h2.history.items()}
    plot_two_stage_history(hist1, hist2, reports_dir / "05_resnet50_history.png")

    summary = {
        "training_minutes": round(elapsed_min, 2),
        "stage1_val_accuracy": round(float(s1_val_acc), 4),
        "stage1_val_loss": round(float(s1_val_loss), 4),
        "stage2_val_accuracy": round(float(s2_val_acc), 4),
        "stage2_val_loss": round(float(s2_val_loss), 4),
        "selected_stage": best_stage,
        "best_val_accuracy": round(best_val_acc, 4),
        "target_90pct_met_on_val": best_val_acc > 0.90,
        "best_checkpoint": str(models_dir / "resnet50_best.keras"),
    }
    (reports_dir / "resnet50_history.json").write_text(json.dumps({"stage1": hist1, "stage2": hist2}, indent=2))
    (reports_dir / "resnet50_summary.json").write_text(json.dumps(summary, indent=2))
    print("ResNet50 Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
