"""Shared data audit, duplicate-aware splitting, and preprocessing pipeline for PlantHealth AI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold
import tensorflow as tf

IMAGE_SIZE = (224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a fast 64-bit difference hash (dHash) for near-duplicate grouping."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def audit_plantvillage_dataset(data_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Scan class folders, verify image integrity, and compute SHA-256 + dHash."""
    records: list[dict] = []
    corrupted: list[dict] = []

    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    for class_dir in class_dirs:
        label = class_dir.name
        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in VALID_EXTENSIONS:
                corrupted.append({"path": str(img_path), "reason": f"unsupported_ext:{img_path.suffix}"})
                continue
            try:
                raw_bytes = img_path.read_bytes()
                sha256 = hashlib.sha256(raw_bytes).hexdigest()
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im2:
                    rgb = im2.convert("RGB")
                    width, height = rgb.size
                    dhash = compute_dhash(rgb)
                records.append(
                    {
                        "rel_path": str(img_path.relative_to(data_dir)).replace("\\", "/"),
                        "label": label,
                        "width": width,
                        "height": height,
                        "sha256": sha256,
                        "dhash": dhash,
                    }
                )
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted.append({"path": str(img_path), "reason": repr(exc)})

    df = pd.DataFrame(records)
    return df, corrupted


def create_disjoint_splits(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Create duplicate-aware stratified 70/15/15 splits.

    Groups images by exact dHash (which also groups exact SHA-256 duplicates)
    so neither exact duplicates nor dHash-identical near-duplicates cross splits.
    Uses StratifiedGroupKFold (10 folds -> 7 train / 1.5 val / 1.5 test approx via 85/15 then 70/15).
    """
    work = df.copy().reset_index(drop=True)
    # Use dhash as group key (exact sha256 duplicates always share identical dhash)
    groups = work["dhash"].values
    y = work["label"].values

    # Step 1: ~85% train+val vs ~15% test using StratifiedGroupKFold(n_splits=7 -> ~14.3% test; or 20 folds -> 3 folds = 15%)
    sgkf_test = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    test_mask = np.zeros(len(work), dtype=bool)
    for fold_idx, (_, val_idx) in enumerate(sgkf_test.split(work, y, groups)):
        if fold_idx < 3:  # 3/20 = 15%
            test_mask[val_idx] = True

    test_df = work[test_mask].copy().reset_index(drop=True)
    trainval_df = work[~test_mask].copy().reset_index(drop=True)

    # Step 2: From remaining ~85%, take 3/17 (~17.65% of 85% = 15% of total) for validation
    sgkf_val = StratifiedGroupKFold(n_splits=17, shuffle=True, random_state=seed)
    val_mask = np.zeros(len(trainval_df), dtype=bool)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf_val.split(trainval_df, trainval_df["label"].values, trainval_df["dhash"].values)
    ):
        if fold_idx < 3:  # 3/17 * 85% = 15%
            val_mask[val_idx] = True

    val_df = trainval_df[val_mask].copy().reset_index(drop=True)
    train_df = trainval_df[~val_mask].copy().reset_index(drop=True)

    # Integrity checks
    tr_paths, va_paths, te_paths = set(train_df["rel_path"]), set(val_df["rel_path"]), set(test_df["rel_path"])
    assert not (tr_paths & va_paths) and not (tr_paths & te_paths) and not (va_paths & te_paths)

    tr_sha, va_sha, te_sha = set(train_df["sha256"]), set(val_df["sha256"]), set(test_df["sha256"])
    tr_dh, va_dh, te_dh = set(train_df["dhash"]), set(val_df["dhash"]), set(test_df["dhash"])

    stats = {
        "total_images": int(len(work)),
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "train_pct": round(len(train_df) / len(work) * 100, 2),
        "val_pct": round(len(val_df) / len(work) * 100, 2),
        "test_pct": round(len(test_df) / len(work) * 100, 2),
        "exact_sha256_duplicates_in_dataset": int(len(work) - work["sha256"].nunique()),
        "dhash_near_duplicate_excess_in_dataset": int(len(work) - work["dhash"].nunique()),
        "cross_split_sha256_overlap": int(len((tr_sha & va_sha) | (tr_sha & te_sha) | (va_sha & te_sha))),
        "cross_split_dhash_overlap": int(len((tr_dh & va_dh) | (tr_dh & te_dh) | (va_dh & te_dh))),
        "train_classes": int(train_df["label"].nunique()),
        "val_classes": int(val_df["label"].nunique()),
        "test_classes": int(test_df["label"].nunique()),
    }
    return train_df, val_df, test_df, stats


def load_and_resize_rgb(img_path: Path | str, target_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Load an image as 224x224 RGB float32 in [0, 255]."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)


def preprocess_batch(
    images_0_255: np.ndarray | tf.Tensor,
    mode: Literal["custom_cnn", "resnet50"],
) -> tf.Tensor:
    """Apply model-specific preprocessing without double normalization.

    - custom_cnn: scales [0, 255] -> [0.0, 1.0].
    - resnet50: applies tf.keras.applications.resnet50.preprocess_input on [0, 255] RGB.
    """
    x = tf.cast(images_0_255, tf.float32)
    if mode == "custom_cnn":
        return x / 255.0
    if mode == "resnet50":
        return tf.keras.applications.resnet50.preprocess_input(x)
    raise ValueError(f"Unsupported preprocessing mode: {mode}")


def build_training_augmentation(seed: int = 42) -> tf.keras.Sequential:
    """Training-only augmentation: random rotation, zoom, and horizontal flip."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.15, seed=seed),
            tf.keras.layers.RandomZoom(0.15, seed=seed),
        ],
        name="training_augmentation",
    )
