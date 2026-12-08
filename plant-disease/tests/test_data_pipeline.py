"""Unit tests for PlantHealth AI duplicate-aware splitting and preprocessing."""

import numpy as np
import pandas as pd

from src.data_pipeline import (
    build_training_augmentation,
    create_disjoint_splits,
    preprocess_batch,
)


def test_create_disjoint_splits_keeps_duplicates_in_same_split():
    # Synthetic manifest with 38 classes and intentional exact/dHash duplicates
    rows = []
    for c in range(38):
        for i in range(25):
            # First two images in each class share the same dhash/sha256
            h = f"hash_{c}_{0 if i < 2 else i}"
            rows.append(
                {
                    "rel_path": f"Class_{c}/img_{i}.jpg",
                    "label": f"Class_{c}",
                    "width": 256,
                    "height": 256,
                    "sha256": h,
                    "dhash": h,
                }
            )
    df = pd.DataFrame(rows)
    tr, va, te, stats = create_disjoint_splits(df, seed=42)

    assert stats["cross_split_sha256_overlap"] == 0
    assert stats["cross_split_dhash_overlap"] == 0
    assert stats["train_classes"] == 38
    assert stats["val_classes"] == 38
    assert stats["test_classes"] == 38
    assert len(tr) + len(va) + len(te) == len(df)


def test_preprocessing_ranges_and_no_double_normalization():
    batch = np.full((2, 224, 224, 3), 255.0, dtype=np.float32)

    cnn_out = preprocess_batch(batch, "custom_cnn").numpy()
    assert cnn_out.shape == (2, 224, 224, 3)
    assert np.isclose(cnn_out.min(), 1.0) and np.isclose(cnn_out.max(), 1.0)

    # ResNet50 preprocess_input subtracts ImageNet BGR means from [0, 255]
    # So 255.0 remains > 100 (proving it wasn't divided by 255 first)
    res_out = preprocess_batch(batch, "resnet50").numpy()
    assert res_out.shape == (2, 224, 224, 3)
    assert res_out.max() > 100.0


def test_training_augmentation_preserves_shape():
    aug = build_training_augmentation(seed=42)
    batch = np.random.uniform(0, 255, size=(4, 224, 224, 3)).astype(np.float32)
    out = aug(batch, training=True).numpy()
    assert out.shape == (4, 224, 224, 3)
