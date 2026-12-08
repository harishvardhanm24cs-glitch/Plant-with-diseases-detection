"""Shared multi-task TensorFlow data pipeline with masked disease/health supervision."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import tensorflow as tf

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SIZE = (224, 224)

BackboneMode = Literal["resnet50", "efficientnet"]


def build_training_augmentation(seed: int = 42) -> tf.keras.Sequential:
    """Realistic training-only augmentation preserving leaf symptoms & species cues."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.15, seed=seed),
            tf.keras.layers.RandomZoom(0.15, seed=seed),
            tf.keras.layers.RandomContrast(0.15, seed=seed),
            tf.keras.layers.RandomBrightness(0.12, seed=seed),
        ],
        name="v2_training_augmentation",
    )


def preprocess_for_backbone(images: tf.Tensor, mode: BackboneMode = "resnet50") -> tf.Tensor:
    """Apply backbone-specific preprocessing on float32 [0, 255] RGB tensors."""
    x = tf.cast(images, tf.float32)
    if mode == "resnet50":
        return tf.keras.applications.resnet50.preprocess_input(x)
    if mode == "efficientnet":
        return tf.keras.applications.efficientnet.preprocess_input(x)
    raise ValueError(f"Unsupported backbone mode: {mode}")


def make_multitask_dataset(
    df: pd.DataFrame,
    repo_root: Path = REPO_ROOT,
    batch_size: int = 32,
    image_size: tuple[int, int] = IMAGE_SIZE,
    mode: BackboneMode = "resnet50",
    training: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create tf.data.Dataset yielding (inputs, targets_dict, sample_weights_dict)."""
    paths = [str(repo_root / p) for p in df["image_path"]]
    species_y = df["species_id"].to_numpy(dtype=np.int32)
    # Replace -1 sentinel with 0 in tensor while sample_weight=0.0 zeros out loss cleanly
    disease_raw = df["disease_id"].to_numpy(dtype=np.int32)
    disease_y = np.where(disease_raw < 0, 0, disease_raw).astype(np.int32)
    health_raw = df["health_id"].to_numpy(dtype=np.int32)
    health_y = np.where(health_raw < 0, 0, health_raw).astype(np.int32)

    sp_w = df["species_supervision_mask"].to_numpy(dtype=np.float32)
    dis_w = df["disease_supervision_mask"].to_numpy(dtype=np.float32)
    hl_w = df["health_supervision_mask"].to_numpy(dtype=np.float32)

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, species_y, disease_y, health_y, sp_w, dis_w, hl_w)
    )
    if training:
        ds = ds.shuffle(buffer_size=min(len(df), 2048), seed=seed, reshuffle_each_iteration=True)

    aug = build_training_augmentation(seed=seed) if training else None

    def _load(path, sp_y, dis_y, hl_y, sw, dw, hw):
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, image_size, method=tf.image.ResizeMethod.BILINEAR)
        img = tf.cast(img, tf.float32)
        return (
            img,
            {"species": sp_y, "disease": dis_y, "health": hl_y},
            {"species": sw, "disease": dw, "health": hw},
        )

    ds = ds.map(_load, num_parallel_calls=4)
    ds = ds.batch(batch_size)

    def _prep_batch(imgs, targets, weights):
        if aug is not None:
            imgs = aug(imgs, training=True)
        imgs = preprocess_for_backbone(imgs, mode=mode)
        return imgs, targets, weights

    ds = ds.map(_prep_batch, num_parallel_calls=4)
    return ds.prefetch(2)
