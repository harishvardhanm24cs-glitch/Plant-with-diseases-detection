"""Scratch Custom CNN architecture, tf.data pipeline, and training runner for PlantHealth AI."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from src.data_pipeline import IMAGE_SIZE, build_training_augmentation, preprocess_batch


def build_custom_cnn(num_classes: int = 38, input_shape: tuple[int, int, int] = (224, 224, 3), seed: int = 42) -> tf.keras.Model:
    """Build a regularized scratch CNN with Conv2D, MaxPooling2D, BatchNormalization, Flatten, Dense, Dropout, Softmax."""
    tf.keras.utils.set_random_seed(seed)
    inputs = tf.keras.Input(shape=input_shape, name="rgb_0_1")

    x = inputs
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.MaxPooling2D(2)(x)  # 7x7x256
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.4, seed=seed)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="PlantHealth_CustomCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def make_tf_dataset(
    manifest_df: pd.DataFrame,
    data_dir: Path,
    class_to_idx: dict[str, int],
    batch_size: int = 32,
    training: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a deterministic/augmented tf.data.Dataset for Custom CNN ([0, 1] inputs)."""
    paths = [str(data_dir / rel) for rel in manifest_df["rel_path"].tolist()]
    labels = [class_to_idx[lbl] for lbl in manifest_df["label"].tolist()]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    def _load(path: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
        img = tf.cast(img, tf.float32)  # [0, 255]
        return img, label

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    aug = build_training_augmentation(seed=seed) if training else None

    def _prep(batch_imgs: tf.Tensor, batch_labels: tf.Tensor):
        if aug is not None:
            batch_imgs = aug(batch_imgs, training=True)
        batch_imgs = preprocess_batch(batch_imgs, "custom_cnn")
        return batch_imgs, batch_labels

    ds = ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def plot_training_history(history_dict: dict, out_path: Path, title: str = "Custom CNN Training History") -> None:
    """Save accuracy and loss curves from training history."""
    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history_dict["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", marker="o", markersize=3)
    axes[0].axhline(0.70, color="gray", linestyle="--", label="Target (0.70)")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(epochs, history_dict["loss"], label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, history_dict["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[1].set_title("Sparse Categorical Crossentropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
