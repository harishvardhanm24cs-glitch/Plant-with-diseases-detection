"""Two-stage ResNet50 transfer learning architecture and dataset loader for PlantHealth AI."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from src.data_pipeline import IMAGE_SIZE, build_training_augmentation, preprocess_batch


def build_resnet50_transfer(
    num_classes: int = 38,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    seed: int = 42,
    weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build Stage 1 ResNet50 transfer model with frozen ImageNet base."""
    tf.keras.utils.set_random_seed(seed)
    base_model = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        pooling="avg",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="resnet50_preprocessed")
    x = base_model(inputs, training=False)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.4, seed=seed)(x)
    x = tf.keras.layers.Dense(256, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.Dropout(0.3, seed=seed)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="PlantHealth_ResNet50")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_finetuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    unfreeze_from_layer: str = "conv5_block1_out",
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """Selectively unfreeze upper ResNet50 layers while keeping all BatchNormalization layers frozen."""
    base_model.trainable = True
    unfreeze = False
    for layer in base_model.layers:
        if layer.name == unfreeze_from_layer:
            unfreeze = True
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = unfreeze

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def make_resnet_dataset(
    manifest_df: pd.DataFrame,
    data_dir: Path,
    class_to_idx: dict[str, int],
    batch_size: int = 32,
    training: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create tf.data.Dataset applying ResNet50 preprocess_input on [0, 255] RGB (no /255.0)."""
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

    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    aug = build_training_augmentation(seed=seed) if training else None

    def _prep(batch_imgs: tf.Tensor, batch_labels: tf.Tensor):
        if aug is not None:
            batch_imgs = aug(batch_imgs, training=True)
        batch_imgs = preprocess_batch(batch_imgs, "resnet50")
        return batch_imgs, batch_labels

    return ds.map(_prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


def plot_two_stage_history(
    hist1: dict,
    hist2: dict,
    out_path: Path,
) -> None:
    """Plot Stage 1 (frozen) and Stage 2 (fine-tuned) training/validation curves."""
    acc = hist1["accuracy"] + hist2["accuracy"]
    val_acc = hist1["val_accuracy"] + hist2["val_accuracy"]
    loss = hist1["loss"] + hist2["loss"]
    val_loss = hist1["val_loss"] + hist2["val_loss"]
    split_epoch = len(hist1["loss"])
    epochs = range(1, len(loss) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, acc, label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, val_acc, label="Val Accuracy", marker="o", markersize=3)
    axes[0].axvline(split_epoch + 0.5, color="purple", linestyle=":", label="Fine-tune Start")
    axes[0].axhline(0.90, color="gray", linestyle="--", label="Target (0.90)")
    axes[0].set_title("ResNet50 Accuracy (Frozen -> Fine-Tune)")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(fontsize=8)

    axes[1].plot(epochs, loss, label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, val_loss, label="Val Loss", marker="o", markersize=3)
    axes[1].axvline(split_epoch + 0.5, color="purple", linestyle=":", label="Fine-tune Start")
    axes[1].set_title("ResNet50 Loss (Frozen -> Fine-Tune)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
