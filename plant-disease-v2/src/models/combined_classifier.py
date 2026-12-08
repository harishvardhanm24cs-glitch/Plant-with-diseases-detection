"""Architecture A: Combined (species, disease) ResNet50 classifier with probability marginalization."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def build_combined_resnet50(
    num_combined_classes: int,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    weights: str | None = "imagenet",
    dropout_rate: float = 0.35,
    seed: int = 42,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build ResNet50 combined classifier for verified disease-labelled pairs only."""
    inputs = tf.keras.Input(shape=input_shape, name="resnet50_preprocessed")
    base = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
        pooling="avg",
    )
    base.trainable = False

    x = tf.keras.layers.BatchNormalization(name="head_bn1")(base.output)
    x = tf.keras.layers.Dropout(dropout_rate, seed=seed, name="head_drop1")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn2")(x)
    x = tf.keras.layers.Dropout(dropout_rate * 0.75, seed=seed + 1, name="head_drop2")(x)
    outputs = tf.keras.layers.Dense(num_combined_classes, activation="softmax", name="combined_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="v2_combined_resnet50")
    return model, base


def marginalize_combined_probs(
    combined_probs: np.ndarray,
    pair_to_species_idx: np.ndarray,
    pair_to_disease_idx: np.ndarray,
    num_species: int,
    num_diseases: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Marginalize combined class probabilities into species_probs and disease_probs."""
    n = combined_probs.shape[0]
    sp_probs = np.zeros((n, num_species), dtype=np.float64)
    dis_probs = np.zeros((n, num_diseases), dtype=np.float64)
    for c_idx in range(combined_probs.shape[1]):
        sp_probs[:, pair_to_species_idx[c_idx]] += combined_probs[:, c_idx]
        dis_probs[:, pair_to_disease_idx[c_idx]] += combined_probs[:, c_idx]
    return sp_probs, dis_probs
