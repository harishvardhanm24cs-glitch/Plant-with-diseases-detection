"""Architecture C: Multi-task EfficientNetB0 with masked disease supervision."""

from __future__ import annotations

import tensorflow as tf

from src.models.multitask_resnet50 import MaskedMultiTaskModel


def build_multitask_efficientnet_b0(
    num_species: int = 40,
    num_diseases: int = 21,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    weights: str | None = "imagenet",
    dropout_rate: float = 0.30,
    seed: int = 42,
    species_weight: float = 1.0,
    disease_weight: float = 1.0,
) -> tuple[MaskedMultiTaskModel, tf.keras.Model]:
    """Build shared-backbone EfficientNetB0 with independent species and disease heads."""
    inputs = tf.keras.Input(shape=input_shape, name="efficientnet_preprocessed")
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
        pooling="avg",
    )
    base.trainable = False

    shared = tf.keras.layers.BatchNormalization(name="shared_bn")(base.output)
    shared = tf.keras.layers.Dropout(dropout_rate, seed=seed, name="shared_drop")(shared)

    sp_h = tf.keras.layers.Dense(256, activation="relu", name="species_dense")(shared)
    sp_h = tf.keras.layers.Dropout(dropout_rate * 0.7, seed=seed + 1, name="species_drop")(sp_h)
    sp_out = tf.keras.layers.Dense(num_species, activation="softmax", name="species")(sp_h)

    dis_h = tf.keras.layers.Dense(256, activation="relu", name="disease_dense")(shared)
    dis_h = tf.keras.layers.Dropout(dropout_rate * 0.7, seed=seed + 2, name="disease_drop")(dis_h)
    dis_out = tf.keras.layers.Dense(num_diseases, activation="softmax", name="disease")(dis_h)

    model = MaskedMultiTaskModel(
        inputs=inputs,
        outputs={"species": sp_out, "disease": dis_out},
        species_weight=species_weight,
        disease_weight=disease_weight,
        name="v2_multitask_efficientnet_b0",
    )
    return model, base
