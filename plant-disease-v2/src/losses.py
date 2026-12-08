"""Masked multi-task loss functions for PlantHealth AI V2."""

from __future__ import annotations

import tensorflow as tf


class MaskedSparseCategoricalCrossentropy(tf.keras.losses.Loss):
    """Sparse categorical cross-entropy normalized by supervised sample count, never batch size.

    When passed via Keras `sample_weight` (0.0 for unlabelled, 1.0 for labelled),
    standard Keras `sum_over_batch_size` divides by batch_size, diluting gradients
    when mixed with species-only samples. Using `reduction="none"` inside `tf.keras`
    or normalizing in a custom `MaskedMultiTaskModel.train_step` avoids dilution.
    This loss helper computes exact supervised-mean loss given `(y_true, y_pred, mask)`.
    """

    def __init__(self, name: str = "masked_sparse_ce"):
        super().__init__(reduction="sum_over_batch_size", name=name)
        self._ce = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=False, reduction="none"
        )

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_int = tf.cast(y_true, tf.int32)
        safe_y = tf.maximum(y_int, 0)
        return self._ce(safe_y, y_pred)


def compute_masked_ce_loss(
    y_true: tf.Tensor, y_pred: tf.Tensor, mask: tf.Tensor
) -> tf.Tensor:
    """Compute masked sparse CE normalized strictly by sum(mask), returning 0.0 if sum(mask)==0."""
    y_int = tf.cast(y_true, tf.int32)
    safe_y = tf.maximum(y_int, 0)
    mask_f = tf.cast(mask, tf.float32)
    per_ex = tf.keras.losses.sparse_categorical_crossentropy(
        safe_y, y_pred, from_logits=False
    )
    masked = per_ex * mask_f
    denom = tf.reduce_sum(mask_f)
    return tf.math.divide_no_nan(tf.reduce_sum(masked), denom)
