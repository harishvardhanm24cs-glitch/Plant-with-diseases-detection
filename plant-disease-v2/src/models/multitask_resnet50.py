"""Architecture B: Multi-task ResNet50 with exact supervised-count masked disease loss."""

from __future__ import annotations

import tensorflow as tf

from src.losses import compute_masked_ce_loss


@tf.keras.utils.register_keras_serializable(package="planthealth_v2")
class MaskedMultiTaskModel(tf.keras.Model):
    """Keras Model with exact masked loss normalization (zero dilution from species-only rows)."""

    def __init__(self, *args, **kwargs):
        species_weight = kwargs.pop("species_weight", 1.0)
        disease_weight = kwargs.pop("disease_weight", 1.0)
        super().__init__(*args, **kwargs)
        self.species_loss_weight = float(species_weight)
        self.disease_loss_weight = float(disease_weight)
        self.total_loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.sp_loss_tracker = tf.keras.metrics.Mean(name="species_loss")
        self.dis_loss_tracker = tf.keras.metrics.Mean(name="disease_loss")
        self.sp_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy(name="species_acc")
        self.dis_acc_metric = tf.keras.metrics.SparseCategoricalAccuracy(name="disease_acc")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.sp_loss_tracker,
            self.dis_loss_tracker,
            self.sp_acc_metric,
            self.dis_acc_metric,
        ]

    def train_step(self, data):
        x, y, sw = data
        with tf.GradientTape() as tape:
            preds = self(x, training=True)
            sp_loss = compute_masked_ce_loss(y["species"], preds["species"], sw["species"])
            dis_loss = compute_masked_ce_loss(y["disease"], preds["disease"], sw["disease"])
            reg_loss = tf.add_n(self.losses) if self.losses else 0.0
            total_loss = (
                self.species_loss_weight * sp_loss
                + self.disease_loss_weight * dis_loss
                + reg_loss
            )

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        self.total_loss_tracker.update_state(total_loss)
        self.sp_loss_tracker.update_state(sp_loss)
        self.dis_loss_tracker.update_state(dis_loss)
        self.sp_acc_metric.update_state(y["species"], preds["species"], sample_weight=sw["species"])
        self.dis_acc_metric.update_state(y["disease"], preds["disease"], sample_weight=sw["disease"])
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y, sw = data
        preds = self(x, training=False)
        sp_loss = compute_masked_ce_loss(y["species"], preds["species"], sw["species"])
        dis_loss = compute_masked_ce_loss(y["disease"], preds["disease"], sw["disease"])
        reg_loss = tf.add_n(self.losses) if self.losses else 0.0
        total_loss = (
            self.species_loss_weight * sp_loss
            + self.disease_loss_weight * dis_loss
            + reg_loss
        )

        self.total_loss_tracker.update_state(total_loss)
        self.sp_loss_tracker.update_state(sp_loss)
        self.dis_loss_tracker.update_state(dis_loss)
        self.sp_acc_metric.update_state(y["species"], preds["species"], sample_weight=sw["species"])
        self.dis_acc_metric.update_state(y["disease"], preds["disease"], sample_weight=sw["disease"])
        return {m.name: m.result() for m in self.metrics}


def build_multitask_resnet50(
    num_species: int = 40,
    num_diseases: int = 21,
    input_shape: tuple[int, int, int] = (224, 224, 3),
    weights: str | None = "imagenet",
    dropout_rate: float = 0.35,
    seed: int = 42,
    species_weight: float = 1.0,
    disease_weight: float = 1.0,
) -> tuple[MaskedMultiTaskModel, tf.keras.Model]:
    """Build shared-backbone ResNet50 with independent species and disease softmax heads."""
    inputs = tf.keras.Input(shape=input_shape, name="resnet50_preprocessed")
    base = tf.keras.applications.ResNet50(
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
        name="v2_multitask_resnet50",
    )
    return model, base


def unfreeze_backbone_layers(
    base_model: tf.keras.Model,
    unfreeze_from_layer: str = "conv5_block1_out",
) -> None:
    """Unfreeze upper convolutional layers while keeping all BatchNorm layers frozen."""
    unfreeze = False
    for layer in base_model.layers:
        if layer.name == unfreeze_from_layer:
            unfreeze = True
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = unfreeze
