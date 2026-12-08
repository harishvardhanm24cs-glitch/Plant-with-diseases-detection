"""Unit tests for ResNet50 two-stage transfer learning architecture and BatchNorm freezing."""

import numpy as np
import tensorflow as tf

from src.resnet_transfer import build_resnet50_transfer, unfreeze_for_finetuning


def test_resnet50_imagenet_weights_and_two_stage_freezing():
    # Verifies authentic ImageNet weights load & Stage 1 freezes base
    model, base_model = build_resnet50_transfer(num_classes=38, seed=42, weights="imagenet")
    assert model.output_shape == (None, 38)
    assert base_model.trainable is False

    x = np.random.uniform(-100.0, 100.0, size=(2, 224, 224, 3)).astype(np.float32)
    probs = model(x, training=False).numpy()
    assert probs.shape == (2, 38)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    # Stage 2: selective unfreezing must keep all BatchNormalization layers frozen
    model = unfreeze_for_finetuning(model, base_model, unfreeze_from_layer="conv5_block1_out", learning_rate=1e-5)
    bn_layers = [l for l in base_model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    assert len(bn_layers) > 0
    assert all(not l.trainable for l in bn_layers)

    conv5_trainable = [l.trainable for l in base_model.layers if l.name.startswith("conv5_") and not isinstance(l, tf.keras.layers.BatchNormalization)]
    assert any(conv5_trainable)
